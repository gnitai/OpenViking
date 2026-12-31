# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""OpenAI Embedder Implementation"""

import os
from typing import Any, Dict, List, Literal, Optional
from urllib.parse import urlparse

import openai

from openviking.models.embedder.base import (
    DenseEmbedderBase,
    EmbedResult,
    HybridEmbedderBase,
    SparseEmbedderBase,
)
from openviking.models.llm_credentials import apply_llm_request_metadata, get_llm_feature
from openviking.models.vlm.registry import DEFAULT_AZURE_API_VERSION
from openviking.telemetry import get_current_telemetry
from openviking.utils.async_client_cache import LoopScopedAsyncClientCache
from openviking_cli.utils import get_logger

logger = get_logger(__name__)


# First-party endpoints that reject unknown embedding-body fields outright.
# Everything else reachable through this backend is an OpenAI-compatible gateway.
_STRICT_BODY_SCHEMA_HOSTS = {"api.openai.com"}


#: Comma-separated endpoints, as bare hosts or full base URLs, of the W LLM
#: proxy this deployment routes through. Its spend log is the sole consumer of
#: the feature tag below, so the tag is attached by destination rather than by
#: caller -- the same call the VLM backend makes when it matches its gateway by
#: URL. The embedding route is a plain ``/v1``, indistinguishable from any other
#: OpenAI-compatible gateway by path, so the host is what identifies it.
#:
#: There is deliberately no built-in default: deployment hostnames are the
#: operator's, not this project's. Unset (every deployment that does not route
#: through such a proxy) the tag falls back to riding on a bound credential, so
#: nothing is sent anywhere that would not have received it before.
W_PROXY_HOSTS_ENV_VAR = "OPENVIKING_LLM_PROXY_HOSTS"


def _normalize_host(value: str) -> str:
    """Reduce a base URL or bare host to a lowercase hostname, "" if unreadable.

    Config and env alike carry these as full base URLs about as often as bare
    hosts, and a port or trailing path is common in both. Parse rather than
    compare literally, so ``https://proxy.example.com/v1`` and
    ``proxy.example.com`` name the same endpoint.
    """
    value = value.strip()
    if not value:
        return ""
    if "//" not in value:
        # urlparse reads a scheme-less string as a path, finding no host in it.
        value = f"//{value}"
    try:
        return (urlparse(value).hostname or "").lower()
    except ValueError:
        return ""


def _w_proxy_hosts() -> set:
    """Proxy hosts named by the environment; empty when none are.

    Read per call rather than frozen at import so a test can set the variable
    without reloading the module, and so a process that learns its environment
    late still honours it.
    """
    hosts = set()
    for entry in os.environ.get(W_PROXY_HOSTS_ENV_VAR, "").split(","):
        host = _normalize_host(entry)
        if host:
            hosts.add(host)
    return hosts


# Feature label for embedding spend at the W proxy. A sub-tag of the indexing
# feature, so a usage query for `feature:context-indexing` covers it as well,
# while still separating vector spend from the VLM spend beside it.
EMBEDDING_FEATURE_TAG = "feature:context-indexing:embedding"


class OpenAIDenseEmbedder(DenseEmbedderBase):
    """OpenAI-Compatible Dense Embedder Implementation

    Supports OpenAI embedding models (e.g., text-embedding-3-small, text-embedding-3-large)
    and OpenAI-compatible third-party models that support non-symmetric embeddings.

    Note: Official OpenAI models are symmetric and do not support the input_type parameter.
    Non-symmetric mode (context='query'/'document') is only supported by OpenAI-compatible
    third-party models (e.g., BGE-M3, Jina, Cohere, etc.) that implement the input_type parameter.

    Example:
        >>> # Symmetric mode (official OpenAI models)
        >>> embedder = OpenAIDenseEmbedder(
        ...     model_name="text-embedding-3-small",
        ...     api_key="sk-xxx",
        ...     dimension=1536
        ... )
        >>> result = embedder.embed("Hello world")
        >>> print(len(result.dense_vector))
        1536

        >>> # Non-symmetric mode (OpenAI-compatible third-party models)
        >>> embedder = OpenAIDenseEmbedder(
        ...     model_name="bge-m3",
        ...     api_key="your-api-key",
        ...     api_base="https://your-api-endpoint.com/v1",
        ...     query_param="query",
        ...     document_param="passage"
        ... )
        >>> query_vector = embedder.embed("search query", is_query=True)
        >>> doc_vector = embedder.embed("document text", is_query=False)

        >>> # Multiple parameters with key=value format
        >>> advanced_embedder = OpenAIDenseEmbedder(
        ...     model_name="custom-model",
        ...     api_key="your-api-key",
        ...     api_base="https://your-api-endpoint.com/v1",
        ...     query_param="input_type=query,task=search,domain=finance",
        ...     document_param="input_type=passage,task=index,domain=finance"
        ... )
        >>> advanced_vector = advanced_embedder.embed("financial query", is_query=True)
    """

    def __init__(
        self,
        model_name: str = "text-embedding-3-small",
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        api_version: Optional[str] = None,
        dimension: Optional[int] = None,
        query_param: Optional[str] = None,
        document_param: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        extra_headers: Optional[Dict[str, str]] = None,
        input_type: Optional[str] = None,
        provider: str = "openai",
        configured_provider: Optional[str] = None,
        encoding_format: Optional[Literal["float", "base64"]] = None,
    ):
        """Initialize OpenAI-Compatible Dense Embedder

        Args:
            model_name: Model name. For official OpenAI models (e.g., text-embedding-3-small),
                       use symmetric mode (query_param=None, document_param=None).
                       For OpenAI-compatible third-party models (e.g., BGE-M3, Jina, Cohere), use
                       non-symmetric mode with query_param/document_param.
            api_key: API key, if None will read from env vars (OPENVIKING_EMBEDDING_API_KEY or OPENAI_API_KEY)
            api_base: API base URL, optional. Required for third-party OpenAI-compatible APIs.
            dimension: Target dimension for output vectors. If specified and the model returns vectors
                      with a different dimension, the output will be truncated to this dimension.
                      If None, uses the model's default dimension without truncation.
            query_param: Parameter for query-side embeddings. Supports simple values (e.g., 'query')
                         or key=value format (e.g., 'input_type=query,task=search'). Defaults to None.
                         Setting this (or document_param) activates non-symmetric mode.
                         Only supported by OpenAI-compatible third-party models.
            document_param: Parameter for document-side embeddings. Supports simple values (e.g., 'passage')
                           or key=value format (e.g., 'input_type=passage,task=index'). Defaults to None.
                           Setting this (or query_param) activates non-symmetric mode.
                           Only supported by OpenAI-compatible third-party models.
            config: Additional configuration dict
            extra_headers: Extra HTTP headers to include in API requests (e.g., for OpenRouter:
                          {'HTTP-Referer': 'https://your-site.com', 'X-Title': 'Your App'})
            encoding_format: Wire format for embedding values. ``None`` (default) lets the
                            OpenAI Python SDK pick its default (currently ``base64``). Set to
                            ``"float"`` to send/receive plain JSON arrays — the recommended
                            workaround when the upstream gateway cannot deserialize base64
                            embedding payloads correctly.

        Raises:
            ValueError: If api_key is not provided and env vars are not set

        Note:
            Official OpenAI models (e.g., text-embedding-3-small, text-embedding-3-large) are
            symmetric and do not support the input_type parameter. Non-symmetric mode is only
            supported by OpenAI-compatible third-party models (e.g., BGE-M3, Jina, Cohere) that
            implement the input_type parameter.
        """
        super().__init__(model_name, config)

        self.api_key = api_key
        self.api_base = api_base
        self.api_version = api_version
        self.dimension = dimension
        self.query_param = query_param
        self.document_param = document_param
        self.encoding_format = encoding_format
        self._provider = provider.lower()
        self.provider = (configured_provider or provider).lower()
        self._client_kwargs: Dict[str, Any] = {"api_key": self.api_key or "no-key"}

        # Allow missing api_key when api_base is set (e.g. local OpenAI-compatible servers)
        if not self.api_key and not self.api_base:
            raise ValueError("api_key is required")

        if self._provider == "azure":
            if not self.api_base:
                raise ValueError("api_base (Azure endpoint) is required for Azure provider")
            self._client_kwargs["azure_endpoint"] = self.api_base
            self._client_kwargs["api_version"] = self.api_version or DEFAULT_AZURE_API_VERSION
            if extra_headers:
                self._client_kwargs["default_headers"] = extra_headers
            self.client = openai.AzureOpenAI(**self._client_kwargs)
        else:
            if self.api_base:
                self._client_kwargs["base_url"] = self.api_base
            if extra_headers:
                self._client_kwargs["default_headers"] = extra_headers
            self.client = openai.OpenAI(**self._client_kwargs)
        self._async_client_cache = LoopScopedAsyncClientCache()

        # Auto-detect dimension
        self._dimension = dimension
        self._actual_model_dimension = None
        if self._dimension is None:
            self._dimension = self._detect_dimension()

    def _detect_dimension(self) -> int:
        """Detect dimension by making an actual API call"""
        try:
            result = self.embed("test")
            detected_dim = len(result.dense_vector) if result.dense_vector else 1536
            self._actual_model_dimension = detected_dim
            return detected_dim
        except Exception:
            # Use default value, text-embedding-3-small defaults to 1536
            return 1536

    def _truncate_vector(self, vector: List[float]) -> List[float]:
        """Truncate vector to target dimension if needed.

        Args:
            vector: Input vector from API

        Returns:
            Truncated vector if dimension is set and smaller than input, otherwise original vector
        """
        if self.dimension is not None and len(vector) > self.dimension:
            return vector[: self.dimension]
        return vector

    def _update_telemetry_token_usage(self, response) -> None:
        usage = getattr(response, "usage", None)
        if not usage:
            return

        def _usage_value(key: str, default: int = 0) -> int:
            if isinstance(usage, dict):
                return int(usage.get(key, default) or default)
            return int(getattr(usage, key, default) or default)

        prompt_tokens = _usage_value("prompt_tokens", 0)
        total_tokens = _usage_value("total_tokens", prompt_tokens)
        completion_tokens = max(total_tokens - prompt_tokens, 0)

        # Update telemetry
        get_current_telemetry().add_token_usage_by_source(
            "embedding",
            prompt_tokens,
            completion_tokens,
        )

        # Update token tracker
        self.update_token_usage(
            model_name=self.model_name,
            provider=self._provider,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    def _parse_param_string(self, param: Optional[str]) -> Dict[str, str]:
        """Parse parameter string to dictionary for key=value format

        Args:
            param: Parameter string (e.g., "input_type=query,task=search")

        Returns:
            Dictionary of parsed parameters
        """
        if not param:
            return {}

        result = {}

        # Split by comma for multiple parameters
        parts = [p.strip() for p in param.split(",")]

        for part in parts:
            if "=" in part:
                key, value = part.split("=", 1)
                result[key.strip()] = value.strip()

        return result

    def _build_extra_body(self, is_query: bool = False) -> Optional[Dict[str, Any]]:
        """Build extra_body dict for OpenAI-compatible parameters

        Args:
            is_query: Flag to indicate if this is for query embeddings

        Returns:
            Dict containing input_type and other parameters if non-symmetric mode is active.
            Supports key=value format for multiple parameters (e.g., "input_type=query,task=search").
            Only supported by OpenAI-compatible third-party models.
        """
        extra_body = {}

        # Determine which parameter to use based on is_query flag
        active_param = None
        if is_query and self.query_param is not None:
            active_param = self.query_param
        elif not is_query and self.document_param is not None:
            active_param = self.document_param

        if active_param:
            if "=" in active_param:
                # Parse key=value format (e.g., "input_type=query,task=search")
                parsed = self._parse_param_string(active_param)
                extra_body.update(parsed)
            else:
                # Simple format (e.g., "query" -> {"input_type": "query"})
                extra_body["input_type"] = active_param

        return extra_body if extra_body else None

    def _build_kwargs(self, text_input: str | List[str], is_query: bool = False) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {"input": text_input, "model": self.model_name}
        if self.dimension and self._should_send_dimensions():
            kwargs["dimensions"] = self.dimension
        if self.encoding_format is not None:
            kwargs["encoding_format"] = self.encoding_format

        extra_body = self._build_extra_body(is_query=is_query)
        if extra_body:
            kwargs["extra_body"] = extra_body
        # Embeddings go to the W LLM proxy under its own service key rather than
        # the caller's JWT, and skip the gateway that would otherwise label them,
        # so the proxy can infer neither who the work is for nor what it is for.
        # Attach both so the spend log stays attributable and filterable. Against
        # the proxy the tag goes on regardless; anywhere else this is a no-op
        # until a W credential is bound, which off W never happens.
        if self._accepts_request_metadata():
            label = get_llm_feature()
            apply_llm_request_metadata(
                kwargs,
                feature_tag=f"{label}:embedding" if label else EMBEDDING_FEATURE_TAG,
                # Vectors get built for work nobody asked for by name -- preset
                # directories on first boot, a ROOT reindex -- and those rows are
                # still ours to account for. Against the W proxy, label them even
                # with no user to name.
                tag_without_credentials=self._is_w_proxy(),
            )
        return kwargs

    def _api_host(self) -> str:
        """Lowercased hostname of ``api_base``, or "" when there is none to read."""
        return _normalize_host(self.api_base or "")

    def _is_w_proxy(self) -> bool:
        """True when this embedder points at the W LLM proxy.

        Only that proxy reads the feature tag, so only it is sent one -- matching
        how the VLM backend withholds its own tag from every non-gateway
        provider. Everywhere else the tag would be an unknown body field bought
        for nothing.
        """
        return self._api_host() in _w_proxy_hosts()

    def _accepts_request_metadata(self) -> bool:
        """True when this endpoint tolerates a ``metadata`` field on the body.

        A credential being bound says the *request* is W-routed; it says nothing
        about where *this embedder* points. A deployment can route chat through
        the W proxy while embedding against OpenAI or Azure directly -- and those
        two validate embedding bodies against a fixed schema, rejecting anything
        unknown with ``400 Unrecognized request argument``. Attribution is
        best-effort metadata, never worth failing the request over, so it is only
        attached to OpenAI-compatible gateways (which consume or ignore it).
        """
        if self._provider == "azure" or not self.api_base:
            return False
        host = self._api_host()
        return bool(host) and host not in _STRICT_BODY_SCHEMA_HOSTS

    def _should_send_dimensions(self) -> bool:
        # Preserve existing behavior for official OpenAI embeddings: only custom
        # OpenAI-compatible backends and Azure send explicit dimensions.
        if self._provider == "openai":
            return False
        return bool(self.api_base)

    def _get_async_client(self):
        def _build_async_client():
            if self._provider == "azure":
                return openai.AsyncAzureOpenAI(**self._client_kwargs)
            return openai.AsyncOpenAI(**self._client_kwargs)

        return self._async_client_cache.get(_build_async_client)

    def embed(self, text: str, is_query: bool = False) -> EmbedResult:
        """Perform dense embedding on text

        Args:
            text: Input text
            is_query: Flag to indicate if this is a query embedding

        Returns:
            EmbedResult: Result containing only dense_vector

        Raises:
            RuntimeError: When API call fails
        """

        def _call() -> EmbedResult:
            response = self.client.embeddings.create(**self._build_kwargs(text, is_query=is_query))
            self._update_telemetry_token_usage(response)
            vector = response.data[0].embedding

            # Truncate vector if needed
            vector = self._truncate_vector(vector)

            return EmbedResult(dense_vector=vector)

        try:
            return self._run_with_retry(
                _call,
                logger=logger,
                operation_name="OpenAI embedding",
            )
        except openai.APIError as e:
            raise RuntimeError(f"OpenAI API error: {e.message}") from e
        except Exception as e:
            raise RuntimeError(f"Embedding failed: {str(e)}") from e

    async def embed_async(self, text: str, is_query: bool = False) -> EmbedResult:
        client = self._get_async_client()

        async def _call() -> EmbedResult:
            response = await client.embeddings.create(**self._build_kwargs(text, is_query=is_query))
            self._update_telemetry_token_usage(response)
            return EmbedResult(dense_vector=self._truncate_vector(response.data[0].embedding))

        try:
            return await self._run_with_async_retry(
                _call,
                logger=logger,
                operation_name="OpenAI async embedding",
            )
        except openai.APIError as e:
            raise RuntimeError(f"OpenAI API error: {e.message}") from e
        except Exception as e:
            raise RuntimeError(f"Embedding failed: {str(e)}") from e

    def embed_batch(self, texts: List[str], is_query: bool = False) -> List[EmbedResult]:
        """Batch embedding (OpenAI native support)

        Args:
            texts: List of texts
            is_query: Flag to indicate if these are query embeddings

        Returns:
            List[EmbedResult]: List of embedding results

        Raises:
            RuntimeError: When API call fails
        """
        if not texts:
            return []

        def _call() -> List[EmbedResult]:
            response = self.client.embeddings.create(**self._build_kwargs(texts, is_query=is_query))
            self._update_telemetry_token_usage(response)

            # Truncate vectors if needed
            return [
                EmbedResult(dense_vector=self._truncate_vector(item.embedding))
                for item in response.data
            ]

        try:
            return self._run_with_retry(
                _call,
                logger=logger,
                operation_name="OpenAI batch embedding",
            )
        except openai.APIError as e:
            raise RuntimeError(f"OpenAI API error: {e.message}") from e
        except Exception as e:
            raise RuntimeError(f"Batch embedding failed: {str(e)}") from e

    async def embed_batch_async(
        self, texts: List[str], is_query: bool = False
    ) -> List[EmbedResult]:
        if not texts:
            return []

        client = self._get_async_client()

        async def _call() -> List[EmbedResult]:
            response = await client.embeddings.create(
                **self._build_kwargs(texts, is_query=is_query)
            )
            self._update_telemetry_token_usage(response)
            return [
                EmbedResult(dense_vector=self._truncate_vector(item.embedding))
                for item in response.data
            ]

        try:
            return await self._run_with_async_retry(
                _call,
                logger=logger,
                operation_name="OpenAI async batch embedding",
            )
        except openai.APIError as e:
            raise RuntimeError(f"OpenAI API error: {e.message}") from e
        except Exception as e:
            raise RuntimeError(f"Batch embedding failed: {str(e)}") from e

    def get_dimension(self) -> int:
        """Get embedding dimension

        Returns:
            int: Vector dimension
        """
        return self._dimension


class OpenAISparseEmbedder(SparseEmbedderBase):
    """OpenAI does not support sparse embedding

    This class is a placeholder for error messaging. For sparse embedding, use Volcengine or other providers.
    """

    def __init__(self, *args, **kwargs):
        model_name = kwargs.get("model_name")
        if model_name is None and args:
            model_name = str(args[0])
        super().__init__(model_name=model_name or "openai-sparse-unsupported")
        raise NotImplementedError(
            "OpenAI does not support sparse embeddings. "
            "Consider using VolcengineSparseEmbedder or other providers."
        )

    def embed(self, text: str, is_query: bool = False) -> EmbedResult:
        raise NotImplementedError()


class OpenAIHybridEmbedder(HybridEmbedderBase):
    """OpenAI does not support hybrid embedding

    This class is a placeholder for error messaging. For hybrid embedding, use Volcengine or other providers.
    """

    def __init__(self, *args, **kwargs):
        model_name = kwargs.get("model_name")
        if model_name is None and args:
            model_name = str(args[0])
        super().__init__(model_name=model_name or "openai-hybrid-unsupported")
        raise NotImplementedError(
            "OpenAI does not support hybrid embeddings. "
            "Consider using VolcengineHybridEmbedder or other providers."
        )

    def embed(self, text: str, is_query: bool = False) -> EmbedResult:
        raise NotImplementedError()

    def get_dimension(self) -> int:
        raise NotImplementedError()
