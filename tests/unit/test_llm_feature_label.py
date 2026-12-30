# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""A caller's own label for the LLM spend of its work.

``X-LLM-feature`` replaces the indexing label on work the operator pays for, so a
bulk job shows up on its own line. Summaries and vectors are made later, by queue
workers, so the label has to travel on both kinds of message.
"""

import json

import pytest
from fastapi import FastAPI
from starlette.requests import Request

from openviking.models.embedder import OpenAIDenseEmbedder
from openviking.models.embedder.openai_embedders import (
    EMBEDDING_FEATURE_TAG,
    W_PROXY_HOSTS_ENV_VAR,
)
from openviking.models.llm_credentials import (
    bind_llm_credentials,
    bind_llm_feature,
    get_llm_feature,
    reset_llm_credentials,
    reset_llm_feature,
)
from openviking.models.vlm.backends.openai_vlm import GATEWAY_FEATURE_TAG, OpenAIVLM
from openviking.server.auth import get_request_context
from openviking.server.config import ServerConfig
from openviking.server.identity import ResolvedIdentity, Role
from openviking.storage.queuefs.embedding_msg import EmbeddingMsg
from openviking.storage.queuefs.semantic_msg import SemanticMsg
from openviking.storage.queuefs.semantic_processor import SemanticProcessor

_LABEL = "feature:big-move"
_PROXY = "https://proxy.example.com"


@pytest.fixture
def label():
    token = bind_llm_feature(_LABEL)
    try:
        yield
    finally:
        reset_llm_feature(token)


def _vlm_body():
    vlm = OpenAIVLM(
        {
            "provider": "openai",
            "model": "m",
            "api_key": "sk-service",
            "api_base": f"{_PROXY}/user",
            "service_api_base": f"{_PROXY}/v1",
        }
    )
    return vlm._build_text_kwargs("Summarise this")["extra_body"]


def _embedding_body(monkeypatch):
    monkeypatch.setenv(W_PROXY_HOSTS_ENV_VAR, _PROXY)
    embedder = OpenAIDenseEmbedder(
        model_name="m", api_key="sk-service", api_base=f"{_PROXY}/v1", dimension=8
    )
    return embedder._build_kwargs("text")["extra_body"]


def _request(headers):
    app = FastAPI()
    app.state.config = ServerConfig(auth_mode="api_key", root_api_key=None)
    app.state.api_key_manager = object()
    headers = {"X-OpenViking-Account": "7", "X-OpenViking-User": "shared", **headers}
    raw = [(k.lower().encode(), v.encode()) for k, v in headers.items()]
    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/api/v1/resources",
            "query_string": b"",
            "headers": raw,
            "app": app,
        }
    )


async def _label_after(headers):
    await get_request_context(
        _request(headers), ResolvedIdentity(role=Role.ROOT, account_id="7", user_id="shared")
    )
    return get_llm_feature()


async def test_a_request_names_its_label():
    assert await _label_after({"X-LLM-feature": _LABEL}) == _LABEL


@pytest.mark.parametrize(
    "value", ["big-move", "tier:paid", "feature:", "feature:Big Move", "feature:" + "a" * 65]
)
async def test_anything_but_a_feature_tag_is_ignored(value):
    assert await _label_after({"X-LLM-feature": value}) is None


def test_summaries_carry_the_label(label):
    assert _vlm_body()["metadata"] == {"feature_tags": [_LABEL]}


def test_vectors_carry_the_label(label, monkeypatch):
    assert _embedding_body(monkeypatch)["metadata"] == {"feature_tags": [f"{_LABEL}:embedding"]}


def test_without_a_label_nothing_changes(monkeypatch):
    assert _vlm_body()["metadata"] == {"feature_tags": [GATEWAY_FEATURE_TAG]}
    assert _embedding_body(monkeypatch)["metadata"] == {"feature_tags": [EMBEDDING_FEATURE_TAG]}


def test_work_a_caller_pays_for_keeps_its_label(label):
    """The gateway bills by some feature tags, so a header must not pick one there."""
    token = bind_llm_credentials("jwt-abc", "7", "42")
    try:
        body = _vlm_body()
    finally:
        reset_llm_credentials(token)
    assert body["tags"] == [GATEWAY_FEATURE_TAG]
    assert "feature_tags" not in body["metadata"]


def _semantic():
    return SemanticMsg(uri="wfs://resources/a", context_type="resource")


def _embedding():
    return EmbeddingMsg(message="text", context_data={"uri": "wfs://resources/a"})


@pytest.mark.parametrize("make", [_semantic, _embedding])
def test_queue_messages_keep_the_label(make, label):
    msg = make()
    assert type(msg).from_json(msg.to_json()).llm_feature == _LABEL


@pytest.mark.parametrize("make", [_semantic, _embedding])
def test_an_older_message_does_not_take_the_worker_s_label(make):
    data = make().to_dict()
    del data["llm_feature"]
    token = bind_llm_feature(_LABEL)
    try:
        assert type(make()).from_dict(data).llm_feature is None
    finally:
        reset_llm_feature(token)


async def test_the_summary_worker_works_under_the_message_s_label(monkeypatch):
    msg = SemanticMsg(uri="wfs://resources/a", context_type="resource", llm_feature=_LABEL)
    seen = []

    def stop(self, _msg):
        seen.append(get_llm_feature())
        raise RuntimeError("far enough")

    monkeypatch.setattr(SemanticProcessor, "_ctx_from_semantic_msg", stop)
    try:
        await SemanticProcessor().on_dequeue({"data": json.dumps(msg.to_dict())})
    except RuntimeError:
        pass
    assert seen == [_LABEL]
    assert get_llm_feature() is None


def test_a_logged_message_does_not_show_the_caller_s_token():
    """The worker logs the message it takes on."""
    msg = SemanticMsg(uri="wfs://resources/a", context_type="resource", llm_auth_token="jwt-abc")

    assert "jwt-abc" not in f"{msg}"
    assert SemanticMsg.from_json(msg.to_json()).llm_auth_token == "jwt-abc"
