# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""SemanticMsg: Semantic extraction queue message dataclass."""

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional
from uuid import uuid4

from openviking.storage.transaction import LockHandoffRef


def build_semantic_coalesce_key(
    *,
    context_type: str,
    uri: str,
    account_id: str = "default",
    user_id: str = "default",
    agent_id: str = "default",
) -> str:
    return "|".join([context_type, account_id, user_id, agent_id, uri.rstrip("/")])


@dataclass
class SemanticMsg:
    """Semantic extraction queue message.

    Attributes:
        id: Unique identifier (UUID)
        uri: Directory URI to process
        context_type: Type of context (resource, memory, skill, session)
        status: Processing status (pending/processing/completed)
        timestamp: Creation timestamp
        recursive: Whether to recursively process subdirectories.
                   When True, the processor will collect all subdirectory info and
                   enqueue them for processing (bottom-up order).
                   When False, only the specified directory will be processed.
    """

    id: str  # UUID
    uri: str  # Directory URI
    context_type: str  # resource, memory, skill, session
    status: str = "pending"  # pending/processing/completed
    timestamp: int = int(datetime.now().timestamp())
    recursive: bool = True  # Whether to recursively process subdirectories
    account_id: str = "default"
    user_id: str = "default"
    agent_id: str = "default"
    role: str = "root"
    # Additional flags
    skip_vectorization: bool = False
    # False: no LLM summary per file, no directory .overview.md/.abstract.md and
    # no ancestor refresh; files are still embedded from their own text.
    summarize: bool = True
    telemetry_id: str = ""
    target_uri: str = ""
    lock_handoff: Optional[LockHandoffRef] = None
    is_code_repo: bool = False
    target_preexisting: Optional[bool] = None
    coalesce_key: str = ""
    coalesce_version: int = 0
    changes: Optional[Dict[str, List[str]]] = (
        None  # {"added": [...], "modified": [...], "deleted": [...]}
    )
    # Requesting user's W LLM-gateway JWT, carried through the durable queue
    # so the deferred VLM (L0/L1) call can authenticate and bill that user.
    # ``repr=False``: messages are logged whole, and whoever holds the token can
    # act as that user. ``to_dict`` still has it, for the queue.
    llm_auth_token: Optional[str] = field(default=None, repr=False)
    # The requester's own label for the LLM spend of this work.
    llm_feature: Optional[str] = None

    def __init__(
        self,
        uri: str,
        context_type: str,
        recursive: bool = True,
        account_id: str = "default",
        user_id: str = "default",
        agent_id: str = "default",
        role: str = "root",
        skip_vectorization: bool = False,
        summarize: bool = True,
        telemetry_id: str = "",
        target_uri: str = "",
        lock_handoff: Optional[LockHandoffRef] = None,
        is_code_repo: bool = False,
        target_preexisting: Optional[bool] = None,
        coalesce_key: str = "",
        coalesce_version: int = 0,
        changes: Optional[Dict[str, List[str]]] = None,
        llm_auth_token: Optional[str] = None,
        llm_feature: Optional[str] = None,
    ):
        self.id = str(uuid4())
        self.uri = uri
        self.context_type = context_type
        self.recursive = recursive
        self.account_id = account_id
        self.user_id = user_id
        self.agent_id = agent_id
        self.role = role
        self.skip_vectorization = skip_vectorization
        self.summarize = summarize
        self.telemetry_id = telemetry_id
        self.target_uri = target_uri
        self.lock_handoff = lock_handoff
        self.is_code_repo = is_code_repo
        self.target_preexisting = target_preexisting
        self.coalesce_key = coalesce_key
        self.coalesce_version = coalesce_version
        self.changes = changes
        # Default both from the contextvars bound during the current
        # unit of work (HTTP request or queue worker), so recursive/child
        # enqueues inherit the requesting user's token without every call site
        # having to thread it explicitly.
        from openviking.models.llm_credentials import get_llm_credentials, get_llm_feature

        if llm_auth_token is None:
            creds = get_llm_credentials()
            if creds is not None:
                llm_auth_token = creds.auth_token
        self.llm_auth_token = llm_auth_token
        self.llm_feature = llm_feature or get_llm_feature()

    def to_dict(self) -> Dict[str, Any]:
        """Convert object to dictionary."""
        return asdict(self)

    def to_json(self) -> str:
        """Convert object to JSON string."""
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SemanticMsg":
        """Safely create object from dictionary, filtering extra fields and handling missing fields."""
        if not data:
            raise ValueError("Data dictionary is empty")

        uri = data.get("uri")
        context_type = data.get("context_type")

        if not uri or not context_type:
            missing = []
            if not uri:
                missing.append("uri")
            if not context_type:
                missing.append("context_type")
            raise ValueError(f"Missing required fields: {missing}")

        obj = cls(
            uri=uri,
            context_type=context_type,
            recursive=data.get("recursive", True),
            account_id=data.get("account_id", "default"),
            user_id=data.get("user_id", "default"),
            agent_id=data.get("agent_id", "default"),
            role=data.get("role", "root"),
            skip_vectorization=data.get("skip_vectorization", False),
            summarize=data.get("summarize", True),
            telemetry_id=data.get("telemetry_id", ""),
            target_uri=data.get("target_uri", ""),
            lock_handoff=LockHandoffRef.from_value(data.get("lock_handoff")),
            is_code_repo=data.get("is_code_repo", False),
            target_preexisting=data.get("target_preexisting"),
            coalesce_key=data.get("coalesce_key", ""),
            coalesce_version=data.get("coalesce_version", 0),
            changes=data.get("changes"),
        )
        # Restore the persisted token deterministically (bypassing the ctor's
        # contextvar fallback): deserializing an old message without a token must
        # yield None, not inherit an ambient credential from the worker task.
        obj.llm_auth_token = data.get("llm_auth_token")
        obj.llm_feature = data.get("llm_feature")
        if "id" in data and data["id"]:
            obj.id = data["id"]
        if "status" in data:
            obj.status = data["status"]
        if "timestamp" in data:
            obj.timestamp = data["timestamp"]
        return obj

    @classmethod
    def from_json(cls, json_str: str) -> "SemanticMsg":
        """Create object from JSON string."""
        try:
            data = json.loads(json_str)
            return cls.from_dict(data)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON string: {e}")
