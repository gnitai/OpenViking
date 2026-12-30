# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""SemanticQueue: Semantic extraction queue."""

import threading
import time
from typing import Optional

from openviking_cli.utils.logger import get_logger

from .named_queue import NamedQueue
from .semantic_msg import SemanticMsg

logger = get_logger(__name__)

# Coalesce rapid re-enqueues for the same memory parent directory (github #769).
_MEMORY_PARENT_SEMANTIC_DEDUPE_SEC = 45.0
_SEMANTIC_COALESCE_LOCK = threading.Lock()
_SEMANTIC_COALESCE_VERSION: dict[str, int] = {}
# The newest message per key that has not finished. It makes the ones before it
# stale, so it also carries their work.
_SEMANTIC_COALESCE_PENDING: dict[str, SemanticMsg] = {}


def is_semantic_coalesce_stale(coalesce_key: str, coalesce_version: int) -> bool:
    if not coalesce_key or coalesce_version <= 0:
        return False
    with _SEMANTIC_COALESCE_LOCK:
        return coalesce_version < _SEMANTIC_COALESCE_VERSION.get(coalesce_key, 0)


def is_semantic_msg_stale(msg: SemanticMsg) -> bool:
    return is_semantic_coalesce_stale(msg.coalesce_key, msg.coalesce_version)


def _carry_over(older: SemanticMsg, newer: SemanticMsg) -> None:
    """Add to ``newer`` the work of ``older``, which it makes stale."""
    if older.changes and newer.changes:
        kinds = {
            uri: kind
            for changes in (older.changes, newer.changes)
            for kind, uris in changes.items()
            for uri in uris
        }
        merged: dict[str, list[str]] = {}
        for uri, kind in kinds.items():
            merged.setdefault(kind, []).append(uri)
        newer.changes = merged
    else:
        # A message without changes covers the whole directory.
        newer.changes = None
    newer.recursive = older.recursive or newer.recursive
    newer.summarize = older.summarize or newer.summarize
    newer.skip_vectorization = older.skip_vectorization and newer.skip_vectorization


def finish_semantic_msg(coalesce_key: str, coalesce_version: int, msg_id: str) -> None:
    """Forget a finished or dropped message, unless a newer one took over its work."""
    with _SEMANTIC_COALESCE_LOCK:
        pending = _SEMANTIC_COALESCE_PENDING.get(coalesce_key)
        if pending and (pending.coalesce_version, pending.id) == (coalesce_version, msg_id):
            del _SEMANTIC_COALESCE_PENDING[coalesce_key]


class SemanticQueue(NamedQueue):
    """Semantic extraction queue for async generation of .abstract.md and .overview.md."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._memory_parent_semantic_last: dict[str, float] = {}
        self._memory_parent_semantic_lock = threading.Lock()

    @staticmethod
    def _memory_parent_semantic_key(msg: SemanticMsg) -> str:
        return f"{msg.account_id}|{msg.user_id}|{msg.agent_id}|{msg.uri}"

    async def enqueue(self, msg: SemanticMsg) -> str:
        """Serialize SemanticMsg object and store in queue."""
        if msg.context_type == "memory" and not msg.coalesce_key:
            key = self._memory_parent_semantic_key(msg)
            now = time.monotonic()
            with self._memory_parent_semantic_lock:
                last = self._memory_parent_semantic_last.get(key, 0.0)
                if now - last < _MEMORY_PARENT_SEMANTIC_DEDUPE_SEC:
                    logger.debug(
                        "[SemanticQueue] Skipping duplicate memory semantic enqueue for %s "
                        "(within %.0fs dedupe window; see #769)",
                        msg.uri,
                        _MEMORY_PARENT_SEMANTIC_DEDUPE_SEC,
                    )
                    return "deduplicated"
                self._memory_parent_semantic_last[key] = now
                if len(self._memory_parent_semantic_last) > 2000:
                    cutoff = now - (_MEMORY_PARENT_SEMANTIC_DEDUPE_SEC * 4)
                    stale = [k for k, t in self._memory_parent_semantic_last.items() if t < cutoff]
                    for k in stale[:800]:
                        self._memory_parent_semantic_last.pop(k, None)

        if msg.coalesce_key:
            with _SEMANTIC_COALESCE_LOCK:
                version = _SEMANTIC_COALESCE_VERSION.get(msg.coalesce_key, 0) + 1
                _SEMANTIC_COALESCE_VERSION[msg.coalesce_key] = version
                msg.coalesce_version = version
                older = _SEMANTIC_COALESCE_PENDING.get(msg.coalesce_key)
                if older:
                    _carry_over(older, msg)
                _SEMANTIC_COALESCE_PENDING[msg.coalesce_key] = msg

        return await super().enqueue(msg.to_dict())

    async def dequeue(self) -> Optional[SemanticMsg]:
        """Get message from queue and deserialize to SemanticMsg object."""
        data_dict = await super().dequeue()
        if not data_dict:
            return None

        if "data" in data_dict and isinstance(data_dict["data"], str):
            try:
                return SemanticMsg.from_json(data_dict["data"])
            except Exception as e:
                logger.debug(f"[SemanticQueue] Failed to parse message data: {e}")
                return None

        try:
            return SemanticMsg.from_dict(data_dict)
        except Exception as e:
            logger.debug(f"[SemanticQueue] Failed to create SemanticMsg from dict: {e}")
            return None

    async def peek(self) -> Optional[SemanticMsg]:
        """Peek at message from queue."""
        data_dict = await super().peek()
        if not data_dict:
            return None

        if "data" in data_dict and isinstance(data_dict["data"], str):
            try:
                return SemanticMsg.from_json(data_dict["data"])
            except Exception:
                return None

        try:
            return SemanticMsg.from_dict(data_dict)
        except Exception:
            return None
