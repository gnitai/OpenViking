# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""A semantic message carries the requesting user's LLM-gateway JWT through the
durable queue. Whoever holds it can act as that user, so it must reach the
worker but never a log line."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from openviking.storage.queuefs.semantic_msg import SemanticMsg
from openviking.storage.queuefs.semantic_processor import SemanticProcessor

TOKEN = "made-up-token"


def _msg() -> SemanticMsg:
    return SemanticMsg(
        uri="wfs://resources/code/repo", context_type="resource", llm_auth_token=TOKEN
    )


def test_printed_message_leaves_the_token_out():
    msg = _msg()

    for text in (str(msg), repr(msg), f"{msg}", repr([msg])):
        assert TOKEN not in text
        assert msg.uri in text


def test_queue_still_carries_the_token():
    assert SemanticMsg.from_json(_msg().to_json()).llm_auth_token == TOKEN


@pytest.mark.asyncio
async def test_worker_does_not_log_the_token(monkeypatch):
    logger = MagicMock()
    monkeypatch.setattr("openviking.storage.queuefs.semantic_processor.logger", logger)
    # Ends the run right after the message is logged.
    monkeypatch.setattr(
        "openviking.storage.queuefs.semantic_processor.SemanticLockScope.resolve",
        AsyncMock(side_effect=RuntimeError("stop here")),
    )
    processor = SemanticProcessor()
    processor._reenqueue_semantic_msg = AsyncMock()

    await processor.on_dequeue(_msg().to_dict())

    logged = str(logger.mock_calls)
    assert "Processing semantic generation for" in logged
    assert TOKEN not in logged
