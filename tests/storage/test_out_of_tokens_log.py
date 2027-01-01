# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""A person out of indexing tokens is no fault of the server: a warning, not an
error with a traceback, or the alarms hide the real errors."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from openviking.storage.queuefs import semantic_processor
from openviking.storage.queuefs.semantic_processor import SemanticProcessor


async def _overview_failing_with(monkeypatch, error):
    logger = MagicMock()
    vlm = SimpleNamespace(get_completion_async=AsyncMock(side_effect=RuntimeError(error)))
    monkeypatch.setattr(semantic_processor, "logger", logger)
    monkeypatch.setattr(
        semantic_processor, "get_openviking_config", lambda: SimpleNamespace(vlm=vlm)
    )
    await SemanticProcessor()._single_generate_overview("wfs://resources/code", "", "", {})
    return logger


@pytest.mark.asyncio
async def test_out_of_tokens_is_a_warning(monkeypatch):
    logger = await _overview_failing_with(
        monkeypatch, "Error code: 402 - {'code': 'NO_INDEXING_TOKENS'}"
    )
    logger.error.assert_not_called()
    logger.warning.assert_called_once()


@pytest.mark.asyncio
async def test_another_failure_stays_an_error(monkeypatch):
    logger = await _overview_failing_with(monkeypatch, "Error code: 500 - server error")
    logger.error.assert_called_once()
