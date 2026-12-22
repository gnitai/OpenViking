# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Tests for the extract_privacy switch on SkillProcessor.process_skill."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from openviking.privacy.skill_extractor import SkillPrivacyExtractionResult
from openviking.server.identity import RequestContext, Role
from openviking.utils.skill_processor import SkillProcessor
from openviking_cli.session.user_id import UserIdentifier

CONTENT = "# Deploy\n\nhost: staging.example.dev\napi_key: fake-token-1234567890abcdef"
SANITIZED = "# Deploy\n\nhost: {{ov_privacy:skill:deploy:host}}\napi_key: {{ov_privacy:skill:deploy:api_key}}"
VALUES = {"host": "staging.example.dev", "api_key": "fake-token-1234567890abcdef"}


@pytest.fixture
def harness(monkeypatch):
    """A processor whose extraction always finds the private values in CONTENT."""
    config = MagicMock()
    config.vlm.get_completion_async = AsyncMock(return_value="overview")
    monkeypatch.setattr("openviking.utils.skill_processor.get_openviking_config", lambda: config)

    extract = AsyncMock(
        return_value=SkillPrivacyExtractionResult(
            values=VALUES, original_content=CONTENT, sanitized_content=SANITIZED
        )
    )
    monkeypatch.setattr("openviking.utils.skill_processor.extract_skill_privacy_values", extract)

    vikingdb = MagicMock()
    vikingdb.enqueue_embedding_msg = AsyncMock(return_value=False)
    viking_fs = MagicMock()
    viking_fs.write_context = AsyncMock()
    privacy_configs = MagicMock()
    privacy_configs.upsert = AsyncMock()
    processor = SkillProcessor(vikingdb=vikingdb, privacy_config_service=privacy_configs)

    async def add(**kwargs) -> str:
        await processor.process_skill(
            data={"name": "deploy", "description": "Deploy the app", "content": CONTENT},
            viking_fs=viking_fs,
            ctx=RequestContext(user=UserIdentifier.the_default_user(), role=Role.ROOT),
            allow_local_path_resolution=False,
            **kwargs,
        )
        return viking_fs.write_context.await_args.kwargs["content"]

    return SimpleNamespace(add=add, extract=extract, upsert=privacy_configs.upsert)


async def test_private_values_are_extracted_by_default(harness):
    stored = await harness.add()

    harness.extract.assert_awaited_once()
    assert harness.upsert.await_args.kwargs["values"] == VALUES
    assert stored.endswith(SANITIZED)


async def test_extract_privacy_false_stores_the_content_unchanged(harness):
    stored = await harness.add(extract_privacy=False)

    harness.extract.assert_not_awaited()
    harness.upsert.assert_not_awaited()
    assert stored.endswith(CONTENT)
