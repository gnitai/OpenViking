# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""A folder whose summary isn't written yet. A person or an agent asking for it
reads "not ready"; the server's own code must see that there is none, or it
would store and embed that text as if it were the summary."""

from types import SimpleNamespace

import pytest

from openviking.core.directories import DirectoryInitializer
from openviking.pyagfs import AGFSNotFoundError
from openviking.server.identity import RequestContext, Role
from openviking.service.fs_service import FSService
from openviking.service.reindex_executor import ReindexExecutor
from openviking.storage.queuefs.semantic_dag import SemanticDagExecutor
from openviking.storage.viking_fs import VikingFS
from openviking_cli.exceptions import NotFoundError
from openviking_cli.session.user_id import UserIdentifier

FOLDER = "wfs://resources/docs"
CTX = RequestContext(user=UserIdentifier("acc1", "user1", "agent1"), role=Role.USER)


class _FolderWithoutSummary:
    """Storage that holds the folder ``docs`` and no file in it."""

    def stat(self, path):
        if path.endswith("/docs"):
            return {"name": "docs", "isDir": True}
        raise AGFSNotFoundError(f"not found: {path}")

    def read(self, path, offset=0, size=-1, stream=False):
        raise AGFSNotFoundError(f"not found: {path}")


@pytest.fixture
def viking_fs():
    return VikingFS(agfs=_FolderWithoutSummary())


@pytest.mark.asyncio
@pytest.mark.parametrize("level", ["abstract", "overview"])
async def test_a_caller_reads_that_it_is_not_ready(viking_fs, level):
    text = await getattr(FSService(viking_fs), level)(FOLDER, ctx=CTX)
    assert text.endswith(f"[Directory {level} is not ready]")


@pytest.mark.asyncio
@pytest.mark.parametrize("level", ["abstract", "overview"])
async def test_a_missing_folder_is_not_found(viking_fs, level):
    with pytest.raises(NotFoundError):
        await getattr(FSService(viking_fs), level)("wfs://resources/gone", ctx=CTX)


@pytest.mark.asyncio
async def test_a_parent_overview_gets_no_text_for_it(viking_fs):
    executor = SimpleNamespace(_viking_fs=viking_fs, _ctx=CTX)
    node = SimpleNamespace(children_dirs=[FOLDER], children_abstracts=[None])

    abstracts, _misses = await SemanticDagExecutor._finalize_children_abstracts(executor, node)

    assert abstracts == [{"name": "docs", "abstract": ""}]


@pytest.mark.asyncio
async def test_reindex_finds_nothing_to_embed(viking_fs, monkeypatch):
    monkeypatch.setattr("openviking.service.reindex_executor.get_viking_fs", lambda: viking_fs)

    assert await ReindexExecutor._read_directory_abstract(None, FOLDER, ctx=CTX) == ""
    assert await ReindexExecutor._read_directory_overview(None, FOLDER, ctx=CTX) == ""


@pytest.mark.asyncio
async def test_a_half_created_preset_folder_is_created_again(viking_fs, monkeypatch):
    initializer = DirectoryInitializer(vikingdb=None)
    monkeypatch.setattr(initializer, "_get_viking_fs", lambda: viking_fs)

    assert await initializer._check_agfs_files_exist(FOLDER, ctx=CTX) is False
