# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""``summarize=False`` on a content write: the file is stored and embedded from
its own text, but no LLM summary is generated for it, no ``.overview.md`` /
``.abstract.md`` is written for its directory, and the ancestor overviews are
not refreshed. Used for content that is already a document (e.g. user-written
technical docs), where an LLM summary adds cost and nothing else."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from openviking.server.identity import RequestContext, Role
from openviking.storage.queuefs.semantic_dag import SemanticDagExecutor
from openviking.storage.queuefs.semantic_msg import SemanticMsg
from openviking.storage.queuefs.semantic_processor import SemanticProcessor
from openviking_cli.session.user_id import UserIdentifier

ROOT = "wfs://resources/technical-docs/team-docs"
WRITTEN_AT = "2026-01-02T10:00:00.123456789+00:00"
TREE = {
    ROOT: [
        {"name": "Setup.md", "isDir": False},
        {"name": "Architecture.md", "isDir": False},
    ],
}


def _mock_transaction_layer(monkeypatch):
    monkeypatch.setattr(
        "openviking.storage.transaction.lock_context.LockContext.__aenter__",
        AsyncMock(return_value=MagicMock()),
    )
    monkeypatch.setattr(
        "openviking.storage.transaction.lock_context.LockContext.__aexit__",
        AsyncMock(return_value=False),
    )
    monkeypatch.setattr(
        "openviking.storage.transaction.get_lock_manager",
        lambda: MagicMock(),
    )


class _FakeVikingFS:
    def __init__(self, tree):
        self._tree = tree
        self.writes = []

    async def ls(self, uri, ctx=None):
        return self._tree.get(uri, [])

    async def stat(self, uri, ctx=None):
        return {"modTime": WRITTEN_AT}

    async def write_file(self, path, content, ctx=None):
        self.writes.append((path, content))

    def _uri_to_path(self, uri, ctx=None):
        return uri.replace("wfs://", "/local/acc1/")


class _RecordingProcessor:
    def __init__(self):
        self.summary_calls = 0
        self.overview_calls = 0
        self.vectorized_files = []
        self.vectorized_dirs = []

    async def _generate_single_file_summary(self, file_path, llm_sem=None, ctx=None):
        self.summary_calls += 1
        return {"name": file_path.split("/")[-1], "summary": "an LLM summary"}

    async def _generate_overview(self, dir_uri, file_summaries, children_abstracts):
        self.overview_calls += 1
        return "# overview"

    def _extract_abstract_from_overview(self, overview):
        return "abstract"

    def _enforce_size_limits(self, overview, abstract):
        return overview, abstract

    async def _vectorize_directory(
        self, uri, context_type, abstract, overview, ctx=None, semantic_msg_id=None
    ):
        self.vectorized_dirs.append(uri)

    async def _vectorize_single_file(
        self,
        parent_uri,
        context_type,
        file_path,
        summary_dict,
        ctx=None,
        semantic_msg_id=None,
        use_summary=False,
        prefetched_text=None,
    ):
        self.vectorized_files.append((file_path, summary_dict.get("summary"), use_summary))


class _RecordingTracker:
    def __init__(self):
        self.registered = []

    async def register(self, **kwargs):
        self.registered.append(kwargs)


def _executor(monkeypatch, processor, **kwargs):
    _mock_transaction_layer(monkeypatch)
    fake_fs = _FakeVikingFS(TREE)
    monkeypatch.setattr("openviking.storage.queuefs.semantic_dag.get_viking_fs", lambda: fake_fs)
    monkeypatch.setattr(
        "openviking.storage.queuefs.embedding_tracker.EmbeddingTaskTracker.get_instance",
        lambda: _RecordingTracker(),
    )
    ctx = RequestContext(user=UserIdentifier("acc1", "user1", "agent1"), role=Role.USER)
    executor = SemanticDagExecutor(
        processor=processor,
        context_type="resource",
        max_concurrent_llm=1,
        ctx=ctx,
        **kwargs,
    )
    return executor, fake_fs


async def _run_and_vectorize(executor):
    await executor.run(ROOT)
    # ``run`` starts the embedding calls as background tasks; let them finish.
    for _ in range(5):
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_summarize_false_skips_llm_and_sidecars_but_embeds_files(monkeypatch):
    processor = _RecordingProcessor()
    executor, fake_fs = _executor(monkeypatch, processor, summarize=False)

    await _run_and_vectorize(executor)

    assert processor.summary_calls == 0
    assert processor.overview_calls == 0
    assert fake_fs.writes == []
    # Both files are embedded from their own text (empty summary, no summary override).
    assert sorted(processor.vectorized_files) == [
        (f"{ROOT}/Architecture.md", "", False),
        (f"{ROOT}/Setup.md", "", False),
    ]
    assert processor.vectorized_dirs == []


@pytest.mark.asyncio
async def test_summarize_defaults_on(monkeypatch):
    processor = _RecordingProcessor()
    executor, fake_fs = _executor(monkeypatch, processor)

    await _run_and_vectorize(executor)

    assert processor.summary_calls == 2
    assert processor.overview_calls == 1
    assert processor.vectorized_dirs == [ROOT]


def test_semantic_msg_round_trips_summarize_and_defaults_on():
    msg = SemanticMsg(uri=ROOT, context_type="resource", summarize=False)
    assert SemanticMsg.from_dict(msg.to_dict()).summarize is False

    legacy = msg.to_dict()
    legacy.pop("summarize")
    assert SemanticMsg.from_dict(legacy).summarize is True


@pytest.mark.asyncio
async def test_parent_refresh_skipped_when_not_summarizing(monkeypatch):
    queue = MagicMock()
    queue.enqueue = AsyncMock()
    queue_manager = MagicMock()
    queue_manager.get_queue.return_value = queue
    monkeypatch.setattr("openviking.storage.queuefs.get_queue_manager", lambda: queue_manager)
    processor = SemanticProcessor()

    await processor._enqueue_parent_refresh(
        SemanticMsg(uri=ROOT, context_type="resource", summarize=False), ROOT
    )
    assert queue.enqueue.await_count == 0

    await processor._enqueue_parent_refresh(SemanticMsg(uri=ROOT, context_type="resource"), ROOT)
    assert queue.enqueue.await_count == 1


# --- An "unchanged" file is skipped only if the index already has its vector.
# A file's embedding can fail; with no summary to show a file was processed
# before, the index is the only record of it.


def _index_holding(monkeypatch, indexed, updated_at="2026-01-02T10:00:00.123Z"):
    """The vector index has records for ``indexed`` only; returns the looked-up URIs.
    A record carries the time its file was written, to the millisecond."""
    lookups = []

    async def fetch_by_uri(uri, ctx=None):
        lookups.append(uri)
        return {"uri": uri, "updated_at": updated_at} if uri in indexed else None

    service = MagicMock()
    service.vikingdb_manager.fetch_by_uri = fetch_by_uri
    monkeypatch.setattr("openviking.server.dependencies.get_service", lambda: service)
    return lookups


def _refresh_listing(changed_name):
    """A direct incremental refresh whose ``changes`` lists only ``changed_name``."""
    return {
        "incremental_update": True,
        "target_uri": ROOT,
        "changes": {"added": [f"{ROOT}/{changed_name}"]},
    }


def _embedded(processor):
    return sorted(path for path, _summary, _use_summary in processor.vectorized_files)


@pytest.mark.asyncio
async def test_unchanged_file_without_a_vector_is_embedded(monkeypatch):
    _index_holding(monkeypatch, indexed=set())
    processor = _RecordingProcessor()
    executor, _ = _executor(monkeypatch, processor, summarize=False, **_refresh_listing("Setup.md"))

    await _run_and_vectorize(executor)

    assert _embedded(processor) == [f"{ROOT}/Architecture.md", f"{ROOT}/Setup.md"]
    assert processor.summary_calls == 0


@pytest.mark.asyncio
async def test_unchanged_file_with_a_vector_is_not_re_embedded(monkeypatch):
    lookups = _index_holding(monkeypatch, indexed={f"{ROOT}/Architecture.md"})
    processor = _RecordingProcessor()
    executor, _ = _executor(monkeypatch, processor, summarize=False, **_refresh_listing("Setup.md"))

    await _run_and_vectorize(executor)

    assert _embedded(processor) == [f"{ROOT}/Setup.md"]
    # The changed file is embedded without asking the index.
    assert lookups == [f"{ROOT}/Architecture.md"]


@pytest.mark.asyncio
@pytest.mark.parametrize("updated_at", ["2026-01-02T09:00:00.000Z", None])
async def test_unchanged_file_with_a_vector_of_older_text_is_embedded(monkeypatch, updated_at):
    # The file was replaced earlier, and embedding its new text failed.
    _index_holding(monkeypatch, indexed={f"{ROOT}/Architecture.md"}, updated_at=updated_at)
    processor = _RecordingProcessor()
    executor, _ = _executor(monkeypatch, processor, summarize=False, **_refresh_listing("Setup.md"))

    await _run_and_vectorize(executor)

    assert _embedded(processor) == [f"{ROOT}/Architecture.md", f"{ROOT}/Setup.md"]


@pytest.mark.asyncio
async def test_index_lookup_failure_re_embeds(monkeypatch):
    def no_service():
        raise RuntimeError("OpenVikingService not initialized")

    monkeypatch.setattr("openviking.server.dependencies.get_service", no_service)
    processor = _RecordingProcessor()
    executor, _ = _executor(monkeypatch, processor, summarize=False, **_refresh_listing("Setup.md"))

    await _run_and_vectorize(executor)

    assert _embedded(processor) == [f"{ROOT}/Architecture.md", f"{ROOT}/Setup.md"]


@pytest.mark.asyncio
async def test_summarized_refresh_never_asks_the_index(monkeypatch):
    lookups = _index_holding(monkeypatch, indexed=set())
    processor = _RecordingProcessor()
    executor, _ = _executor(monkeypatch, processor, **_refresh_listing("Setup.md"))

    await _run_and_vectorize(executor)

    assert lookups == []
