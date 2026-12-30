# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Refreshes for one directory coalesce: only the newest message runs. It must do
the work of the ones it replaced, or their files keep their old vectors."""

from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from openviking.storage.queuefs import semantic_queue
from openviking.storage.queuefs.named_queue import NamedQueue
from openviking.storage.queuefs.semantic_msg import SemanticMsg
from openviking.storage.queuefs.semantic_processor import SemanticProcessor
from openviking.storage.queuefs.semantic_queue import SemanticQueue

ROOT = "wfs://resources/docs"
A, B = f"{ROOT}/a.md", f"{ROOT}/b.md"


class _Harness:
    """The real queue and processor, with storage and the directory run faked."""

    def __init__(self, monkeypatch):
        self.key = f"resource|acc|u|a|{ROOT}/{uuid4().hex}"
        self.stored = []
        self.runs = []
        self.during_run = None

        async def store(_queue, data):
            self.stored.append(data)
            return "queued-id"

        monkeypatch.setattr(NamedQueue, "enqueue", store)
        self.queue = SemanticQueue(MagicMock(), "/queue", "semantic")
        self.processor = SemanticProcessor()
        self.processor._enqueue_parent_refresh = AsyncMock()
        # The real one pauses the queue for minutes after a permanent error.
        self.processor._circuit_breaker = MagicMock(retry_after=0)

        manager = MagicMock(SEMANTIC="semantic")
        manager.get_queue.return_value = self.queue
        monkeypatch.setattr("openviking.storage.queuefs.get_queue_manager", lambda: manager)

        module = "openviking.storage.queuefs.semantic_processor"
        monkeypatch.setattr(f"{module}.get_viking_fs", lambda: MagicMock())
        monkeypatch.setattr(
            f"{module}.SemanticLockScope.resolve", AsyncMock(return_value=MagicMock())
        )
        harness = self

        class _Executor:
            stale = False
            write_failed = False

            def __init__(self, **kwargs):
                self.kwargs = kwargs

            async def run(self, _uri):
                harness.runs.append(self.kwargs)
                if harness.during_run:
                    during_run, harness.during_run = harness.during_run, None
                    await during_run()

            def get_stats(self):
                return MagicMock()

        monkeypatch.setattr(f"{module}.SemanticDagExecutor", _Executor)

    async def save(self, uri, kind="modified", **kwargs):
        await self.queue.enqueue(
            SemanticMsg(
                uri=ROOT,
                context_type="resource",
                coalesce_key=self.key,
                changes={kind: [uri]},
                **kwargs,
            )
        )

    async def work(self):
        """Process every stored message, re-enqueued ones included."""
        for _ in range(10):
            if not self.stored:
                return
            await self.processor.on_dequeue(self.stored.pop(0))
        raise AssertionError("the queue never drains")

    def changed(self):
        """The files each run was told had changed."""
        return [
            {uri for uris in (run["changes"] or {}).values() for uri in uris} for run in self.runs
        ]


@pytest.fixture
def harness(monkeypatch):
    return _Harness(monkeypatch)


@pytest.mark.asyncio
async def test_newest_refresh_covers_the_files_of_the_ones_it_replaced(harness):
    await harness.save(A)
    await harness.save(B)
    await harness.work()

    assert harness.changed() == [{A, B}]


@pytest.mark.asyncio
async def test_finished_work_is_not_repeated(harness):
    await harness.save(A)
    await harness.work()
    await harness.save(B)
    await harness.work()

    assert harness.changed() == [{A}, {B}]
    assert harness.key not in semantic_queue._SEMANTIC_COALESCE_PENDING


@pytest.mark.asyncio
async def test_save_during_a_run_does_not_repeat_the_running_files(harness):
    # The run in progress stays valid and writes A's summary itself.
    harness.during_run = lambda: harness.save(B)
    await harness.save(A)
    await harness.work()

    assert harness.changed() == [{A}, {B}]


@pytest.mark.asyncio
async def test_failed_refresh_is_retried_with_all_its_files(harness):
    async def fail():
        raise RuntimeError("connection reset")

    harness.during_run = fail
    await harness.save(A)
    await harness.save(B)
    await harness.work()

    assert harness.changed() == [{A, B}, {A, B}]
    assert harness.key not in semantic_queue._SEMANTIC_COALESCE_PENDING


@pytest.mark.asyncio
async def test_retry_does_not_drop_a_newer_save(harness):
    async def save_then_fail():
        await harness.save(B)
        raise RuntimeError("connection reset")

    harness.during_run = save_then_fail
    await harness.save(A)
    await harness.work()

    assert harness.changed() == [{A}, {A, B}]


@pytest.mark.asyncio
async def test_dropped_refresh_is_forgotten(harness):
    async def fail():
        raise RuntimeError("400 invalid_request_error: context_length_exceeded")

    harness.during_run = fail
    with patch(
        "openviking.storage.queuefs.semantic_processor.classify_api_error",
        return_value="permanent",
    ):
        await harness.save(A)
        await harness.work()
    await harness.save(B)
    await harness.work()

    assert harness.changed() == [{A}, {B}]


@pytest.mark.asyncio
async def test_last_change_to_a_file_wins(harness):
    await harness.save(A, "added")
    await harness.save(B, "added")
    await harness.save(A, "deleted")
    await harness.work()

    assert [run["changes"] for run in harness.runs] == [{"deleted": [A], "added": [B]}]


@pytest.mark.asyncio
async def test_what_a_replaced_refresh_asked_for_is_still_done(harness):
    await harness.save(A, summarize=True, recursive=True, skip_vectorization=False)
    await harness.save(B, summarize=False, recursive=False, skip_vectorization=True)
    await harness.work()

    (run,) = harness.runs
    assert (run["summarize"], run["recursive"], run["skip_vectorization"]) == (True, True, False)


@pytest.mark.asyncio
async def test_not_summarized_saves_stay_not_summarized(harness):
    await harness.save(A, summarize=False)
    await harness.save(B, summarize=False)
    await harness.work()

    (run,) = harness.runs
    assert run["summarize"] is False


@pytest.mark.asyncio
async def test_replacing_a_full_refresh_stays_full(harness):
    await harness.queue.enqueue(
        SemanticMsg(uri=ROOT, context_type="resource", coalesce_key=harness.key)
    )
    await harness.save(B)
    await harness.work()

    (run,) = harness.runs
    assert run["changes"] is None
    assert run["incremental_update"] is False
