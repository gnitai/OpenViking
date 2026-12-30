# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""One refresh runs per directory at a time. Saves that arrive meanwhile wait and
become one next refresh, so files are neither summarized again nor forgotten.

These use the real queue worker, processor and directory run. Only the storage,
the LLM and the embedder are fake."""

import asyncio
import json
import threading
from collections import Counter
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from openviking.storage.queuefs import queue_manager as queue_manager_module
from openviking.storage.queuefs import semantic_queue
from openviking.storage.queuefs.embedding_tracker import EmbeddingTaskTracker
from openviking.storage.queuefs.queue_manager import QueueManager
from openviking.storage.queuefs.semantic_msg import SemanticMsg
from openviking.storage.queuefs.semantic_processor import SemanticProcessor
from openviking.storage.transaction import LockHandoffRef
from openviking.telemetry.request_wait_tracker import get_request_wait_tracker


class _QueueStore:
    """The queue's storage: a message is deleted by its ack, not when it is read."""

    def __init__(self):
        self.lock = threading.Lock()
        self.pending = []
        self.unacked = {}
        self.fail_enqueue = False

    def mkdir(self, _path):
        pass

    def read(self, path):
        with self.lock:
            if path.endswith("/size"):
                return str(len(self.pending)).encode()
            if not self.pending:
                return b"{}"
            queue_id, data = self.pending.pop(0)
            self.unacked[queue_id] = data
            return json.dumps({"id": queue_id, "data": data}).encode()

    def write(self, path, data):
        with self.lock:
            if path.endswith("/ack"):
                self.unacked.pop(data.decode(), None)
                return ""
            if self.fail_enqueue:
                raise OSError("queue storage is down")
            queue_id = uuid4().hex
            self.pending.append((queue_id, data.decode()))
            return queue_id


class _FileStore:
    def __init__(self):
        self.files = {}

    async def ls(self, uri, ctx=None):
        prefix = f"{uri}/"
        names = [path[len(prefix) :] for path in list(self.files) if path.startswith(prefix)]
        return [{"name": name, "isDir": False} for name in names if "/" not in name]

    async def read_file(self, path, ctx=None):
        return self.files[path]

    async def write_file(self, path, content, ctx=None):
        self.files[path] = content

    def _uri_to_path(self, uri, ctx=None):
        return uri


class _App:
    def __init__(self, monkeypatch, max_concurrent=100):
        self.root = f"wfs://resources/{uuid4().hex}"
        self.max_concurrent = max_concurrent
        self.fs = _FileStore()
        self.queue_store = _QueueStore()
        self.summaries = Counter()
        self.embedded = Counter()
        self.release = threading.Event()  # LLM calls wait for it
        self.errors = []  # raised by the next overview calls
        self.summary_errors = []  # raised by the next file summary calls
        self.monkeypatch = monkeypatch
        module = "openviking.storage.queuefs"
        monkeypatch.setattr(f"{module}.semantic_processor.get_viking_fs", lambda: self.fs)
        monkeypatch.setattr(f"{module}.semantic_dag.get_viking_fs", lambda: self.fs)

        def no_locks():
            raise RuntimeError("no lock manager")

        monkeypatch.setattr("openviking.storage.transaction.get_lock_manager", no_locks)
        self.start()

    def start(self):
        self.processor = processor = SemanticProcessor()
        # The real one pauses the queue for minutes after a permanent error.
        processor._circuit_breaker = MagicMock(retry_after=0)
        processor._enqueue_parent_refresh = AsyncMock()

        async def summarize(path, llm_sem=None, ctx=None):
            self.summaries[path] += 1
            text = self.fs.files[path]
            await self._llm()
            if self.summary_errors:
                raise self.summary_errors.pop(0)
            return {"name": path.rsplit("/", 1)[1], "summary": f"about {text}"}

        async def overview(_uri, files, _children, llm_sem=None):
            await self._llm()
            if self.errors:
                raise self.errors.pop(0)
            return "\n".join(f"### {f['name']}\n{f['summary']}" for f in files)

        async def embed_file(*, file_path, semantic_msg_id, **_kwargs):
            self.embedded[file_path] += 1
            await EmbeddingTaskTracker.get_instance().decrement(semantic_msg_id)

        async def embed_directory(*_args, semantic_msg_id, **_kwargs):
            for _ in range(2):
                await EmbeddingTaskTracker.get_instance().decrement(semantic_msg_id)

        processor._generate_single_file_summary = summarize
        processor._generate_overview = overview
        processor._vectorize_single_file = embed_file
        processor._vectorize_directory = embed_directory

        self.manager = QueueManager(self.queue_store, max_concurrent_semantic=self.max_concurrent)
        self.manager._poll_interval = 0.01
        self.monkeypatch.setattr(queue_manager_module, "_instance", self.manager)
        self.queue = self.manager.get_queue(
            QueueManager.SEMANTIC, dequeue_handler=processor, allow_create=True
        )
        self.manager.start()

    async def _llm(self):
        while not self.release.is_set():
            await asyncio.sleep(0.005)

    def msg(self, uri, kind="modified", root=None, user="u", **kwargs):
        root = root or self.root
        return SemanticMsg(
            uri=root,
            context_type=kwargs.pop("context_type", "resource"),
            user_id=user,
            coalesce_key=f"{user}|{root}",
            changes={kind: [uri]},
            **kwargs,
        )

    async def save(self, name, text="new", root=None, **kwargs):
        """Store a file and its refresh, then let the worker pick the refresh up."""
        uri = f"{root or self.root}/{name}"
        self.fs.files[uri] = text
        await self.queue.enqueue(self.msg(uri, root=root, **kwargs))
        await self.picked_up()
        return uri

    async def picked_up(self):
        for _ in range(400):
            if not self.queue_store.pending:
                break
            await asyncio.sleep(0.005)
        else:
            raise AssertionError("the worker has no free slot")
        await asyncio.sleep(0.03)

    def existing(self, count):
        names = [f"f{i}.md" for i in range(count)]
        for name in names:
            self.fs.files[f"{self.root}/{name}"] = "old"
        self.fs.files[f"{self.root}/.overview.md"] = "\n".join(
            f"### {name}\nabout old" for name in names
        )
        return names

    async def finish(self):
        self.release.set()
        await self.manager.wait_complete(timeout=10, poll_interval=0.02)
        await asyncio.sleep(0.03)  # the last ack follows the last status change

    def overview(self, root=None):
        text = self.fs.files[f"{root or self.root}/.overview.md"]
        return self.processor._parse_overview_md(text)

    def assert_nothing_left(self):
        for state in ("PENDING", "RUNNING", "WAITING"):
            left = getattr(semantic_queue, f"_SEMANTIC_COALESCE_{state}")
            assert not [key for key in left if self.root in key], state
        assert not self.queue_store.pending
        assert not self.queue_store.unacked


@pytest.fixture
def app(monkeypatch):
    app = _App(monkeypatch)
    yield app
    app.release.set()
    app.manager.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [10, 30])
async def test_files_edited_together_are_summarized_once(app, count):
    names = app.existing(count)
    for name in names:
        await app.save(name)
    await app.finish()

    assert sum(app.summaries.values()) == count
    assert sum(app.embedded.values()) == count
    assert app.overview() == dict.fromkeys(names, "about new")
    app.assert_nothing_left()


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [10, 30])
async def test_files_created_together_are_summarized_at_most_twice(app, count):
    names = [f"f{i}.md" for i in range(count)]
    for name in names:
        await app.save(name, kind="added")
    await app.finish()

    assert max(app.summaries.values()) <= 2
    assert app.overview() == dict.fromkeys(names, "about new")
    app.assert_nothing_left()


@pytest.mark.asyncio
async def test_file_edited_again_during_its_own_run_gets_its_last_text(app):
    app.existing(2)
    await app.save("f0.md", "first")
    await app.save("f0.md", "second")
    await app.finish()

    assert app.overview() == {"f0.md": "about second", "f1.md": "about old"}
    assert sum(app.summaries.values()) == 2


@pytest.mark.asyncio
async def test_not_summarized_saves_are_embedded_once(app):
    names = app.existing(10)
    app.monkeypatch.setattr(
        "openviking.storage.queuefs.semantic_dag.SemanticDagExecutor._has_vector",
        AsyncMock(return_value=True),
    )
    for name in names:
        await app.save(name, summarize=False)
    await app.finish()

    assert not app.summaries
    assert set(app.embedded.values()) == {1}
    assert len(app.embedded) == 10


@pytest.mark.asyncio
async def test_memory_directory_saves_are_summarized_once(app):
    names = app.existing(10)
    for name in names:
        await app.save(name, context_type="memory")
    await app.finish()

    assert sum(app.summaries.values()) == 10
    assert app.overview() == dict.fromkeys(names, "about new")
    app.assert_nothing_left()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("connection reset"),  # retried
        RuntimeError("Error code: 401 - invalid api key"),  # dropped
        RuntimeError("context_length_exceeded"),  # dropped
    ],
)
async def test_next_run_covers_a_failed_one(app, error):
    app.existing(3)
    # Overview errors of a resource directory are swallowed, a memory one's are not.
    app.errors = [error]
    await app.save("f0.md", context_type="memory")
    await app.save("f1.md", context_type="memory")
    await app.finish()

    assert app.overview() == {"f0.md": "about new", "f1.md": "about new", "f2.md": "about old"}
    app.assert_nothing_left()


@pytest.mark.asyncio
async def test_next_run_covers_one_whose_token_was_refused(app):
    app.existing(3)
    app.summary_errors = [RuntimeError("Error code: 401 - {'code': 'INVALID_BEARER_TOKEN'}")]
    await app.save("f0.md", llm_auth_token="expired")
    await app.save("f1.md", llm_auth_token="fresh")
    await app.finish()

    assert app.overview() == {"f0.md": "about new", "f1.md": "about new", "f2.md": "about old"}
    app.assert_nothing_left()


@pytest.mark.asyncio
async def test_next_run_covers_an_overview_that_could_not_be_stored(app):
    app.existing(3)
    write_file, failed = app.fs.write_file, []

    async def fail_once(path, content, ctx=None):
        if path.endswith(".overview.md") and not failed:
            failed.append(path)
            raise OSError("storage is down")
        await write_file(path, content, ctx)

    app.fs.write_file = fail_once
    await app.save("f0.md")
    await app.save("f1.md")
    await app.finish()

    assert app.overview() == {"f0.md": "about new", "f1.md": "about new", "f2.md": "about old"}


@pytest.mark.asyncio
async def test_open_circuit_breaker_keeps_all_changes(app):
    from openviking.utils.circuit_breaker import CircuitBreakerOpen

    app.existing(3)
    app.processor._circuit_breaker.check.side_effect = [CircuitBreakerOpen("open")] * 3 + [
        None
    ] * 10
    await app.save("f0.md")
    await app.save("f1.md")
    await app.finish()

    assert app.overview() == {"f0.md": "about new", "f1.md": "about new", "f2.md": "about old"}
    app.assert_nothing_left()


@pytest.mark.asyncio
async def test_waiting_refresh_stays_stored_until_it_runs(app):
    app.existing(2)
    await app.save("f0.md")
    await app.save("f1.md")

    stored = [json.loads(data)["changes"] for data in app.queue_store.unacked.values()]
    assert stored == [{"modified": [f"{app.root}/{name}"]} for name in ("f0.md", "f1.md")]
    await app.finish()
    app.assert_nothing_left()


@pytest.mark.asyncio
async def test_restart_recovers_the_running_and_the_waiting_refreshes(app):
    names = app.existing(4)
    recovered = []
    # f0 was running, f1 and then f2 (which carries f1) waited for it.
    for version, changed in ((7, ["f0.md"]), (8, ["f1.md"]), (9, ["f1.md", "f2.md"])):
        msg = app.msg("", coalesce_version=version)
        msg.changes = {"modified": [f"{app.root}/{name}" for name in changed]}
        recovered.append((uuid4().hex, msg.to_json()))
    for name in names:
        app.fs.files[f"{app.root}/{name}"] = "new"
    with app.queue_store.lock:
        app.queue_store.pending.extend(recovered)
    await app.picked_up()
    await app.save("f3.md")
    await app.finish()

    assert app.overview() == dict.fromkeys(names, "about new")
    assert sum(app.summaries.values()) == 4
    app.assert_nothing_left()


@pytest.mark.asyncio
async def test_waiting_refreshes_leave_the_worker_free(monkeypatch):
    app = _App(monkeypatch, max_concurrent=2)
    other = f"{app.root}-other"
    try:
        for name in app.existing(5):
            await app.save(name)
        uri = await app.save("a.md", root=other)

        # The other directory is being worked on while five saves wait here.
        assert app.summaries[uri] == 1
        await app.finish()
        assert app.overview(other) == {"a.md": "about new"}
    finally:
        app.release.set()
        app.manager.stop()


@pytest.mark.asyncio
async def test_refreshes_of_two_users_run_apart(app):
    app.existing(2)
    await app.save("f0.md", user="u1", llm_auth_token="t1")
    await app.save("f1.md", user="u2", llm_auth_token="t2")

    assert dict(app.summaries) == {f"{app.root}/f0.md": 1, f"{app.root}/f1.md": 1}
    await app.finish()
    assert sum(app.summaries.values()) == 2


@pytest.mark.asyncio
async def test_waiting_request_completes_after_its_own_run(app):
    app.existing(2)
    tracker = get_request_wait_tracker()
    telemetry_id = uuid4().hex
    uri = f"{app.root}/f1.md"
    msg = app.msg(uri, telemetry_id=telemetry_id)
    tracker.register_request(telemetry_id)
    tracker.register_semantic_root(telemetry_id, msg.id)
    try:
        await app.save("f0.md")
        app.fs.files[uri] = "new"
        await app.queue.enqueue(msg)
        await app.picked_up()
        assert not tracker.is_complete(telemetry_id)
        # A caller that waits for the whole queue must not miss it either.
        assert (await app.queue.get_status()).in_progress == 2

        app.release.set()
        await tracker.wait_for_request(telemetry_id, timeout=10)
        assert app.overview()["f1.md"] == "about new"
        status = tracker.build_queue_status(telemetry_id)["Semantic"]
        assert (status["requeue_count"], status["error_count"]) == (0, 0)
    finally:
        tracker.cleanup(telemetry_id)


@pytest.mark.asyncio
async def test_refresh_that_owns_a_lock_neither_waits_nor_is_replaced(app):
    app.existing(2)
    app.monkeypatch.setattr(
        "openviking.storage.queuefs.semantic_processor.SemanticLockScope.resolve",
        AsyncMock(return_value=MagicMock(lock=AsyncMock(handle=None))),
    )
    await app.save("f0.md")
    uri = await app.save("f1.md", lock_handoff=LockHandoffRef("lock-1", ("/x/.path.ovlock",)))

    assert app.summaries[uri] == 1
    await app.finish()
    app.assert_nothing_left()


@pytest.mark.asyncio
async def test_failed_enqueue_does_not_replace_the_waiting_refresh(app):
    app.existing(3)
    await app.save("f0.md")
    await app.save("f1.md")
    app.queue_store.fail_enqueue = True
    with pytest.raises(OSError):
        await app.save("f2.md")
    app.queue_store.fail_enqueue = False
    await app.finish()

    assert app.overview()["f1.md"] == "about new"
    app.assert_nothing_left()


@pytest.mark.asyncio
async def test_next_run_covers_a_cancelled_one(app):
    app.existing(3)
    started = asyncio.Event()

    async def cancelled_run(*_args, **_kwargs):
        started.set()
        raise asyncio.CancelledError

    from openviking.storage.queuefs.semantic_dag import SemanticDagExecutor

    run = SemanticDagExecutor.run

    async def cancel_first(self, uri):
        if not started.is_set():
            while not app.release.is_set():
                await asyncio.sleep(0.005)
            await cancelled_run()
        await run(self, uri)

    app.monkeypatch.setattr(SemanticDagExecutor, "run", cancel_first)
    await app.save("f0.md")
    await app.save("f1.md")
    app.release.set()
    for _ in range(200):
        if app.overview()["f1.md"] == "about new":
            break
        await asyncio.sleep(0.01)

    assert app.overview() == {"f0.md": "about new", "f1.md": "about new", "f2.md": "about old"}
