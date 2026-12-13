"""异步摄入与发布终态测试

验收标准 C8：上传文件后立即返回 task_id，不阻塞请求线程。
同时覆盖：
- 任务状态机 pending → running → done / error
- 孤儿任务（进程重启）回收逻辑
- Redis 不可用时进度读取降级
- 发布回执、迟到事件与停机清理
"""
from __future__ import annotations

import asyncio
from datetime import timedelta
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio

import config
from backend.db.models import utcnow
from backend.db.session import session_scope
from backend.repositories import IngestTaskRepository
from backend.services import ingest_service
from backend.services.ingest_service import (
    STALE_ERROR,
    _run_task,
    _update_progress,
    enqueue,
    sweep_stale,
)


# ---------------------------------------------------------------------------
# 状态机：create → mark_running → mark_done
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_task_lifecycle_ok(db):
    """pending → running → done 状态转换正确，chunk_count 写入。"""
    async with session_scope() as s:
        task = await IngestTaskRepository(s).create(
            filename="test.md", size_bytes=1024, task_id="task-ok-1"
        )

    assert task.status == "pending"

    async with session_scope() as s:
        claimed = await IngestTaskRepository(s).mark_running("task-ok-1")
    assert claimed is True

    async with session_scope() as s:
        done = await IngestTaskRepository(s).mark_done("task-ok-1", chunk_count=7)
    assert done is True

    async with session_scope() as s:
        t = await IngestTaskRepository(s).get("task-ok-1")
    assert t.status == "done"
    assert t.chunk_count == 7
    assert t.finished_at is not None


# ---------------------------------------------------------------------------
# 状态机：mark_running CAS 防双认领
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_mark_running_cas_prevents_double_claim(db):
    """两次 mark_running：第一次返回 True，第二次返回 False。"""
    async with session_scope() as s:
        await IngestTaskRepository(s).create(
            filename="double.md", size_bytes=512, task_id="task-cas"
        )

    async with session_scope() as s:
        first = await IngestTaskRepository(s).mark_running("task-cas")
    async with session_scope() as s:
        second = await IngestTaskRepository(s).mark_running("task-cas")

    assert first is True
    assert second is False  # 已是 running，WHERE status='pending' 不命中


# ---------------------------------------------------------------------------
# 状态机：mark_error
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_task_lifecycle_error(db):
    """pending → running → error，error 字段写入。"""
    async with session_scope() as s:
        await IngestTaskRepository(s).create(
            filename="bad.md", size_bytes=256, task_id="task-err"
        )

    async with session_scope() as s:
        await IngestTaskRepository(s).mark_running("task-err")
    async with session_scope() as s:
        await IngestTaskRepository(s).mark_error("task-err", error="embedding 失败")

    async with session_scope() as s:
        t = await IngestTaskRepository(s).get("task-err")
    assert t.status == "error"
    assert "embedding 失败" in t.error


@pytest.mark.asyncio
async def test_pending_cannot_publish_but_can_fail(db):
    async with session_scope() as s:
        repo = IngestTaskRepository(s)
        await repo.create(task_id="pending", filename="p.md", size_bytes=1)
        assert not await repo.mark_done("pending", chunk_count=1)
        assert await repo.mark_error("pending", error="入队失败")


@pytest.mark.asyncio
@pytest.mark.parametrize("first", ["done", "error"])
async def test_late_writes_preserve_first_terminal_result(db, first):
    async with session_scope() as s:
        repo = IngestTaskRepository(s)
        await repo.create(task_id="late", filename="a.md", size_bytes=1)
        await repo.mark_running("late")
        if first == "done":
            assert await repo.mark_done("late", chunk_count=3)
        else:
            assert await repo.mark_error("late", error="timeout")

    async with session_scope() as s:
        repo = IngestTaskRepository(s)
        original = await repo.get("late")
        finished_at = original.finished_at
        done = await repo.mark_done("late", chunk_count=9)
        failed = await repo.mark_error("late", error="late failure")

    assert (done, failed) == (False, False)
    async with session_scope() as s:
        task = await IngestTaskRepository(s).get("late")
    assert task.status == first and task.finished_at == finished_at
    assert (task.chunk_count, task.error) == ((3, None) if first == "done" else (None, "timeout"))


# ---------------------------------------------------------------------------
# sweep_stale：超时未结束的任务标 error，新任务不动
# ---------------------------------------------------------------------------

async def _age(task_id: str, hours: float) -> None:
    async with session_scope() as s:
        task = await IngestTaskRepository(s).get(task_id)
        task.created_at = utcnow() - timedelta(hours=hours)


@pytest.mark.asyncio
async def test_mark_done_rejects_expired_running_task_before_sweep(db, monkeypatch):
    monkeypatch.setattr(config, "INGEST_STALE_SECONDS", 17)
    now = utcnow()
    cutoff = now - timedelta(seconds=17)
    async with session_scope() as s:
        repo = IngestTaskRepository(s)
        for name, created in (("expired", cutoff - timedelta(microseconds=1)), ("boundary", cutoff)):
            task = await repo.create(task_id=name, filename="a.md", size_bytes=1)
            assert await repo.mark_running(name)
            task.created_at = created

    with patch("backend.repositories.ingest.utcnow", return_value=now):
        async with session_scope() as s:
            repo = IngestTaskRepository(s)
            assert not await repo.mark_done("expired", chunk_count=7)
            assert await repo.mark_done("boundary", chunk_count=3)
        async with session_scope() as s:
            expired = await IngestTaskRepository(s).get("expired")
            assert (expired.status, expired.finished_at, expired.chunk_count) == ("running", None, None)
        assert await sweep_stale() == 1


@pytest.mark.asyncio
async def test_sweep_stale_fails_old_pending_and_running(db):
    """进程重启后遗留的 pending / running 超过阈值即标 error。"""
    async with session_scope() as s:
        repo = IngestTaskRepository(s)
        await repo.create(filename="p.md", size_bytes=1, task_id="old-pending")
        await repo.create(filename="r.md", size_bytes=1, task_id="old-running")
        await repo.mark_running("old-running")
    await _age("old-pending", 2)
    await _age("old-running", 2)

    assert await sweep_stale() == 2

    async with session_scope() as s:
        for tid in ("old-pending", "old-running"):
            task = await IngestTaskRepository(s).get(tid)
            assert task.status == "error"
            assert task.error == STALE_ERROR


@pytest.mark.asyncio
async def test_sweep_stale_spares_fresh_tasks(db):
    """多副本安全的关键：未超时的任务（可能在别的副本队列里）不能被清。"""
    async with session_scope() as s:
        await IngestTaskRepository(s).create(filename="f.md", size_bytes=1, task_id="fresh")

    assert await sweep_stale() == 0

    async with session_scope() as s:
        assert (await IngestTaskRepository(s).get("fresh")).status == "pending"


@pytest.mark.asyncio
async def test_swept_task_is_skipped_and_temp_file_removed(db, tmp_path):
    """被清扫的任务轮到 worker 时 CAS 失败：不执行、不改状态、但要清临时文件。

    此前抢占失败直接 return，临时文件留在磁盘上。
    """
    temp = tmp_path / "upload.md"
    temp.write_text("x", encoding="utf-8")
    async with session_scope() as s:
        await IngestTaskRepository(s).create(filename="s.md", size_bytes=1, task_id="swept")
    await _age("swept", 2)
    await sweep_stale()

    with patch("backend.services.ingest_service._ingest", new_callable=AsyncMock) as ingest:
        await _run_task("swept", str(temp), "s.md", "uploaded")

    ingest.assert_not_called()
    assert not temp.exists()
    async with session_scope() as s:
        assert (await IngestTaskRepository(s).get("swept")).status == "error"


# ---------------------------------------------------------------------------
# list_by_status：旧的在前
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_list_by_status_oldest_first(db):
    """list_by_status('pending') 按 created_at 升序返回。"""
    for i in range(4):
        async with session_scope() as s:
            await IngestTaskRepository(s).create(
                filename=f"f{i}.md", size_bytes=10, task_id=f"order-{i}"
            )

    async with session_scope() as s:
        tasks = await IngestTaskRepository(s).list_by_status("pending", limit=10)

    ids = [t.id for t in tasks]
    assert ids == sorted(ids, key=lambda x: x)  # 按插入顺序（uuid 不排序，但 created_at 升序）
    assert len(tasks) == 4


# ---------------------------------------------------------------------------
# _update_progress：Redis 不可用时静默通过
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_update_progress_redis_unavailable():
    """Redis 不可用时 _update_progress 不抛异常。"""
    with patch(
        "backend.services.ingest_service.redis_client.hset_mapping",
        new_callable=AsyncMock,
        return_value=False,  # 返回 False 表示不可用
    ):
        # 不应抛出
        await _update_progress("task-x", stage="embedding", progress=50.0)


# ---------------------------------------------------------------------------
# Worker：用真实事务模拟发布提交，独立控制适配器回执
# ---------------------------------------------------------------------------

@pytest_asyncio.fixture
async def upload(db, tmp_path):
    path = tmp_path / "upload.md"
    path.write_bytes(b"x")
    async with session_scope() as s:
        await IngestTaskRepository(s).create(
            filename="a.md", size_bytes=1, task_id="task"
        )
    return path


@pytest.fixture
def worker_stream():
    progress = []

    async def record(key, mapping, *, ttl):
        progress.append(mapping)
        return True

    with (
        patch.object(ingest_service, "get_ingestion_async", return_value=object()),
        patch.object(ingest_service, "StreamingIngestionAdapter", autospec=True) as adapter,
        patch.object(ingest_service.redis_client, "hset_mapping", record),
    ):
        yield adapter.return_value.ingest_file_stream, progress


@pytest.mark.asyncio
async def test_worker_forwards_target_and_only_publisher_marks_done(upload, worker_stream):
    stream, progress = worker_stream

    async def publish(file_path, filename, category, *, task_id, document_id, expected_version):
        yield {"type": "chunking_done", "data": {"chunk_count": 5}}
        async with session_scope() as s:
            await IngestTaskRepository(s).mark_done(task_id, chunk_count=5)
        yield {"type": "storing_done", "data": {"chunk_count": 5}}
        yield {"type": "upload_complete", "data": {"success": True, "chunk_count": 5}}
        yield {"type": "error", "data": {"message": "late failure"}}

    stream.side_effect = publish
    with patch.object(IngestTaskRepository, "mark_done", autospec=True,
                      side_effect=IngestTaskRepository.mark_done) as done:
        await ingest_service.start()
        try:
            await enqueue("task", str(upload), "a.md", "notes",
                          document_id="doc", expected_version="v1")
            await asyncio.wait_for(ingest_service._get_queue().join(), timeout=5)
        finally:
            await ingest_service.stop()
    stream.assert_called_once_with(str(upload), "a.md", "notes", task_id="task",
                                   document_id="doc", expected_version="v1")
    done.assert_awaited_once()
    async with session_scope() as s:
        task = await IngestTaskRepository(s).get("task")
    assert (task.status, task.chunk_count, task.error) == ("done", 5, None)
    assert progress[-1]["stage"] == "done"
    assert not upload.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("last_event", ["storing_done", "upload_complete", "error"])
async def test_stream_without_committed_publication_fails(upload, worker_stream, last_event):
    stream, progress = worker_stream

    async def uncommitted():
        yield {"type": last_event, "data": {"chunk_count": 5, "message": "文档版本已变更，请刷新后重试"}}

    stream.return_value = uncommitted()
    await _run_task("task", str(upload), "a.md", "uploaded")
    async with session_scope() as s:
        task = await IngestTaskRepository(s).get("task")
    assert task.status == "error" and task.chunk_count is None
    if last_event == "error":
        assert task.error == "文档版本已变更，请刷新后重试"
    assert progress[-1]["stage"] == "error" and progress[-1]["message"] == task.error
    assert not any(p["stage"] == "done" for p in progress)
    stream.assert_called_once_with(str(upload), "a.md", "uploaded", task_id="task",
                                   document_id=None, expected_version=None)
    assert not upload.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [ValueError, RuntimeError])
async def test_internal_exception_is_not_exposed(upload, worker_stream, caplog, failure):
    stream, progress = worker_stream
    marker = "internal-only-diagnostic"
    stream.side_effect = failure(marker)
    await _run_task("task", str(upload), "a.md", "uploaded")

    async with session_scope() as s:
        task = await IngestTaskRepository(s).get("task")
    assert task.status == "error" and task.error and marker not in task.error
    assert progress[-1]["stage"] == "error" and progress[-1]["message"] == task.error
    assert marker not in caplog.text
    assert not upload.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("last_event", [None, "error", "upload_complete"])
async def test_commit_without_valid_receipt_is_not_reversed(upload, worker_stream, last_event):
    stream, progress = worker_stream

    async def lost_receipt():
        async with session_scope() as s:
            await IngestTaskRepository(s).mark_done("task", chunk_count=3)
        yield {"type": "storing_done", "data": {"chunk_count": 3}}
        if last_event:
            yield {"type": last_event, "data": {"success": False, "message": "late failure"}}

    stream.return_value = lost_receipt()
    await _run_task("task", str(upload), "a.md", "uploaded")
    async with session_scope() as s:
        task = await IngestTaskRepository(s).get("task")
    assert (task.status, task.chunk_count, task.error) == ("done", 3, None)
    assert not any(p["stage"] in ("done", "error") for p in progress)


@pytest.mark.asyncio
@pytest.mark.parametrize("late_event", ["upload_complete", "error"])
async def test_timeout_wins_over_late_event(upload, worker_stream, late_event):
    stream, progress = worker_stream

    async def expired():
        await _age("task", 2)
        await sweep_stale()
        yield {"type": late_event, "data": {"chunk_count": 7, "message": "late failure"}}

    stream.return_value = expired()
    await _run_task("task", str(upload), "a.md", "uploaded")
    async with session_scope() as s:
        task = await IngestTaskRepository(s).get("task")
    assert (task.status, task.chunk_count, task.error) == ("error", None, STALE_ERROR)
    assert progress[-1]["stage"] == "error" and progress[-1]["message"] == STALE_ERROR
    assert not any(p["stage"] == "done" for p in progress)
    assert not upload.exists()


# ---------------------------------------------------------------------------
# enqueue：不阻塞，立即返回
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_enqueue_nonblocking(tmp_path):
    """队列无上限，enqueue 立即返回。"""
    await ingest_service.stop()  # 重置为新队列
    paths = [tmp_path / "a.md", tmp_path / "b.md"]
    try:
        for path in paths:
            path.touch()
            await enqueue(path.stem, str(path), path.name)
        assert ingest_service._get_queue().qsize() == 2
    finally:
        await ingest_service.stop()
    assert not any(path.exists() for path in paths)


@pytest.mark.asyncio
async def test_stop_continues_after_one_cleanup_fails(tmp_path, caplog):
    locked, other = tmp_path / "locked.md", tmp_path / "other.md"
    remove = ingest_service.remove_temp_file

    def blocked(path):
        if path == str(locked):
            raise PermissionError("locked")
        remove(path)

    for path in (locked, other):
        path.touch()
        await enqueue(path.stem, str(path), path.name)
    queue = ingest_service._get_queue()
    try:
        with patch.object(ingest_service, "remove_temp_file", blocked):
            await ingest_service.stop()
        assert not other.exists() and "locked" in caplog.text
        await asyncio.wait_for(queue.join(), timeout=1)
    finally:
        await ingest_service.stop()


@pytest.mark.asyncio
async def test_stop_allows_inflight_sweep_to_finish(db):
    started = asyncio.Event()
    finished = asyncio.Event()

    async def sweep():
        started.set()
        await sweep_stale()
        finished.set()

    with patch.object(ingest_service, "sweep_stale", sweep):
        await ingest_service.start()
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
        finally:
            await asyncio.wait_for(ingest_service.stop(), timeout=5)
    assert finished.is_set()


@pytest.mark.asyncio
async def test_stop_cleans_running_and_queued_uploads(upload, worker_stream):
    stream, progress = worker_stream
    started = asyncio.Event()

    async def blocked():
        yield {"type": "chunking_done", "data": {"chunk_count": 1}}
        started.set()
        await asyncio.Event().wait()

    stream.return_value = blocked()
    waiting = upload.with_name("waiting.md")
    waiting.touch()
    async with session_scope() as s:
        await IngestTaskRepository(s).create(task_id="waiting", filename=waiting.name, size_bytes=0)
    await ingest_service.start()
    try:
        await enqueue("task", str(upload), "a.md")
        await enqueue("waiting", str(waiting), waiting.name)
        queue = ingest_service._get_queue()
        await asyncio.wait_for(started.wait(), timeout=5)
    finally:
        await ingest_service.stop()
    assert not upload.exists() and not waiting.exists()
    await asyncio.wait_for(queue.join(), timeout=1)
    assert not any(p["stage"] == "done" for p in progress)


@pytest.mark.asyncio
async def test_worker_survives_task_exception(tmp_path):
    """单个任务抛出意外异常，worker 不能退出，要继续处理下一个。"""
    await ingest_service.stop()
    seen = []

    async def fake_run(task_id, *args):
        seen.append(task_id)
        if task_id == "boom":
            raise RuntimeError("意外错误")

    with (
        patch.object(ingest_service, "_run_task", side_effect=fake_run),
        patch.object(ingest_service, "sweep_stale", new_callable=AsyncMock),
    ):
        await ingest_service.start()
        try:
            await enqueue("boom", str(tmp_path / "a.md"), "a.md")
            await enqueue("ok", str(tmp_path / "b.md"), "b.md")
            await asyncio.wait_for(ingest_service._get_queue().join(), timeout=2)
        finally:
            await ingest_service.stop()

    assert seen == ["boom", "ok"]
