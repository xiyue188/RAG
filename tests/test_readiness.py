"""Readiness uses only the isolated SQLite URL, never a local .env or service."""

import asyncio
import importlib.util
import io
import json
import sqlite3
import sys
from contextlib import closing
from datetime import timedelta
from pathlib import Path
from unittest.mock import AsyncMock, Mock, create_autospec

import httpx
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy.engine import make_url

import config
from backend.db import session as db_session
from backend.services import chat_service, identity, ingest_service

ORIGIN = "https://brain.test"
PASSWORD = "synthetic readiness password"


@pytest.fixture
def migrations(monkeypatch, sqlite_url, redis_disabled, tmp_path):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-only")
    monkeypatch.setattr(config, "DATABASE_URL", sqlite_url)
    monkeypatch.setattr(db_session, "_engine", None)
    monkeypatch.setattr(db_session, "_sessionmaker", None)
    monkeypatch.setattr(sys, "path", sys.path.copy())  # Alembic prepends the project root.
    monkeypatch.chdir(tmp_path)
    cfg = Config()
    cfg.set_main_option("script_location", str(Path(__file__).resolve().parents[1] / "alembic"))
    return cfg


@pytest.fixture
def migrated_app(migrations, monkeypatch):
    command.upgrade(migrations, "head")

    def build(origin=None):
        # Assemble the real entry point without replacing the shared backend.main module.
        shared = sys.modules.get("backend.main")
        previous_origin = config.AUTH_ORIGIN
        spec = importlib.util.find_spec("backend.main")
        module = importlib.util.module_from_spec(spec)
        with monkeypatch.context() as settings:
            settings.setattr(config, "AUTH_ORIGIN", origin)
            spec.loader.exec_module(module)
        assert sys.modules.get("backend.main") is shared
        assert config.AUTH_ORIGIN == previous_origin
        return module.app

    return build


def _browser(app, cookies=None):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=ORIGIN,
                             headers={"Origin": ORIGIN}, cookies=cookies)


async def _sign_in(client, username):
    account = await identity.create_user(username, PASSWORD)
    response = await client.post("/api/v1/auth/login", json={"username": username, "password": PASSWORD})
    assert response.status_code == 200
    assert response.json() == {"id": account.id, "username": username, "role": "user"}
    assert response.headers["access-control-allow-origin"] == ORIGIN
    assert response.headers["cache-control"] == "no-store"
    return account.id


def test_account_probe_failure_at_startup_stays_live_until_restart(migrated_app, monkeypatch, caplog):
    app = migrated_app()
    failure = AsyncMock(side_effect=RuntimeError("private probe details"))
    with monkeypatch.context() as fault:
        fault.setattr(identity, "has_accounts", failure)
        with TestClient(app) as client:
            assert client.get("/live").status_code == 200
            assert client.get("/health").status_code == 503
            assert client.get("/api/v1/documents").status_code == 503
            assert ingest_service._worker_task is ingest_service._sweeper_task is None
            failure.side_effect = None
            failure.return_value = False
            assert client.get("/health").status_code == 503
    assert "private probe details" not in caplog.text
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert ingest_service._worker_task is not None


def test_account_probe_failure_blocks_requests_until_good_probe(migrated_app, monkeypatch, caplog):
    with TestClient(migrated_app(), raise_server_exceptions=False) as client:
        assert client.get("/health").status_code == 200
        with monkeypatch.context() as fault:
            fault.setattr(identity, "has_accounts", AsyncMock(side_effect=RuntimeError("private probe details")))
            health = client.get("/health")
            assert health.status_code == 503
            assert health.json()["status"] == "not_ready"
            assert health.json()["components"]["database"] == "ok"
            assert "private probe details" not in health.text + caplog.text
        assert client.get("/live").status_code == 200
        assert client.get("/api/v1/config/thresholds").status_code == 503
        assert client.get("/health").status_code == 200
        assert client.get("/api/v1/config/thresholds").status_code == 200


@pytest.mark.asyncio
async def test_missing_origin_after_account_creation_never_starts_local_workers(migrated_app):
    app = migrated_app(ORIGIN)
    async with app.router.lifespan_context(app), _browser(app) as client:
        await _sign_in(client, "reader")
        cookies = client.cookies

    local_app = migrated_app()
    async with local_app.router.lifespan_context(local_app), _browser(local_app) as local:
        assert (await local.get("/live")).status_code == 200
        assert (await local.get("/health")).status_code == 503
        assert ingest_service._worker_task is ingest_service._sweeper_task is None
        for path in ("/api/v1/documents", "/api/v1/config/thresholds", "/api/v1/auth/me"):
            assert (await local.get(path)).status_code == 503

    restored = migrated_app(ORIGIN)
    async with restored.router.lifespan_context(restored), _browser(restored, cookies) as client:
        assert (await client.get("/health")).status_code == 200
        assert (await client.get("/api/v1/auth/me")).json()["username"] == "reader"
        assert (await client.get("/api/v1/documents")).status_code == 403


@pytest.mark.asyncio
async def test_global_404_preserves_conversation_error_without_echoing_id(migrated_app):
    local = migrated_app()
    async with local.router.lifespan_context(local), _browser(local) as client:
        unknown = await client.get("/api/v1/auth/me")
        assert unknown.status_code == 404
        assert unknown.json()["error"]["type"] == "NotFoundError"

    app = migrated_app(ORIGIN)
    async with app.router.lifespan_context(app), _browser(app) as client:
        await _sign_in(client, "reader")
        missing = await client.get("/api/v1/chat/history/unknown-id")
        assert missing.status_code == 404
        assert missing.json() == {"detail": "conversation_unavailable"}
        assert missing.headers["cache-control"] == "no-store"
        missing = await client.get('/api/v1/libraries/unknown-id/documents')
        assert missing.status_code == 404
        assert missing.json() == {'detail': 'resource_unavailable'}
        assert missing.headers['cache-control'] == 'no-store'


@pytest.mark.asyncio
async def test_grants_survive_real_lifespan_but_revocation_stops_old_chat(migrated_app, offline_chat, monkeypatch):
    from library_support import LIBS, create, grant
    app = migrated_app(ORIGIN)
    async with app.router.lifespan_context(app), _browser(app) as alice, _browser(app) as bob:
        await _sign_in(alice, 'alice')
        await _sign_in(bob, 'bob')
        kb = await create(alice)
        member = await grant(alice, kb, bob)
        payload = {'kb_id': kb, 'question': 'empty selection', 'document_ids': []}
        reply = await bob.post('/api/v1/chat/message', json=payload)
        assert reply.status_code == 200 and reply.json()['metadata']['source'] == 'general'
        offline_chat.assert_called_once_with()
        sid = reply.json()['session_id']
        cookies = alice.cookies, bob.cookies
    monkeypatch.setattr(chat_service, '_chat_service_instance', None)
    app = migrated_app(ORIGIN)
    async with app.router.lifespan_context(app), _browser(app, cookies[0]) as alice, _browser(app, cookies[1]) as bob:
        path = '/api/v1/chat/history/' + sid
        assert (await bob.get(path)).json()['history'][-1]['metadata']['trace_id'] == reply.json()['metadata']['trace_id']
        assert (await alice.get(path)).status_code == 404
        assert (await alice.delete(f'{LIBS}/{kb}/members/{member}')).status_code == 204
        assert (await bob.get(path)).status_code == 404
        assert (await bob.get(LIBS)).json() == {'libraries': []}


@pytest.mark.asyncio
@pytest.mark.parametrize('part', ['message', 'history', 'documents', 'libraries', 'answer_chunk', 'citations', 'done'])
async def test_actual_application_guards_outer_send(migrated_app, monkeypatch, part):
    from library_support import LIBS, create, document, grant
    from test_library_chat import CHAT

    class Model:
        def answer_with_citations_stream(self, question, results, context):
            yield '核对[doc_1]'

    class Snapshot:
        def retrieve_advanced(self, *args, **kwargs):
            return {'results': [{'id': version + '_chunk_0', 'document': '记录', 'relevance': 1.0,
                                 'metadata': {'file': '记录.pdf', 'version_id': version}}]}

    async def snapshot(original, *, versions, check):
        assert versions == {version: 1}
        return Snapshot()

    instance = chat_service.ChatService()
    instance.llm = Model()
    instance.retriever = object()
    monkeypatch.setattr(chat_service, '_chat_service_instance', instance)
    monkeypatch.setattr(chat_service, 'retrieval_snapshot', snapshot)
    app = migrated_app(ORIGIN)
    async with app.router.lifespan_context(app), _browser(app) as alice, _browser(app) as bob:
        await _sign_in(alice, 'alice')
        await _sign_in(bob, 'bob')
        kb = await create(alice)
        member = await grant(alice, kb, bob)
        _, version = await document(db_session, kb)
        payload = {'question': '核对', 'kb_id': kb}
        sid = (await bob.post(CHAT + 'message', json=payload)).json()['session_id']
        routes = {'history': CHAT + 'history/' + sid, 'libraries': LIBS, 'documents': f'{LIBS}/{kb}/documents'}
        deletion = f'{LIBS}/{kb}/members/{member}'
        attempts = []

        async def slow(scope, receive, send):
            async def blocked(message):
                body = message.get('body', b'')
                if body and (part in routes or part == 'message' or json.loads(body[6:])['type'] == part):
                    await asyncio.sleep(0)
                    attempts.append((await alice.delete(deletion)).status_code)
                await send(message)
            await app(scope, receive, blocked)

        async with _browser(slow, bob.cookies) as browser:
            if part in routes:
                result = await browser.get(routes[part])
            else:
                result = await browser.post(CHAT + ('message' if part == 'message' else 'stream'), json=payload)
        assert attempts == [409]
        assert result.status_code == 200
        assert (await alice.delete(deletion)).status_code == 204


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["expire", "logout"])
async def test_stale_login_cookie_is_rejected_after_restart(migrated_app, monkeypatch, action):
    now = identity.utcnow()
    monkeypatch.setattr(identity, "utcnow", lambda: now)
    app = migrated_app(ORIGIN)
    async with app.router.lifespan_context(app), _browser(app) as client:
        assert (await client.get("/api/v1/auth/me")).status_code == 401
        owner = await _sign_in(client, "reader")
        assert (await client.get("/api/v1/auth/me")).json()["id"] == owner
        old_cookie = httpx.Cookies(client.cookies)
        if action == "logout":
            assert (await client.post("/api/v1/auth/logout")).status_code == 204
            assert not client.cookies
        else:
            now += timedelta(minutes=30)

    app = migrated_app(ORIGIN)
    async with app.router.lifespan_context(app), _browser(app, old_cookie) as client:
        assert (await client.get("/health")).status_code == 200
        profile = await client.get("/api/v1/auth/me")
        assert "cookie" in profile.request.headers
        assert profile.status_code == 401
        for endpoint in ("message", "stream"):
            response = await client.post(f"/api/v1/chat/{endpoint}", json={})
            assert response.status_code == 401
            assert response.json() == {"detail": "authentication_required"}


@pytest.fixture
def offline_chat(monkeypatch):
    def answer(question, retrieval_results, *, conversation_context):
        assert not retrieval_results and not conversation_context
        yield {"mode": "without_context", "full_prompt": "internal model details"}
        yield "answer to "
        yield question

    client_type = chat_service.LLMClient
    attempts = Mock()

    def with_check(check):
        scoped = create_autospec(client_type, instance=True)

        def checked_answer(*args, **kwargs):
            check()
            attempts()
            yield from answer(*args, **kwargs)

        scoped.answer_smart_stream.side_effect = checked_answer
        return scoped

    model = create_autospec(client_type, instance=True)
    model.with_attempt_check.side_effect = with_check
    model.answer_smart_stream.side_effect = answer
    monkeypatch.setattr(chat_service, "LLMClient", lambda: model)
    monkeypatch.setattr(chat_service, "get_vectordb", lambda: pytest.fail("unexpected library access"))
    monkeypatch.setattr(chat_service, "_chat_service_instance", None)
    return attempts


@pytest.mark.asyncio
async def test_private_post_and_sse_survive_cold_restart_without_cross_account_reads(
    migrated_app, offline_chat, monkeypatch,
):
    start = Mock(wraps=ingest_service.start)
    monkeypatch.setattr(ingest_service, "start", start)
    app = migrated_app(ORIGIN)
    async with app.router.lifespan_context(app), _browser(app) as alice, _browser(app) as bob:
        assert (await alice.get("/health")).status_code == 200
        start.assert_called_once_with(account=True)
        tasks = ingest_service._worker_task, ingest_service._sweeper_task
        assert all(task is not None and not task.done() for task in tasks)
        actor = await _sign_in(alice, "alice")
        await _sign_in(bob, "bob")
        assert (await alice.get("/api/v1/chat/stream-get")).status_code == 405
        assert (await alice.get("/api/v1/chat/message")).status_code == 405
        assert (await alice.get("/api/v1/chat/stream")).status_code == 405

        reply = await alice.post("/api/v1/chat/message", json={"question": "alpha", "use_retrieval": False})
        assert reply.status_code == 200
        assert reply.json()["answer"] == "answer to alpha"
        alice_id = reply.json()["session_id"]
        alice_trace = reply.json()["metadata"]["trace_id"]
        stream = await bob.post("/api/v1/chat/stream", json={"question": "beta", "use_retrieval": False})
        assert stream.status_code == 200
        assert stream.headers["content-type"].startswith("text/event-stream")
        assert stream.headers["cache-control"] == reply.headers["cache-control"] == "no-store"
        assert "internal model details" not in stream.text + reply.text
        frames = [json.loads(line[6:]) for line in stream.iter_lines() if line.startswith("data: ")]
        assert frames[0]["type"] == "connected"
        assert [f["type"] for f in frames if f["type"] in ("done", "error")] == ["done"]
        assert "".join(f["data"]["content"] for f in frames if f["type"] == "answer_chunk") == "answer to beta"
        bob_id = frames[0]["data"]["session_id"]
        bob_trace = frames[-1]["data"]["trace_id"]
        assert frames[0]['data']['trace_id'] == bob_trace
        assert alice_id != bob_id and alice_trace != bob_trace
        from backend.repositories import RunRepository
        async with db_session.session_scope() as sql:
            repo = RunRepository(sql)
            other_run = await repo.create('outside chat', owner_id=actor)
            pending = await repo.create('unanswered', owner_id=actor, route='direct')
            await repo.add_step(pending.id, seq=1, node='direct_chat', owner_id=actor,
                                state_snapshot={'follow_up': False, 'library': False})
        pending_url = f'/api/v1/runs/{pending.trace_id}'
        assert (await alice.get(pending_url)).json()['status'] == 'running'
        assert (await bob.get(pending_url)).status_code == 404
        cookies = alice.cookies, bob.cookies

    assert all(task.done() for task in tasks)
    assert ingest_service._worker_task is ingest_service._sweeper_task is None
    assert db_session._engine is None
    start.reset_mock()
    monkeypatch.setattr(chat_service, "_chat_service_instance", None)
    app = migrated_app(ORIGIN)
    async with app.router.lifespan_context(app):
        start.assert_called_once_with(account=True)
        assert all(task is not None and not task.done() for task in (
            ingest_service._worker_task, ingest_service._sweeper_task,
        ))
        async with _browser(app, cookies[0]) as client:
            assert (await client.get(pending_url)).json() == {
                'trace_id': pending.trace_id, 'status': 'unknown', 'stage': 'restart', 'session_id': None,
            }
        async with db_session.session_scope() as sql:
            untouched = await RunRepository(sql).get_by_trace(other_run.trace_id, owner_id=actor)
            assert untouched.status == 'running'
        for jar, own, other, question, trace in (
            (cookies[0], alice_id, bob_id, "alpha", alice_trace),
            (cookies[1], bob_id, alice_id, "beta", bob_trace),
        ):
            async with _browser(app, jar) as client:
                response = await client.get(f"/api/v1/chat/history/{own}")
                assert response.status_code == 200
                history = response.json()["history"]
                assert [m["content"] for m in history] == [question, "answer to " + question]
                assert history[-1]["metadata"]["trace_id"] == trace
                denied = await client.get(f"/api/v1/chat/history/{other}")
                assert denied.status_code == 404
                assert denied.json() == {"detail": "conversation_unavailable"}
                receipt = await client.get(f'/api/v1/runs/{trace}')
                assert receipt.json() == {'trace_id': trace, 'session_id': own, 'status': 'ok', 'stage': 'complete'}
                assert (await client.delete(f'/api/v1/chat/session/{own}')).status_code == 200
                assert (await client.get(f'/api/v1/runs/{trace}')).status_code == 404


@pytest.mark.asyncio
async def test_import_is_safe_but_startup_still_validates_credentials(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    stdout, stderr = io.StringIO(), io.StringIO()
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(sys, "stderr", stderr)

    from backend.main import app

    assert sys.stdout is stdout and sys.stderr is stderr
    with pytest.raises(SystemExit):
        async with app.router.lifespan_context(app):
            pytest.fail("missing credentials must still prevent startup")


@pytest.mark.asyncio
async def test_create_all_is_connected_but_not_migrated(db):
    assert await db.healthcheck() is True
    assert await db.readiness() is False


def test_without_lifespan_only_liveness_succeeds(migrations, monkeypatch):
    from starlette.datastructures import State
    from backend.main import app

    monkeypatch.setattr(app, "state", State())
    client = TestClient(app, raise_server_exceptions=False)
    assert client.get("/live").status_code == 200
    assert client.get("/health").status_code == 503
    assert client.get("/").status_code == 503


def test_live_bypasses_dependencies_and_rate_limit(migrations, monkeypatch, redis_disabled):
    from backend.main import app

    with TestClient(app) as client:
        engine = Mock(wraps=db_session.get_engine)
        redis = Mock(return_value=None)
        monkeypatch.setattr(db_session, "get_engine", engine)
        monkeypatch.setattr(redis_disabled, "get_client", redis)
        live = client.get("/live")
        assert live.status_code == 200
        assert "X-RateLimit-Limit" not in live.headers
        engine.assert_not_called()
        redis.assert_not_called()


def test_head_without_library_uniqueness_cannot_start_workers(migrations):
    from backend.main import app

    command.upgrade(migrations, "head")
    with closing(sqlite3.connect(make_url(config.DATABASE_URL).database)) as conn:
        conn.executescript("DROP TABLE documents; CREATE TABLE documents "
                           "(id TEXT PRIMARY KEY, kb_id TEXT NOT NULL, filename TEXT NOT NULL)")
    with TestClient(app) as client:
        assert ingest_service._worker_task is ingest_service._sweeper_task is None
        assert client.get("/health").status_code == 503


def test_unready_blocks_everything_except_probes_before_routing(migrations):
    from backend.main import app

    with TestClient(app) as client:
        for path in ("/", "/docs", "/openapi.json", "/health/", "/live/extra"):
            assert client.get(path).status_code == 503
        assert client.post("/api/v1/chat/message", json={}).status_code == 503


@pytest.mark.parametrize("state", ["empty", "old", "unreachable"])
def test_unready_startup_stays_live_without_workers(migrations, state, monkeypatch, tmp_path):
    from backend.main import app

    if state == "old":
        command.upgrade(migrations, "head-1")
    elif state == "unreachable":
        url = f"sqlite+aiosqlite:///{(tmp_path / 'missing' / 'db').as_posix()}"
        monkeypatch.setattr(config, "DATABASE_URL", url)

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 503
        assert health.json()["status"] != "healthy"
        assert health.json()["components"] == {"database": "unavailable", "redis": "degraded"}
        assert ingest_service._worker_task is ingest_service._sweeper_task is None
        assert client.get("/live").status_code == 200
    assert db_session._engine is None


def test_upgrade_requires_restart_then_workers_run_and_close(migrations):
    from backend.main import app

    with TestClient(app) as client:
        with closing(sqlite3.connect(make_url(config.DATABASE_URL).database)) as conn:
            assert not conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        command.upgrade(migrations, "head")
        assert client.get("/health").status_code == 503  # no worker in this lifespan
        assert client.get("/api/v1/config/thresholds").status_code == 503

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "healthy"
        assert health.json()["components"] == {"database": "ok", "redis": "degraded"}
        tasks = ingest_service._worker_task, ingest_service._sweeper_task
        assert all(task and not task.done() for task in tasks)
    assert all(task.done() for task in tasks)
    assert ingest_service._worker_task is ingest_service._sweeper_task is None
    assert db_session._engine is None


def test_business_requests_never_reflect_schema(migrations, monkeypatch):
    from backend.main import app

    command.upgrade(migrations, "head")
    probe = AsyncMock(wraps=db_session.readiness)
    monkeypatch.setattr(db_session, "readiness", probe)
    with TestClient(app) as client:
        for _ in range(3):
            assert client.get("/api/v1/config/thresholds").status_code == 200
        assert probe.await_count == 1  # startup only
        assert client.get("/health").status_code == 200
        assert probe.await_count == 2


def test_repaired_schema_stays_blocked_until_next_good_probe(migrations):
    from backend.main import app

    command.upgrade(migrations, "head")
    with TestClient(app) as client, closing(sqlite3.connect(make_url(config.DATABASE_URL).database)) as conn:
        conn.execute("DROP INDEX ix_runs_trace_id")
        assert client.get("/health").status_code == 503
        conn.execute("CREATE UNIQUE INDEX ix_runs_trace_id ON runs(trace_id)")
        assert client.get("/live").status_code == 200
        assert client.get("/api/v1/config/thresholds").status_code == 503
        assert client.get("/health").status_code == 200
        assert client.get("/api/v1/config/thresholds").status_code == 200


@pytest.mark.parametrize("damage", [
    "UPDATE alembic_version SET version_num='unknown'",
    "INSERT INTO alembic_version VALUES ('extra')",
    "DROP TABLE eval_results",
    "DROP TABLE IF EXISTS login_sessions",
    "ALTER TABLE users RENAME TO old_users; CREATE TABLE users AS SELECT * FROM old_users",
    "ALTER TABLE ingest_tasks RENAME TO old_tasks; CREATE TABLE ingest_tasks AS SELECT * FROM old_tasks",
    "ALTER TABLE ingest_tasks DROP COLUMN source_sha256",
    "ALTER TABLE runs DROP COLUMN total_ms",
    "DROP INDEX ix_runs_trace_id",
    "DROP INDEX uq_document_active_version",
    "DROP INDEX uq_document_active_version; CREATE INDEX uq_document_active_version "
    "ON document_versions(document_id) WHERE active = 1",
    "DROP INDEX uq_document_active_version; CREATE UNIQUE INDEX uq_document_active_version "
    "ON document_versions(id) WHERE active = 1",
    "DROP INDEX uq_document_active_version; CREATE UNIQUE INDEX uq_document_active_version "
    "ON document_versions(document_id) WHERE active = 0",
])
def test_health_rechecks_migration_and_schema_after_startup(migrations, damage):
    from backend.main import app

    command.upgrade(migrations, "head")
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/").status_code == 200
        with closing(sqlite3.connect(make_url(config.DATABASE_URL).database)) as conn:
            conn.executescript(damage)
        assert client.get("/health").status_code == 503
        assert client.get("/").status_code == 503
        assert client.get("/live").status_code == 200
