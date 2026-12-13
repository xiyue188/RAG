"""Readiness uses only the isolated SQLite URL, never a local .env or service."""

import io
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy.engine import make_url

import config
from backend.db import session as db_session
from backend.services import ingest_service


@pytest.fixture
def migrations(monkeypatch, sqlite_url, redis_disabled, tmp_path):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-only")
    monkeypatch.setattr(config, "DATABASE_URL", sqlite_url)
    monkeypatch.setattr(db_session, "_engine", None)
    monkeypatch.setattr(db_session, "_sessionmaker", None)
    monkeypatch.chdir(tmp_path)
    cfg = Config()
    cfg.set_main_option("script_location", str(Path(__file__).resolve().parents[1] / "alembic"))
    return cfg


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
