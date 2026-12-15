"""Bounded, owner-scoped session discovery without replay side effects."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI, HTTPException
from sqlalchemy import event, select

from backend.api import routes
from backend.api import access
from backend.db.models import Message, Run, Session, User, utcnow
from backend.services import libraries
from backend.services.session_listing import list_sessions

pytestmark = pytest.mark.asyncio

ALICE = "00000000-0000-0000-0000-000000000001"
BOB = "00000000-0000-0000-0000-000000000002"


async def _add_user(db, user_id):
    async with db.session_scope() as sql:
        sql.add(User(id=user_id, username=user_id[-6:], password_hash="unused"))


async def _add_session(db, session_id, owner_id, *, created_at, meta=None, question=None):
    async with db.session_scope() as sql:
        sql.add(Session(id=session_id, owner_id=owner_id, created_at=created_at,
                        last_active_at=created_at, meta=meta or {}))
        if question is not None:
            sql.add(Message(session_id=session_id, role="user", content=question,
                            created_at=created_at))


async def test_listing_is_owner_scoped_bounded_and_returns_a_stable_cursor(db):
    await _add_user(db, ALICE)
    await _add_user(db, BOB)
    now = utcnow()
    await _add_session(db, "alice-new", ALICE, created_at=now, question="最近的问题")
    await _add_session(db, "alice-old", ALICE, created_at=now - timedelta(minutes=1),
                       meta={"title": "手工标题"}, question="不会显示为标题")
    await _add_session(db, "bob-private", BOB, created_at=now + timedelta(minutes=1),
                       question="别人的问题")

    first = await list_sessions(ALICE, limit=1)
    assert [item["session_id"] for item in first["sessions"]] == ["alice-new"]
    assert first["sessions"][0]["title"] == "最近的问题"
    assert first["sessions"][0]["message_count"] == 1
    assert first["sessions"][0]["created_at"] == now.isoformat()
    assert first["sessions"][0]["updated_at"] == now.isoformat()
    assert first["sessions"][0]["has_replay"] is False
    assert first["next_cursor"]

    second = await list_sessions(ALICE, limit=999, cursor=first["next_cursor"])
    assert [item["session_id"] for item in second["sessions"]] == ["alice-old"]
    assert second["sessions"][0]["title"] == "手工标题"
    assert second["next_cursor"] is None


async def test_library_session_is_listed_only_when_original_grant_and_versions_still_match(db, monkeypatch):
    await _add_user(db, ALICE)
    now = utcnow()
    scope = {
        "kb_id": "00000000-0000-0000-0000-000000000010",
        "member_id": "00000000-0000-0000-0000-000000000011",
        "all_documents": False,
        "versions": {"00000000-0000-0000-0000-000000000012": "00000000-0000-0000-0000-000000000013"},
    }
    await _add_session(db, "library-ok", ALICE, created_at=now,
                       meta={"library_scope": scope}, question="库内问题")
    await _add_session(db, "private-ok", ALICE, created_at=now - timedelta(seconds=1),
                       question="私人问题")
    calls = []

    async def restore(sql, owner_id, saved):
        calls.append((owner_id, saved))
        if saved["member_id"] != scope["member_id"]:
            raise RuntimeError("wrong member generation")
        return SimpleNamespace(snapshot=lambda: saved, member_id=scope["member_id"])

    monkeypatch.setattr("backend.services.session_listing.libraries.restore_scope", restore)
    registered_scopes = []
    result = await list_sessions(
        ALICE, limit=20,
        on_scope=lambda session_id, restored: registered_scopes.append(
            (session_id, restored.member_id)
        ),
    )

    assert [item["session_id"] for item in result["sessions"]] == ["library-ok", "private-ok"]
    assert calls == [(ALICE, scope)]
    assert registered_scopes == [("library-ok", scope["member_id"])]

    async with db.session_scope() as sql:
        await sql.delete(await sql.get(Session, "library-ok"))
    assert [item["session_id"] for item in (await list_sessions(ALICE))["sessions"]] == ["private-ok"]


@pytest_asyncio.fixture
async def listing_client(monkeypatch):
    app = FastAPI()
    app.include_router(routes.router, prefix="/api/v1")

    async def listing_request(scope, receive, send):
        request = httpx.Request("GET", "http://test")
        request.state = SimpleNamespace(principal=SimpleNamespace(id=ALICE))

    monkeypatch.setattr(routes, "list_sessions", lambda **kwargs: {"sessions": [], "next_cursor": None})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        yield client


async def test_route_exposes_bounded_session_list_contract(listing_client, monkeypatch):
    seen = {}

    async def fake_list_sessions(owner_id, *, limit, cursor, on_scope):
        seen.update(owner_id=owner_id, limit=limit, cursor=cursor)
        assert callable(on_scope)
        return {"sessions": [{"session_id": "s1"}], "next_cursor": "next",
                "_delivery_grants": ["member-1"]}

    monkeypatch.setattr(routes, "list_sessions", fake_list_sessions)
    # The route is exercised directly because the shared identity middleware
    # intentionally remains outside this subtask's whitelist change.
    request = SimpleNamespace(state=SimpleNamespace(
        principal=SimpleNamespace(id=ALICE), login_token=None, deliveries=set()
    ))
    response = await routes.list_chat_sessions(request, limit=999, cursor="opaque")

    assert response == {"sessions": [{"session_id": "s1"}], "next_cursor": "next"}
    assert seen == {"owner_id": ALICE, "limit": 999, "cursor": "opaque"}
    delivery = request.state.delivery
    assert delivery.chats == {"s1"}
    assert delivery.grants == frozenset({"member-1"})
    assert delivery.sending is True
    with pytest.raises(libraries.Conflict):
        access.interrupt_member(request, "member-1")


async def test_route_refuses_to_return_session_while_clear_is_in_progress(monkeypatch):
    async def listed(owner_id, **kwargs):
        return {"sessions": [{"session_id": "s1", "title": "private question"}],
                "next_cursor": None, "_delivery_grants": []}

    monkeypatch.setattr(routes, "list_sessions", listed)
    pending_clear = access._Delivery(ALICE, "s1", None)
    pending_clear.clearing = True
    request = SimpleNamespace(state=SimpleNamespace(
        principal=SimpleNamespace(id=ALICE), login_token=None,
        deliveries={pending_clear},
    ))

    with pytest.raises(HTTPException) as raised:
        await routes.list_chat_sessions(request)

    assert getattr(raised.value, "status_code", None) == 409


@pytest.mark.parametrize(
    ("operation", "expected_status"),
    [("clear", 409), ("logout", 401), ("remove_member", 409)],
)
async def test_listing_is_registered_before_interruption_can_commit(monkeypatch, operation, expected_status):
    request = SimpleNamespace(state=SimpleNamespace(
        principal=SimpleNamespace(id=ALICE), login_token="login-token", deliveries=set()
    ))

    async def listed(owner_id, **kwargs):
        result = {"sessions": [{"session_id": "s1", "title": "stale private title"}],
                  "next_cursor": None, "_delivery_grants": ["member-1"]}
        if operation == "clear":
            clearing = access._Delivery(ALICE, "s1", "login-token")
            clearing.clearing = True
            request.state.deliveries.add(clearing)
            clearing.clearing = False
            for delivery in request.state.deliveries:
                if delivery.owner == ALICE and delivery.covers_chat("s1"):
                    delivery.cleared = True
        elif operation == "logout":
            for delivery in request.state.deliveries:
                if delivery.token == "login-token":
                    delivery.revoked = True
        else:
            kwargs["on_scope"]("s1", SimpleNamespace(member_id="member-1"))
            access.interrupt_member(request, "member-1")
        return result

    monkeypatch.setattr(routes, "list_sessions", listed)

    with pytest.raises(HTTPException) as raised:
        await routes.list_chat_sessions(request)

    assert raised.value.status_code == expected_status
    assert "stale private title" not in str(raised.value.detail)


async def test_listing_rechecks_original_versions_before_returning_stale_titles(db, monkeypatch):
    await _add_user(db, ALICE)
    retired = False

    class Scope:
        member_id = None

        async def recheck(self, sql, owner_id):
            assert owner_id == ALICE
            if retired:
                raise libraries.Unavailable

    request = SimpleNamespace(state=SimpleNamespace(
        principal=SimpleNamespace(id=ALICE), login_token="login-token", deliveries=set()
    ))

    async def listed(owner_id, **kwargs):
        nonlocal retired
        result = {"sessions": [{"session_id": "s1", "title": "retired-version title"}],
                  "next_cursor": None, "_delivery_grants": [],
                  "_delivery_scopes": {"s1": Scope()}}
        retired = True
        return result

    monkeypatch.setattr(routes, "list_sessions", listed)
    response = await routes.list_chat_sessions(request)

    assert response["sessions"] == []
    assert "retired-version title" not in str(response)


async def test_sqlite_session_cursor_preserves_microseconds_and_tie_breaks_by_id(db):
    await _add_user(db, ALICE)
    same_time = datetime(2026, 12, 15, 10, 20, 30, 123456,
                         tzinfo=timezone(timedelta(hours=8)))
    await _add_session(db, "a", ALICE, created_at=same_time)
    await _add_session(db, "b", ALICE, created_at=same_time)
    await _add_session(db, "c", ALICE, created_at=same_time - timedelta(microseconds=1))

    pages = []
    cursor = None
    for _ in range(3):
        page = await list_sessions(ALICE, limit=1, cursor=cursor)
        pages.extend(page["sessions"])
        cursor = page["next_cursor"]

    assert [item["session_id"] for item in pages] == ["b", "a", "c"]
    assert pages[0]["updated_at"] == "2026-12-15T02:20:30.123456+00:00"
    assert pages[2]["updated_at"] == "2026-12-15T02:20:30.123455+00:00"


async def test_listing_uses_sql_summaries_without_loading_answer_message_objects(db):
    await _add_user(db, ALICE)
    now = utcnow()
    await _add_session(db, "summary", ALICE, created_at=now, question="\u53ef\u89c1\u6807\u9898")
    async with db.session_scope() as sql:
        run = Run(session_id="summary", owner_id=ALICE, query="summary question", status="ok")
        sql.add(run)
        await sql.flush()
        sql.add(Message(session_id="summary", role="assistant", content="secret answer " * 5000,
                        run_id=run.id, created_at=now + timedelta(seconds=1)))

    loaded_messages = []
    listing_sql = []

    def on_load(message, _context):
        loaded_messages.append(message.id)

    def before_execute(_conn, _cursor, statement, _parameters, _context, _many):
        if "from sessions" in statement.lower():
            listing_sql.append(statement.lower())

    event.listen(Message, "load", on_load)
    event.listen(db.get_engine().sync_engine, "before_cursor_execute", before_execute)
    try:
        result = await list_sessions(ALICE)
    finally:
        event.remove(Message, "load", on_load)
        event.remove(db.get_engine().sync_engine, "before_cursor_execute", before_execute)

    assert result["sessions"][0]["title"] == "\u53ef\u89c1\u6807\u9898"
    assert result["sessions"][0]["message_count"] == 2
    assert result["sessions"][0]["has_replay"] is True
    assert loaded_messages == []
    assert listing_sql and "substr(" in listing_sql[0]
    assert "messages.content," not in listing_sql[0]
