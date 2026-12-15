"""Authorized, bounded discovery of a user's persisted chat sessions."""

from __future__ import annotations

import base64
import json
from datetime import datetime
from typing import Any, Callable

from sqlalchemy import desc, func, or_, select

from backend.db.models import Message, Session
from backend.db.session import session_scope
from backend.services import libraries


MAX_LIMIT = 50
DEFAULT_LIMIT = 20
_TITLE_LIMIT = 120


class InvalidCursor(ValueError):
    """The cursor is not a valid session-list position."""


def _encode_cursor(updated_at: datetime, session_id: str) -> str:
    payload = json.dumps(
        {"updated_at": updated_at.isoformat(), "session_id": session_id},
        separators=(",", ":"),
    ).encode("utf-8")
    return base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")


def _decode_cursor(value: str | None) -> tuple[datetime, str] | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value or len(value) > 512:
        raise InvalidCursor("invalid session cursor")
    try:
        padded = value + "=" * (-len(value) % 4)
        raw = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")))
        updated_at = datetime.fromisoformat(raw["updated_at"])
        session_id = raw["session_id"]
    except (KeyError, TypeError, ValueError, json.JSONDecodeError, UnicodeError) as exc:
        raise InvalidCursor("invalid session cursor") from exc
    if updated_at.tzinfo is None or not isinstance(session_id, str) or not session_id:
        raise InvalidCursor("invalid session cursor")
    return updated_at, session_id


def _bounded_limit(limit: int) -> int:
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be between 1 and 50")
    return min(limit, MAX_LIMIT)


def _title(meta: Any, question: str | None) -> str | None:
    candidate = meta.get("title") if isinstance(meta, dict) else None
    if not isinstance(candidate, str) or not candidate.strip():
        candidate = question
    if not isinstance(candidate, str) or not candidate.strip():
        return None
    return candidate.strip()[:_TITLE_LIMIT]


async def list_sessions(
    owner_id: str,
    *,
    limit: int = DEFAULT_LIMIT,
    cursor: str | None = None,
    on_scope: Callable[[str, libraries.LibraryScope], None] | None = None,
) -> dict[str, Any]:
    """Return only sessions whose current owner and library scope are valid.

    The cursor is only a stable ordering position. Ownership, membership and
    version authorization are always read from the current database state.
    """
    page_size = _bounded_limit(limit)
    position = _decode_cursor(cursor)

    async with session_scope() as sql:
        message_count = (
            select(func.count(Message.id))
            .where(Message.session_id == Session.id)
            .correlate(Session)
            .scalar_subquery()
        )
        first_question = (
            select(func.substr(func.trim(Message.content), 1, _TITLE_LIMIT))
            .where(Message.session_id == Session.id, Message.role == "user")
            .order_by(Message.created_at, Message.id)
            .limit(1)
            .correlate(Session)
            .scalar_subquery()
        )
        has_replay = (
            select(Message.id)
            .where(
                Message.session_id == Session.id,
                Message.role == "assistant",
                Message.run_id.is_not(None),
            )
            .correlate(Session)
            .exists()
        )
        query = (
            select(
                Session,
                message_count.label("message_count"),
                first_question.label("first_question"),
                has_replay.label("has_replay"),
            )
            .where(Session.owner_id == owner_id)
            .order_by(desc(Session.last_active_at), desc(Session.id))
        )
        if position is not None:
            updated_at, session_id = position
            query = query.where(
                or_(
                    Session.last_active_at < updated_at,
                    (Session.last_active_at == updated_at) & (Session.id < session_id),
                )
            )
        rows = (await sql.execute(query.limit(page_size + 1))).all()
        page = rows[:page_size]
        has_more = len(rows) > page_size

        visible = []
        delivery_grants = set()
        delivery_scopes = {}
        for session, message_count, first_question, replay_available in page:
            saved_scope = session.meta.get("library_scope") if isinstance(session.meta, dict) else None
            if saved_scope is not None:
                try:
                    scope = await libraries.restore_scope(sql, owner_id, saved_scope)
                except libraries.Unavailable:
                    continue
                delivery_scopes[session.id] = scope
                if on_scope is not None:
                    on_scope(session.id, scope)
                if scope.member_id:
                    delivery_grants.add(scope.member_id)

            visible.append(
                {
                    "session_id": session.id,
                    "title": _title(session.meta, first_question),
                    "created_at": session.created_at.isoformat(),
                    "updated_at": session.last_active_at.isoformat(),
                    "message_count": int(message_count),
                    "has_replay": bool(replay_available),
                }
            )

        next_cursor = None
        if has_more and page:
            last_session = page[-1][0]
            next_cursor = _encode_cursor(last_session.last_active_at, last_session.id)
        return {
            "sessions": visible,
            "next_cursor": next_cursor,
            "_delivery_grants": sorted(delivery_grants),
            "_delivery_scopes": delivery_scopes,
        }
