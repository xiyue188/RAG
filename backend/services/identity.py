'''Local accounts and revocable login sessions, independent of the HTTP API.'''
from __future__ import annotations

import asyncio
import hashlib
import re
import secrets
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import timedelta
from urllib.parse import urlsplit

from sqlalchemy import delete, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from backend.db import session as db
from backend.db.models import LoginSession, Run, Session, User, utcnow

_IDLE = timedelta(minutes=30)
_LIFETIME = timedelta(hours=8)
_USERNAME = re.compile(r'[a-zA-Z0-9._-]{3,64}')
_TOKEN = re.compile(r'[a-zA-Z0-9_-]{43}')
_SCRYPT_V1 = re.compile(r'scrypt\$v1\$([0-9a-f]{32})\$([0-9a-f]{64})')
# A cancelled await cannot stop a running scrypt. Bound the workers themselves.
_HASH_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix='identity-scrypt')


@dataclass(frozen=True, slots=True)
class Principal:
    id: str
    username: str
    role: str


def _credentials(username: str, password: str) -> tuple[str, bytes] | None:
    if not isinstance(username, str) or not isinstance(password, str):
        return None
    name = username.strip()
    # Validate before lower() so non-ASCII characters cannot alias an ASCII name.
    if not _USERNAME.fullmatch(name) or not 15 <= len(password) <= 128:
        return None
    try:
        return name.lower(), password.encode('utf-8')
    except UnicodeEncodeError:
        return None


def _scrypt_v1(password: bytes, salt: bytes) -> bytes:
    return hashlib.scrypt(password, salt=salt, n=2**15, r=8, p=3,
                          maxmem=64 * 1024**2, dklen=32)


async def _derive(password: bytes, salt: bytes) -> bytes:
    return await asyncio.get_running_loop().run_in_executor(_HASH_POOL, _scrypt_v1, password, salt)


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode('ascii')).hexdigest()


def browser_origin(origin: str, *, allow_local_http: bool = False) -> str:
    """Accept an exact, trusted browser origin from configuration, never a request header."""
    if not origin or any(c.isspace() or c == '\\' for c in origin):
        raise ValueError('Missing or invalid browser origin')
    target = urlsplit(origin)
    secure = target.scheme == "https"
    local = target.hostname in {"127.0.0.1", "localhost", "::1"}
    if (not target.hostname or target.username is not None or "*" in origin
            or origin != f"{target.scheme}://{target.netloc}" or target.port == 0
            or not (secure or (target.scheme == "http" and local and allow_local_http))):
        raise ValueError("Expected one HTTPS origin or explicit loopback development origin")
    return origin


async def has_accounts() -> bool:
    async with db.session_scope() as session:
        return await session.scalar(select(User.id).limit(1)) is not None


async def owns_chat(user_id: str, session_id: str) -> bool:
    if not user_id or not session_id or len(user_id) > 64 or len(session_id) > 64:
        return False
    async with db.session_scope() as session:
        owned = select(Session.id).where(Session.owner_id == user_id, Session.id == session_id)
        return await session.scalar(owned) is not None


async def create_user(username: str, password: str) -> Principal:
    credentials = _credentials(username, password)
    if credentials is None:
        raise ValueError('Invalid username or password')
    name, secret = credentials
    salt = secrets.token_bytes(16)
    digest = await _derive(secret, salt)
    encoded = f'scrypt$v1${salt.hex()}${digest.hex()}'

    async with db.session_scope() as session:
        # Target only the username constraint. Other storage failures must propagate.
        insert = sqlite_insert if session.get_bind().dialect.name == 'sqlite' else pg_insert
        stmt = (insert(User).values(username=name, password_hash=encoded, role='user')
                .on_conflict_do_nothing(index_elements=[User.username])
                .returning(User.id, User.username, User.role))
        row = (await session.execute(stmt)).one_or_none()
        if row is None:
            raise ValueError('Username already exists')
    return Principal(*row)


async def login(username: str, password: str) -> tuple[Principal, str] | None:
    credentials = _credentials(username, password)
    if credentials is None:
        return None
    name, secret = credentials
    async with db.session_scope() as session:
        snapshot = (await session.execute(
            select(User.id, User.password_hash).where(User.username == name, User.active.is_(True))
        )).one_or_none()

    # Unknown and disabled accounts also pay the derivation cost, outside the transaction.
    match = _SCRYPT_V1.fullmatch(snapshot.password_hash) if snapshot else None
    salt = bytes.fromhex(match[1]) if match else bytes(16)
    expected = bytes.fromhex(match[2]) if match else bytes(32)
    actual = await _derive(secret, salt)
    if not secrets.compare_digest(actual, expected) or match is None:
        return None

    async with db.session_scope() as session:
        # Serialize issuance with disable_user. SQLite already uses BEGIN IMMEDIATE.
        user = await session.get(User, snapshot.id, with_for_update=True)
        if (user is None or not user.active or user.username != name
                or user.password_hash != snapshot.password_hash):
            return None
        now = utcnow()
        token = secrets.token_urlsafe(32)
        session.add(LoginSession(token_hash=_token_hash(token), user_id=user.id,
                                 created_at=now, last_seen_at=now, expires_at=now + _LIFETIME))
        principal = Principal(user.id, user.username, user.role)
    return principal, token


async def locked_user(session, token: str | None, *, touch: bool = False) -> Principal | None:
    """Lock user, then login until the caller's transaction ends. Never open a second connection."""
    if not token or not _TOKEN.fullmatch(token):
        return None
    key = _token_hash(token)
    account = (select(User.id, User.username, User.role).join(LoginSession)
               .where(LoginSession.token_hash == key, User.active.is_(True)))
    row = (await session.execute(account.with_for_update(read=True, of=User))).one_or_none()
    if row is None:
        return None
    login_session = await session.get(LoginSession, key, with_for_update=True, populate_existing=True)
    if login_session is None or login_session.user_id != row.id:
        return None
    now = utcnow()
    if now >= login_session.expires_at or now - login_session.last_seen_at >= _IDLE:
        return None
    if touch:
        login_session.last_seen_at = now
    return Principal(*row)


class AnswerUnavailable(Exception):
    """The caller is signed in, but the committed answer is no longer in the chat."""


async def current_user(
    token: str | None, *, touch: bool = True, answer: tuple[str, str] | None = None,
) -> Principal | None:
    """Recheck streaming requests without extending the idle deadline."""
    if not touch:
        status = await session_status(token, answer=answer)
        return status[0] if status else None
    if not token or not _TOKEN.fullmatch(token):
        return None
    if answer is not None:
        raise ValueError('Answer confirmation cannot refresh a login')
    async with db.session_scope() as session:
        return await locked_user(session, token, touch=True)


async def session_status(token: str | None, *, answer: tuple[str, str] | None = None) -> tuple[Principal, int] | None:
    """Return the account and remaining milliseconds from the same passive read."""
    if not token or not _TOKEN.fullmatch(token):
        return None
    async with db.session_scope() as session:
        await session.connection()
        now = utcnow()
        valid = (select(User.id, User.username, User.role, LoginSession.last_seen_at,
                        LoginSession.expires_at).join(LoginSession)
                 .where(LoginSession.token_hash == _token_hash(token), User.active.is_(True),
                        LoginSession.last_seen_at > now - _IDLE, LoginSession.expires_at > now))
        if answer is not None:
            # A separate login lookup after the binding query can race with a clear.
            session_id, trace_id = answer
            bound = (select(Run.id).join(Session, Run.session_id == Session.id)
                     .where(Session.id == session_id, Session.owner_id == User.id,
                            Run.owner_id == User.id, Run.trace_id == trace_id, Run.status == 'ok')
                     .correlate(User).exists())
            valid = valid.add_columns(bound.label('bound'))
        row = (await session.execute(valid)).one_or_none()
        if row is None:
            return None
        if answer is not None and not row.bound:
            raise AnswerUnavailable
        until = min(row.expires_at, row.last_seen_at + _IDLE)
        return Principal(row.id, row.username, row.role), int((until - now).total_seconds() * 1000)


async def logout(token: str | None) -> None:
    if not token or not _TOKEN.fullmatch(token):
        return
    async with db.session_scope() as session:
        await session.execute(delete(LoginSession).where(LoginSession.token_hash == _token_hash(token)))


async def disable_user(user_id: str) -> None:
    async with db.session_scope() as session:
        await session.execute(update(User).where(User.id == user_id).values(active=False))
        await session.execute(delete(LoginSession).where(LoginSession.user_id == user_id))
