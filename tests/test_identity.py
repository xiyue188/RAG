'''Identity service contracts against the temporary file-backed SQLite fixture.'''
import asyncio
import hashlib
import threading
from base64 import urlsafe_b64decode
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from uuid import UUID

import pytest
from sqlalchemy import select, text, update
from sqlalchemy.exc import IntegrityError, OperationalError

from backend.db import models
from backend.services import identity

pytestmark = pytest.mark.asyncio
PASSWORD = '  synthetic passphrase  '


async def test_login_returns_only_public_identity_and_stores_only_digests(db):
    user = await identity.create_user('  Stu.D_ent-1\t', PASSWORD)
    assert asdict(user) == {'id': str(UUID(user.id)), 'username': 'stu.d_ent-1', 'role': 'user'}
    other = await identity.create_user('bob', PASSWORD)
    principal, token = await identity.login(' STU.d_ENT-1 ', PASSWORD)
    assert principal == user
    assert len(urlsafe_b64decode(token + '=')) == 32
    async with db.session_scope() as session:
        first = await session.get(models.User, user.id)
        second = await session.get(models.User, other.id)
        assert first.active and first.password_hash != second.password_hash
        assert PASSWORD not in first.password_hash
        algorithm, version, salt, digest = first.password_hash.split('$')
        assert (algorithm, version) == ('scrypt', 'v1')
        assert len(bytes.fromhex(salt)) >= 16
        saved = (await session.scalars(select(models.LoginSession))).one()
        assert saved.user_id == user.id
        assert saved.token_hash == hashlib.sha256(token.encode()).hexdigest()

    expected = await asyncio.to_thread(
        hashlib.scrypt, PASSWORD.encode(), salt=bytes.fromhex(salt),
        n=2**15, r=8, p=3, maxmem=64 * 1024**2, dklen=32,
    )
    assert digest == expected.hex()
    assert await identity.current_user(saved.token_hash) is None
    assert await identity.current_user(token) == user


@pytest.mark.parametrize('username', ['', 'ab', 'a' * 65, 'a b', 'a@b', 'a/b', 'ab\u212a', 'ab\uff10'])
async def test_invalid_name_cannot_create_or_authenticate(db, username):
    with pytest.raises(ValueError):
        await identity.create_user(username, PASSWORD)
    assert await identity.login(username, PASSWORD) is None


@pytest.mark.parametrize('password', ['a' * 14, 'x' * 129, 'x' * 15 + '\ud800'])
async def test_invalid_password_is_rejected(db, password):
    with pytest.raises(ValueError):
        await identity.create_user('reader', password)
    assert await identity.login('reader', password) is None


@pytest.mark.parametrize(('username', 'password'), [('abc', ' ' + 'x' * 13 + ' '), ('A' * 64, '\u754c' * 128)])
async def test_name_and_password_lengths_count_characters(db, username, password):
    owner = await identity.create_user(username, password)
    assert (await identity.login(username, password))[0] == owner


async def test_bad_credentials_never_issue_sessions(db):
    await identity.create_user('abk', PASSWORD)
    assert await identity.login('ab\u212a', PASSWORD) is None
    assert await identity.login('abk', PASSWORD.strip()) is None
    assert await identity.login('abk', 'incorrect password') is None
    assert await identity.login('unknown', PASSWORD) is None
    async with db.session_scope() as session:
        assert await session.scalar(select(models.LoginSession)) is None


async def test_concurrent_duplicate_only_creates_one_user(db):
    results = await asyncio.gather(
        identity.create_user(' Reader ', PASSWORD), identity.create_user('READER', PASSWORD),
        return_exceptions=True,
    )
    assert sum(isinstance(result, ValueError) for result in results) == 1
    winner, = [result for result in results if isinstance(result, identity.Principal)]
    async with db.session_scope() as session:
        assert (await session.scalars(select(models.User.id))).one() == winner.id


async def test_create_propagates_unrelated_integrity_error(db):
    async with db.session_scope() as session:
        await session.execute(text('''CREATE TRIGGER reject_user BEFORE INSERT ON users
            BEGIN SELECT RAISE(ABORT, 'storage failure'); END'''))
    with pytest.raises(IntegrityError):
        await identity.create_user('reader', PASSWORD)


async def test_utc_expiry_is_exclusive_and_activity_only_extends_idle_time(db, monkeypatch):
    start = datetime(2026, 12, 13, 23, 59, tzinfo=timezone.utc)
    now = start
    monkeypatch.setattr(identity, 'utcnow', lambda: now)
    user = await identity.create_user('reader', PASSWORD)
    _, idle = await identity.login('reader', PASSWORD)
    _, busy = await identity.login('reader', PASSWORD)
    now = start + timedelta(minutes=30) - timedelta(microseconds=1)
    assert await identity.current_user(busy) == user
    now = start + timedelta(minutes=30)
    assert await identity.current_user(idle) is None
    assert await identity.current_user(busy) == user

    for minutes in range(50, 480, 20):
        now = start + timedelta(minutes=minutes)
        assert await identity.current_user(busy) == user
    now = start + timedelta(hours=8) - timedelta(microseconds=1)
    assert await identity.current_user(busy) == user
    async with db.session_scope() as session:
        row = await session.get(models.LoginSession, hashlib.sha256(busy.encode()).hexdigest())
        assert row.created_at == start and row.last_seen_at == now
        assert row.expires_at == start + timedelta(hours=8)
    now += timedelta(microseconds=1)
    assert await identity.current_user(busy) is None


async def test_each_lookup_reads_current_role_and_active_flag(db):
    owner = await identity.create_user('reader', PASSWORD)
    _, token = await identity.login('reader', PASSWORD)
    async with db.session_scope() as session:
        (await session.get(models.User, owner.id)).role = 'admin'
    assert (await identity.current_user(token)).role == 'admin'
    async with db.session_scope() as session:
        (await session.get(models.User, owner.id)).active = False
    assert await identity.current_user(token) is None
    assert await identity.login('reader', PASSWORD) is None


@pytest.mark.parametrize('change', ['password_hash', 'active'])
async def test_login_rechecks_account_after_hash_without_holding_connection(db, monkeypatch, change):
    owner = await identity.create_user('reader', PASSWORD)
    started, resume = threading.Event(), threading.Event()
    original = hashlib.scrypt
    loop_thread = threading.get_ident()

    def paused(*args, **kwargs):
        assert threading.get_ident() != loop_thread
        started.set()
        assert resume.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(hashlib, 'scrypt', paused)
    attempt = asyncio.create_task(identity.login('reader', PASSWORD))
    try:
        assert await asyncio.to_thread(started.wait, 3)
        async with db.session_scope() as session:
            user = await session.get(models.User, owner.id)
            if change == 'active':
                user.active = False
            else:
                user.password_hash = 'replaced'
    finally:
        resume.set()
        result = await attempt
    assert result is None
    async with db.session_scope() as session:
        assert await session.scalar(select(models.LoginSession)) is None


async def test_hashing_bound_survives_cancellation(db, monkeypatch):
    original = hashlib.scrypt
    loop_thread = threading.get_ident()
    ready, release = threading.Event(), threading.Event()
    lock = threading.Lock()
    active = peak = 0

    def measured(*args, **kwargs):
        nonlocal active, peak
        assert threading.get_ident() != loop_thread
        with lock:
            active += 1
            peak = max(peak, active)
            if active == 2:
                ready.set()
        try:
            assert release.wait(5)
            return original(*args, **kwargs)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(hashlib, 'scrypt', measured)
    jobs = [asyncio.create_task(identity.create_user(f'user{i}', PASSWORD)) for i in range(5)]
    try:
        assert await asyncio.to_thread(ready.wait, 3)
        jobs[0].cancel()
        with pytest.raises(asyncio.CancelledError):
            await jobs[0]
    finally:
        release.set()
        results = await asyncio.gather(*jobs, return_exceptions=True)
    assert peak == 2
    assert all(isinstance(item, identity.Principal) for item in results[1:])
    assert await identity.login('user0', PASSWORD) is None


async def test_has_accounts_includes_disabled_users(db):
    assert await identity.has_accounts() is False
    await identity.create_user('reader', PASSWORD)
    assert await identity.has_accounts() is True
    async with db.session_scope() as session:
        await session.execute(update(models.User).values(active=False))
    assert await identity.has_accounts() is True


async def test_owns_chat_matches_only_exact_owner_and_valid_session_id(db):
    owner = await identity.create_user('reader', PASSWORD)
    other = await identity.create_user('other', PASSWORD)
    chat_id = 's' * 64
    async with db.session_scope() as session:
        session.add_all([
            models.Session(id=chat_id, owner_id=owner.id),
            models.Session(id='legacy', owner_id=None),
            # SQLite can store invalid IDs despite the declared VARCHAR length.
            models.Session(id='', owner_id=owner.id),
            models.Session(id=chat_id + 's', owner_id=owner.id),
        ])
    assert await identity.owns_chat(owner.id, chat_id) is True
    assert await identity.owns_chat(other.id, chat_id) is False
    for invalid in ('legacy', 'absent', '', chat_id + 's'):
        assert await identity.owns_chat(owner.id, invalid) is False
    assert await identity.owns_chat('', chat_id) is False


async def test_stream_checks_are_read_only_and_do_not_extend_idle_time(db, monkeypatch):
    start = datetime(2026, 12, 13, tzinfo=timezone.utc)
    now = start
    monkeypatch.setattr(identity, 'utcnow', lambda: now)
    user = await identity.create_user('reader', PASSWORD)
    _, token = await identity.login('reader', PASSWORD)
    async with db.session_scope() as session:
        await session.execute(text('''CREATE TRIGGER no_touch BEFORE UPDATE ON login_sessions
            BEGIN SELECT RAISE(ABORT, 'unexpected session write'); END'''))
    for minutes in (1, 10, 29):
        now = start + timedelta(minutes=minutes)
        assert await identity.current_user(token, touch=False) == user
    async with db.session_scope() as session:
        assert await session.scalar(select(models.LoginSession.last_seen_at)) == start
    now += timedelta(minutes=1)
    assert await identity.current_user(token, touch=False) is None
    assert await identity.current_user(token) is None


async def test_stream_checks_require_matching_token_active_user_and_absolute_expiry(db, monkeypatch):
    now = datetime(2026, 12, 13, tzinfo=timezone.utc)
    monkeypatch.setattr(identity, 'utcnow', lambda: now)
    await identity.create_user('reader', PASSWORD)
    _, token = await identity.login('reader', PASSWORD)
    assert await identity.current_user('x' * 43, touch=False) is None
    async with db.session_scope() as session:
        await session.execute(update(models.User).values(active=False))
    assert await identity.current_user(token, touch=False) is None
    now += timedelta(hours=8)
    async with db.session_scope() as session:
        await session.execute(update(models.User).values(active=True))
        await session.execute(update(models.LoginSession).values(last_seen_at=now - timedelta(seconds=1)))
    assert await identity.current_user(token, touch=False) is None


async def test_logout_is_per_token_idempotent_and_survives_reopening(db):
    owner = await identity.create_user('reader', PASSWORD)
    (_, first), (_, second) = await asyncio.gather(
        identity.login('reader', PASSWORD), identity.login('reader', PASSWORD),
    )
    assert first != second
    for invalid in (None, '', 'invalid', 'x' * 43, '\ud800'):
        assert await identity.current_user(invalid) is None
        assert await identity.logout(invalid) is None
    await db.dispose_engine()
    assert await identity.current_user(first) == owner
    await asyncio.gather(identity.logout(first), identity.logout(first))
    await db.dispose_engine()
    assert await identity.current_user(first) is None
    assert await identity.current_user(first, touch=False) is None
    assert await identity.current_user(second) == owner


async def test_disable_revokes_all_and_only_target_sessions_even_after_reactivation(db):
    reader = await identity.create_user('reader', PASSWORD)
    other = await identity.create_user('other', PASSWORD)
    _, first = await identity.login('reader', PASSWORD)
    _, second = await identity.login('reader', PASSWORD)
    _, other_token = await identity.login('other', PASSWORD)
    await identity.disable_user(reader.id)
    assert await identity.login('reader', PASSWORD) is None
    await db.dispose_engine()
    async with db.session_scope() as session:
        account = await session.get(models.User, reader.id)
        assert account.active is False
        assert (await session.scalars(select(models.LoginSession.user_id))).all() == [other.id]
        account.active = True
    assert await identity.current_user(first) is None
    assert await identity.current_user(second, touch=False) is None
    assert await identity.current_user(other_token) == other


async def test_failed_commit_cannot_issue_refresh_or_confirm_revocation(db, monkeypatch):
    now = datetime(2026, 12, 13, tzinfo=timezone.utc)
    monkeypatch.setattr(identity, 'utcnow', lambda: now)
    user = await identity.create_user('reader', PASSWORD)
    _, token = await identity.login('reader', PASSWORD)
    initial = now
    now += timedelta(minutes=1)
    async with db.session_scope() as session:
        # Let all writes succeed, then force SQLite to reject COMMIT itself.
        await session.execute(text('''CREATE TABLE deferred_failure (
            unknown_id TEXT REFERENCES users(id) DEFERRABLE INITIALLY DEFERRED)'''))
        for op in ('INSERT', 'UPDATE', 'DELETE'):
            await session.execute(text(f'''CREATE TRIGGER reject_{op} AFTER {op} ON login_sessions
                BEGIN INSERT INTO deferred_failure VALUES ('missing'); END'''))
    with pytest.raises(IntegrityError):
        await identity.login('reader', PASSWORD)
    with pytest.raises(IntegrityError):
        await identity.current_user(token)
    with pytest.raises(IntegrityError):
        await identity.logout(token)
    with pytest.raises(IntegrityError):
        await identity.disable_user(user.id)
    await db.dispose_engine()
    assert await identity.current_user(token, touch=False) == user
    async with db.session_scope() as session:
        assert (await session.scalars(select(models.LoginSession.last_seen_at))).one() == initial


async def test_storage_read_failure_cannot_be_treated_as_no_accounts_or_auth_failure(db):
    await identity.create_user('reader', PASSWORD)
    _, token = await identity.login('reader', PASSWORD)
    async with db.session_scope() as session:
        await session.execute(text('ALTER TABLE users RENAME TO unavailable_users'))
    with pytest.raises(OperationalError):
        await identity.has_accounts()
    with pytest.raises(OperationalError):
        await identity.login('reader', PASSWORD)
    for touch in (True, False):
        with pytest.raises(OperationalError):
            await identity.current_user(token, touch=touch)
