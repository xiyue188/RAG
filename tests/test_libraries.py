"""Library ownership and grants are independent of the system role and chat ownership."""
import asyncio
import json
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from sqlalchemy import select, update

from backend.db.models import LibraryMember, User
from backend.services import identity, libraries
from library_support import LIBS, accounts, create, document, grant, profile
from test_identity_access import BASE, SECRET, application, client, sign_in

pytestmark = pytest.mark.asyncio


async def test_username_alone_never_grants_access(db):
    async with accounts() as (owner, other):
        url = f'{LIBS}/{await create(owner)}/members'
        result = await owner.put(url, json={'username': 'bob', 'role': 'viewer'})
        assert result.status_code == 422
        assert (await other.get(LIBS)).json() == {'libraries': []}


async def test_service_rejects_missing_or_ambiguous_grant_target(db):
    async with accounts() as (owner, other):
        actor = (await profile(owner))['id']
        uid = (await profile(other))['id']
        kb = await create(owner)
        for invalid in ({}, {'member_id': None}, {'account_id': None},
                        {'account_id': uid, 'member_id': None}, {'account_id': uid, 'member_id': uid}):
            async with db.session_scope() as sql:
                with pytest.raises(libraries.Unavailable):
                    await libraries.set_member(sql, actor, kb, 'bob', 'viewer', **invalid)
                assert await sql.scalar(select(LibraryMember.id)) is None


async def test_invalid_member_body_does_not_echo_identifiers(db, caplog):
    async with accounts() as (owner, other):
        url = f'{LIBS}/{await create(owner)}/members'
        uid = (await profile(other))['id']
        response = await owner.put(url, json={'account_id': uid, 'role': 'viewer'})
        assert response.status_code == 422
        assert uid not in response.text + caplog.text


@pytest.mark.parametrize('key', ['role', 'account_id', 'username', 'member_id'])
async def test_duplicate_member_keys_are_redacted_and_never_written(db, caplog, key):
    async with accounts() as (owner, other):
        kb = await create(owner)
        url = f'{LIBS}/{kb}/members'
        uid = (await profile(other))['id']
        target = {'member_id': await grant(owner, kb, other)} if key == 'member_id' else {'account_id': uid}
        before = (await owner.get(url)).json()
        first = {'role': 'viewer', 'account_id': str(uuid4()), 'username': 'alice', 'member_id': None}
        valid = {'username': 'bob', 'role': 'editor', **target}
        raw = json.dumps({key: first[key]})[:-1] + ',' + json.dumps(valid)[1:]
        response = await owner.put(url, content=raw, headers={'Content-Type': 'application/json'})
        assert response.status_code == 422
        assert response.json() == {'detail': 'invalid_request'}
        assert uid not in response.text + caplog.text
        assert (await owner.get(url)).json() == before


async def test_member_write_has_exactly_one_non_null_identifier(db, caplog):
    async with accounts() as (owner, other):
        url = f'{LIBS}/{await create(owner)}/members'
        uid = (await profile(other))['id']
        add = {'username': 'bob', 'role': 'viewer', 'account_id': uid}
        for invalid in (
            {'account_id': None}, {'account_id': '  '}, {'account_id': 42},
            {'member_id': None}, {'account_id': uid, 'member_id': None},
            {'account_id': None, 'member_id': uid}, {'account_id': uid, 'member_id': uid},
        ):
            result = await owner.put(url, json={'username': 'bob', 'role': 'viewer', **invalid})
            assert result.status_code == 422
            assert uid not in result.text
        for invalid in (
            {'username': '\u212Aim'}, {'username': 'bo'}, {'username': None}, {'role': 'owner'},
            {'role': None}, {'unexpected': uid}, {'id': uid}, {'account_id': [uid]},
        ):
            result = await owner.put(url, json={**add, **invalid})
            assert result.status_code == 422
            assert uid not in result.text
        assert uid not in caplog.text
        assert (await other.get(LIBS)).json() == {'libraries': []}


async def test_match_both_fields_before_reporting_conflicts(db, caplog):
    async with accounts() as (owner, other):
        url = f'{LIBS}/{await create(owner)}/members'
        uid = (await profile(other))['id']
        aid = (await profile(owner))['id']
        # A fixed ID guarantees that changing only its case changes the submitted value.
        second_id = 'ac37dbbf-2335-44fd-81d0-5186db48094a'
        async with db.session_scope() as sql:
            sql.add(User(id=second_id, username='bob2', password_hash='unused'))
        for name, number in [('bob2', uid), ('bob', second_id), ('alice', uid), ('bob', aid),
                             ('bob2', second_id.upper()), ('bob2', second_id.replace('-', '')),
                             ('unknown', uid), ('bob', str(uuid4())), ('bob', uid[:-1]),
                             ('bob', uid + '0'), ('bob', 'bad\x00id')]:
            result = await owner.put(url, json={'username': name, 'account_id': number, 'role': 'editor'})
            assert result.status_code == 404
            assert result.json() == {'detail': 'resource_unavailable'}
        assert len((await owner.get(url)).json()['members']) == 1
        add = {'username': '  BoB  ', 'account_id': f'  {uid}\t', 'role': 'viewer'}
        result = await owner.put(url, json=add)
        assert result.status_code == 200
        row = result.json()
        assert row == {'member_id': row['member_id'], 'username': 'bob', 'role': 'viewer'}
        assert row['member_id'] != uid
        assert (await owner.put(url, json={**add, 'account_id': second_id})).status_code == 404
        assert (await owner.put(url, json={**add, 'role': 'editor'})).status_code == 409
        await db.dispose_engine()
        assert (await owner.get(url)).json()['members'] == [
            {'member_id': None, 'username': 'alice', 'role': 'owner'}, row]
        async with db.session_scope() as sql:
            member = await sql.get(LibraryMember, row['member_id'])
            assert (member.user_id, member.role) == (uid, 'viewer')
        assert uid not in caplog.text and second_id not in caplog.text


async def test_renamed_reused_and_disabled_accounts_cannot_redirect_a_grant(db):
    async with accounts() as (owner, other):
        url = f'{LIBS}/{await create(owner)}/members'
        uid = (await profile(other))['id']
        original = {'username': 'bob', 'account_id': uid, 'role': 'viewer'}
        async with db.session_scope() as sql:
            await sql.execute(update(User).where(User.id == uid).values(username='bob.new'))
        replacement = await identity.create_user('bob', SECRET)
        assert (await owner.put(url, json=original)).status_code == 404
        new = {**original, 'username': '  BOB.NEW '}
        result = await owner.put(url, json=new)
        assert result.status_code == 200 and result.json()['username'] == 'bob.new'
        change = {'username': 'bob', 'member_id': result.json()['member_id'], 'role': 'editor'}
        assert (await owner.put(url, json=change)).status_code == 404
        assert (await other.get(LIBS)).json()['libraries'][0]['role'] == 'viewer'
        await identity.disable_user(uid)
        await identity.disable_user(replacement.id)
        for body in (new, {**original, 'account_id': replacement.id}, {**change, 'username': 'bob.new'}):
            result = await owner.put(url, json=body)
            assert result.status_code == 404 and result.json() == {'detail': 'resource_unavailable'}
        assert (await owner.get(url)).json()['members'][1:] == [
            {'username': 'bob.new', 'member_id': change['member_id'], 'role': 'viewer'}]


async def test_concurrent_add_only_returns_the_committed_grant(db):
    async with accounts() as (owner, other), client(application()) as second:
        login = await second.post(BASE + '/auth/login', json={'username': 'alice', 'password': SECRET})
        assert login.status_code == 200
        url = f'{LIBS}/{await create(owner)}/members'
        pair = {'username': 'bob', 'account_id': (await profile(other))['id']}
        results = await asyncio.wait_for(asyncio.gather(
            owner.put(url, json={**pair, 'role': 'viewer'}),
            second.put(url, json={**pair, 'role': 'editor'}),
        ), timeout=10)
        assert sorted(r.status_code for r in results) == [200, 409]
        winner = next(r.json() for r in results if r.status_code == 200)
        assert (await owner.get(url)).json()['members'][1:] == [winner]
        assert (await other.get(LIBS)).json()['libraries'][0]['role'] == winner['role']


@pytest.mark.parametrize('pause_at_gate,same_library', [(False, True), (True, True), (False, False)])
async def test_remove_invalidates_inflight_add_before_login_lock(db, monkeypatch, pause_at_gate, same_library):
    app = application()
    async with client(app) as alice, client(app) as second, client(app) as bob:
        await sign_in(alice, 'alice')
        uid = await sign_in(bob, 'bob')
        login = await second.post(BASE + '/auth/login', json={'username': 'alice', 'password': SECRET})
        assert login.status_code == 200
        kb = await create(alice)
        other_kb = kb if same_library else await create(alice, 'another')
        url = f'{LIBS}/{kb}/members'
        body = {'username': 'bob', 'account_id': uid, 'role': 'editor'}
        paused, resume = asyncio.Event(), asyncio.Event()
        locked = identity.locked_user

        async def pause_first(sql, token, *, touch=False):
            if touch == pause_at_gate and not paused.is_set():
                paused.set()
                await resume.wait()
            return await locked(sql, token, touch=touch)

        monkeypatch.setattr(identity, 'locked_user', pause_first)
        pending = asyncio.create_task(alice.put(url, json=body))
        try:
            await asyncio.wait_for(paused.wait(), timeout=5)
            member = await grant(second, other_kb, bob)
            removed = await second.delete(f'{LIBS}/{other_kb}/members/{member}')
            assert removed.status_code == 204
        finally:
            resume.set()
            response = await asyncio.wait_for(pending, timeout=5)
        if not same_library:
            assert response.status_code == 200
            assert (await bob.get(LIBS)).json()['libraries'][0]['kb_id'] == kb
            return
        assert response.status_code == 409
        assert response.json() == {'detail': 'membership_conflict'}
        assert (await bob.get(LIBS)).json() == {'libraries': []}
        assert len((await alice.get(url)).json()['members']) == 1
        async with db.session_scope() as sql:
            assert await sql.scalar(select(LibraryMember.id)) is None
        assert await grant(alice, kb, bob) != member


async def test_add_arriving_during_removal_commit_cannot_restore_access(db, monkeypatch):
    async with accounts() as (owner, other):
        kb = await create(owner)
        member = await grant(owner, kb, other)
        url = f'{LIBS}/{kb}/members'
        body = {'username': 'bob', 'account_id': (await profile(other))['id'], 'role': 'editor'}
        commit = db.AsyncSession.commit
        locked = identity.locked_user
        entered = asyncio.Event()
        pending = None

        async def observe_login(sql, token, *, touch=False):
            if asyncio.current_task() is pending:
                entered.set()
            return await locked(sql, token, touch=touch)

        async def overlap(sql):
            nonlocal pending
            if any(isinstance(row, LibraryMember) for row in sql.deleted):
                pending = asyncio.create_task(owner.put(url, json=body))
                await asyncio.wait_for(entered.wait(), timeout=5)
            await commit(sql)

        monkeypatch.setattr(identity, 'locked_user', observe_login)
        monkeypatch.setattr(db.AsyncSession, 'commit', overlap)
        assert (await owner.delete(f'{url}/{member}')).status_code == 204
        assert (await asyncio.wait_for(pending, timeout=5)).status_code == 409
        assert (await other.get(LIBS)).json() == {'libraries': []}


async def test_grant_rechecks_login_and_never_acknowledges_rollback(db, monkeypatch, caplog):
    async with accounts() as (owner, other):
        url = f'{LIBS}/{await create(owner)}/members'
        uid = (await profile(other))['id']
        add = {'username': 'bob', 'account_id': uid, 'role': 'viewer'}
        locked = identity.locked_user

        async def changed_actor(sql, token, *, touch=False):
            if touch:
                return await locked(sql, token, touch=True)
            return identity.Principal(uid, 'bob', 'user')

        with monkeypatch.context() as patch:
            patch.setattr(identity, 'locked_user', changed_actor)
            assert (await owner.put(url, json=add)).status_code == 401
        commit = db.AsyncSession.commit

        async def fail_grant(sql):
            if await sql.scalar(select(LibraryMember.id)):
                raise OSError(uid)
            await commit(sql)

        with monkeypatch.context() as patch:
            patch.setattr(db.AsyncSession, 'commit', fail_grant)
            result = await owner.put(url, json=add)
            assert result.status_code == 503
            assert uid not in result.text + caplog.text
        await db.dispose_engine()
        assert (await other.get(LIBS)).json() == {'libraries': []}
        assert (await owner.put(url, json=add)).status_code == 200


async def test_library_lifecycle(db):
    async with accounts() as (owner, other):
        assert (await owner.get(LIBS)).json() == {'libraries': []}
        kb = await create(owner, '  海岸手记  ')
        assert kb != 'local'
        url = f'{LIBS}/{kb}'
        listing = await owner.get(LIBS)
        assert listing.headers['cache-control'] == 'no-store'
        assert listing.json()['libraries'] == [{'kb_id': kb, 'name': '海岸手记', 'role': 'owner'}]
        async with db.session_scope() as sql:
            await sql.execute(update(User).where(User.username == 'bob').values(role='admin'))
        assert (await other.get(LIBS)).json() == {'libraries': []}
        for path in ('/documents', '/members'):
            assert (await other.get(url + path)).status_code == 404
        assert (await owner.get(f'{LIBS}/local/documents')).status_code == 404
        doc, version = await document(db, kb)
        await document(db, kb, '已退役.pdf', active=False)
        await document(db, 'local')
        member = await grant(owner, kb, other)
        owner_id = (await profile(owner))['id']
        assert (await other.get(LIBS)).json()['libraries'][0]['member_id'] == member
        assert (await other.get(url + '/documents')).json()['member_id'] == member
        assert 'member_id' not in (await owner.get(url + '/documents')).json()
        assert (await other.get(LIBS)).json()['libraries'][0]['role'] == 'viewer'
        assert (await other.get(url + '/documents')).json()['documents'] == [
            {'document_id': doc, 'filename': '手记.pdf', 'version_id': version, 'chunk_count': 1}]
        for role in ('viewer', 'editor'):
            assert await grant(owner, kb, other, role, member_id=member) == member
            assert (await other.get(LIBS)).json()['libraries'][0]['role'] == role
            assert (await other.get(url + '/members')).status_code == 403
            add = {'username': 'alice', 'account_id': owner_id, 'role': role}
            assert (await other.put(url + '/members', json=add)).status_code == 403
            assert (await other.put(url + '/members', json={**add, 'username': 'nobody'})).status_code == 403
            change = {'username': 'bob', 'member_id': member, 'role': role}
            assert (await other.put(url + '/members', json=change)).status_code == 403
            assert (await other.delete(url + '/members/' + member)).status_code == 403
        await db.dispose_engine()
        roles = (await owner.get(url + '/members')).json()['members']
        assert [(m['username'], m['role']) for m in roles] == [('alice', 'owner'), ('bob', 'editor')]
        assert (await owner.delete(url + '/members/' + member)).status_code == 204
        assert (await other.get(url + '/documents')).status_code == 404
        assert (await other.get(LIBS)).json() == {'libraries': []}
        replacement = await grant(owner, kb, other)
        assert replacement != member
        assert (await other.get(LIBS)).json()['libraries'][0]['member_id'] == replacement
        assert (await other.get(url + '/documents')).json()['member_id'] == replacement
        assert (await owner.delete(url + '/members/' + member)).status_code == 404
        stale = {'username':'bob', 'role':'editor', 'member_id':member}
        assert (await owner.put(url + '/members', json=stale)).status_code == 409
        assert (await other.get(LIBS)).json()['libraries'][0]['role'] == 'viewer'


async def test_invalid_inputs_and_stale_writes(db):
    async with client(application(None)) as local:
        assert (await local.get(LIBS)).status_code == 404
    async with accounts() as (owner, other):
        for payload in ({'name':'   '}, {'name':'a'*81}, {'name':'kb', 'owner_id':'other'}, {'name':'a\x00b'}):
            assert (await owner.post(LIBS, json=payload)).status_code == 422
        kb = await create(owner)
        url = f'{LIBS}/{kb}/members'
        aid, uid = (await profile(owner))['id'], (await profile(other))['id']
        for name, number, role, status in [('alice', aid, 'viewer', 409), ('bob', uid, 'owner', 422),
                                           ('ghost', uid, 'editor', 404)]:
            data = {'username': name, 'account_id': number, 'role': role}
            assert (await owner.put(url, json=data)).status_code == status
        member = await grant(owner, kb, other)
        wrong = await create(owner, '另一个库')
        assert (await owner.delete(f'{LIBS}/{wrong}/members/{member}')).status_code == 404
        change = {'username': 'bob', 'member_id': member, 'role': 'editor'}
        assert (await owner.put(url, json={**change, 'username': 'alice'})).status_code == 404
        for extra in ({'account_id': uid}, {'account_id': None}):
            assert (await owner.put(url, json={**change, **extra})).status_code == 422
        assert (await other.get(LIBS)).json()['libraries'][0]['role'] == 'viewer'


async def test_library_action_rechecks_login_in_transaction(db, monkeypatch):
    async with accounts() as (owner, _):
        original = identity.locked_user
        async def expire(sql, token, *, touch=False):
            if touch:
                return await original(sql, token, touch=True)
            return None
        with monkeypatch.context() as patch:
            patch.setattr(identity, 'locked_user', expire)
            assert (await owner.post(LIBS, json={'name':'未创建'})).status_code == 401
        assert (await owner.get(LIBS)).json() == {'libraries': []}
        monkeypatch.setattr(identity, 'locked_user', AsyncMock(side_effect=RuntimeError('private-text')))
        result = await owner.get(LIBS)
        assert result.status_code == 503 and 'private-text' not in result.text
