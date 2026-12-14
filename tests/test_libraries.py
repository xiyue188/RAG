"""Library ownership and grants are independent of the system role and chat ownership."""
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import update

from backend.db.models import User
from backend.services import identity
from library_support import LIBS, accounts, create, document, grant
from test_identity_access import application, client

pytestmark = pytest.mark.asyncio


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
        member = await grant(owner, kb)
        assert (await other.get(LIBS)).json()['libraries'][0]['member_id'] == member
        assert (await other.get(url + '/documents')).json()['member_id'] == member
        assert 'member_id' not in (await owner.get(url + '/documents')).json()
        assert (await other.get(LIBS)).json()['libraries'][0]['role'] == 'viewer'
        assert (await other.get(url + '/documents')).json()['documents'] == [
            {'document_id': doc, 'filename': '手记.pdf', 'version_id': version, 'chunk_count': 1}]
        for role in ('viewer', 'editor'):
            assert await grant(owner, kb, role, member_id=member) == member
            assert (await other.get(LIBS)).json()['libraries'][0]['role'] == role
            assert (await other.get(url + '/members')).status_code == 403
            assert (await other.put(url + '/members', json={'username':'alice', 'role':role})).status_code == 403
            assert (await other.delete(url + '/members/' + member)).status_code == 403
        await db.dispose_engine()
        roles = (await owner.get(url + '/members')).json()['members']
        assert [(m['username'], m['role']) for m in roles] == [('alice', 'owner'), ('bob', 'editor')]
        assert (await owner.delete(url + '/members/' + member)).status_code == 204
        assert (await other.get(url + '/documents')).status_code == 404
        assert (await other.get(LIBS)).json() == {'libraries': []}
        replacement = await grant(owner, kb)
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
        for name, role, status in [('alice','viewer',409), ('bob','owner',422), ('ghost','editor',404)]:
            assert (await owner.put(url, json={'username': name,'role':role})).status_code == status
        member = await grant(owner, kb)
        wrong = await create(owner, '另一个库')
        assert (await owner.delete(f'{LIBS}/{wrong}/members/{member}')).status_code == 404
        assert (await owner.put(url, json={'username':'bob','role':'editor'})).status_code == 409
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
