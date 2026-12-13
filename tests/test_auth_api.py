"""Run the identity API in an isolated ASGI app. No access to the local library."""
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI

pytestmark = pytest.mark.asyncio
BASE = '/api/v1/auth'
ORIGIN = 'https://brain.test'
SAMPLE = {'username': 'reader', 'password': 'synthetic login example 163'}


def client_for(origin=ORIGIN, *, local=False):
    from backend.api.auth import auth_router
    app = FastAPI()
    app.include_router(auth_router(origin, allow_local_http=local), prefix='/api/v1')
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=origin,
                             headers={'Origin': origin})


async def test_identity_endpoints_are_available_in_isolation():
    import importlib.util
    assert importlib.util.find_spec('backend.api.auth'), 'Missing authentication router'
    async with client_for() as client:
        response = await client.get(BASE + '/me')
        assert response.status_code == 401
        assert response.headers['cache-control'] == 'no-store'


async def test_cookie_and_revocation_survive_new_client(db):
    from backend.services import identity
    user = await identity.create_user(**SAMPLE)
    public = {'id': user.id, 'username': 'reader', 'role': 'user'}
    async with client_for() as first, client_for() as other:
        response = await first.post(BASE + '/login', json=SAMPLE)
        assert response.status_code == 200 and response.json() == public
        cookie = response.headers['set-cookie'].lower()
        for flag in ('httponly', 'secure', 'samesite=strict', 'path=/'):
            assert flag in cookie
        assert 'domain=' not in cookie and response.headers['cache-control'] == 'no-store'
        assert (await first.get(BASE + '/me')).json() == public
        assert (await other.get(BASE + '/me')).status_code == 401
        assert (await first.post(BASE + '/login', json=SAMPLE)).status_code == 409
        other.cookies.update(first.cookies)
        assert (await other.get(BASE + '/me')).json() == public
        result = await first.post(BASE + '/logout')
        assert result.status_code == 204 and result.content == b''
        assert not first.cookies
        assert (await other.get(BASE + '/me')).status_code == 401
        assert (await first.post(BASE + '/logout')).status_code == 204


async def test_rejections_do_not_echo_credentials(db):
    from backend.services import identity
    await identity.create_user(**SAMPLE)
    async with client_for() as client:
        wrong = await client.post(BASE + '/login', json={**SAMPLE, 'password': 'bad'})
        unknown = await client.post(BASE + '/login', json={**SAMPLE, 'username': 'unknown'})
        assert wrong.status_code == unknown.status_code == 401
        assert wrong.json() == unknown.json()
        for body in ({**SAMPLE, 'role': 'admin'}, {'password': SAMPLE['password']},
                     {**SAMPLE, 'password': 123}, {**SAMPLE, 'password': 'x' * 129}):
            r = await client.post(BASE + '/login', json=body)
            assert r.status_code == 422
            assert SAMPLE['password'] not in r.text and 'input' not in r.text
            assert 'set-cookie' not in r.headers
        for body in (b'{', b'\xff', b' ' * 4097):
            r = await client.post(BASE + '/login', content=body, headers={'content-type': 'application/json'})
            assert r.status_code == 422
        assert not client.cookies


@pytest.mark.parametrize('origin', [None, 'null', 'https://other.test', ORIGIN + '.test'])
async def test_write_requires_exact_origin(origin):
    async with client_for() as client:
        client.headers.pop('origin')
        if origin is not None:
            client.headers['origin'] = origin
        for op in ('login', 'logout'):
            r = await client.post(BASE + '/' + op, json=SAMPLE)
            assert r.status_code == 403
            assert 'set-cookie' not in r.headers


async def test_http_is_an_explicit_loopback_exception(db):
    from backend.services import identity
    from backend.api.auth import auth_router
    local = 'http://127.0.0.1:5173'
    for origin in ('http://example.org', 'http://localhost.example.org', '*', 'https://x/path'):
        with pytest.raises(ValueError):
            auth_router(origin, allow_local_http=True)
    with pytest.raises(ValueError):
        auth_router(local)
    await identity.create_user(**SAMPLE)
    async with client_for(local, local=True) as client:
        r = await client.post(BASE + '/login', json=SAMPLE)
        assert r.status_code == 200 and 'secure' not in r.headers['set-cookie'].lower()
        assert (await client.get(BASE + '/me')).status_code == 200


@pytest.mark.parametrize(('op', 'func'), [('login', 'login'), ('me', 'session_status'), ('logout', 'logout')])
async def test_outage_is_not_an_invalid_login_or_a_confirmed_logout(db, monkeypatch, op, func):
    from backend.services import identity
    failure = AsyncMock(side_effect=RuntimeError('private test details'))
    monkeypatch.setattr(identity, func, failure)
    async with client_for() as client:
        r = await (client.get(BASE + '/me') if op == 'me' else client.post(BASE + '/' + op, json=SAMPLE))
        assert r.status_code == 503 and 'private' not in r.text
        assert 'set-cookie' not in r.headers and r.headers['cache-control'] == 'no-store'
        failure.assert_awaited_once()
