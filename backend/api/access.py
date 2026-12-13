"""One HTTP boundary for anonymous local use and private accounts."""
from __future__ import annotations

import logging
from dataclasses import dataclass

from fastapi import FastAPI, HTTPException, Request
from starlette.datastructures import MutableHeaders
from starlette.responses import JSONResponse

from backend.api.auth import auth_router, cookie_name
from backend.services import identity

logger = logging.getLogger(__name__)
_PREFIX = '/api/v1'
_PUBLIC = {'/live', '/health', '/', '/docs', '/redoc', '/openapi.json', '/docs/oauth2-redirect'}
_AUTH = {_PREFIX + '/auth/' + action for action in ('login', 'me', 'logout', 'mode')}


@dataclass(eq=False, repr=False)
class _Delivery:
    """Only lives from the final SQL check through ASGI send, on one event loop."""
    owner: str
    chat: str
    token: str
    cleared: bool = False
    revoked: bool = False
    sending: bool = False


async def chat_options(
    request: Request | None, session_id: str | None, *, retrieval: bool | None = None,
    clear: bool = False, recheck: bool = False,
):
    """Reject foreign and unknown IDs before loading even a cached conversation."""
    actor = getattr(request.state, 'principal', None) if request is not None else None
    if actor is None:
        return {}
    if session_id is not None:
        try:
            owns = await identity.owns_chat(actor.id, session_id)
        except Exception as exc:
            logger.error('Ownership unavailable: %s', type(exc).__name__)
            raise HTTPException(503, 'identity_unavailable') from None
        if not owns:
            raise HTTPException(404, 'conversation_unavailable')
    if retrieval:
        raise HTTPException(403, 'library_access_unavailable')
    if recheck:
        try:
            current = await identity.current_user(request.state.login_token, touch=False)
        except Exception:
            raise HTTPException(503, 'identity_unavailable') from None
        if current is None or current.id != actor.id:
            raise HTTPException(401, 'authentication_required')
    if retrieval is None and not clear:
        return {'owner_id': actor.id}
    token = request.state.login_token
    pending = request.state.deliveries
    if clear:
        if any(d.sending and d.owner == actor.id and d.chat == session_id for d in pending):
            raise HTTPException(409, 'conversation_busy')
        request.state.clearing = session_id

    async def still_authorized(transaction=None, *, answer=None):
        if answer is not None:
            delivery = _Delivery(actor.id, answer[0], token)
            request.state.delivery = delivery
            pending.add(delivery)
        if transaction is None:
            current = await identity.current_user(token, touch=False, answer=answer)
        else:
            current = await identity.locked_user(transaction, token)
        if current is None or current.id != actor.id:
            return False
        if answer is not None:
            if delivery.revoked:
                return False
            if delivery.cleared:
                raise identity.AnswerUnavailable
            delivery.sending = True
        return True

    options = {'owner_id': actor.id, 'still_authorized': still_authorized}
    if retrieval is not None:
        options['require_existing'] = session_id is not None
    return options


class IdentityGate:
    """Check before reading request bodies. Keep streaming responses unbuffered."""
    def __init__(self, app, origin: str | None):
        self.app = app
        self.origin = origin
        self.deliveries: set[_Delivery] = set()

    async def _reject(self, request):
        if self.origin is None:
            if await identity.has_accounts():
                return 503, 'identity_configuration_required'
            return None
        path = request.scope['path']
        if path in _AUTH:
            return None
        origins = request.headers.getlist('origin')
        if origins and origins != [self.origin]:
            return 403, 'origin_denied'
        if request.method not in {'GET', 'HEAD'} and not origins:
            return 403, 'origin_denied'
        if path.rstrip('/') == _PREFIX + '/chat/stream-get':
            return 405, 'post_required'
        token = request.cookies.get(cookie_name(self.origin))
        actor = await identity.current_user(token)
        expected = request.headers.getlist('x-workspace-user')
        if actor is None or (expected and expected != [actor.id]):
            return 401, 'authentication_required'
        if not (path in {_PREFIX + '/chat/message', _PREFIX + '/chat/stream', _PREFIX + '/config/thresholds'}
                or path.startswith((_PREFIX + '/chat/history/', _PREFIX + '/chat/session/'))):
            return 403, 'resource_unavailable'
        request.state.principal = actor
        request.state.login_token = token
        return None

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http' or scope['path'] in _PUBLIC or scope['method'] == 'OPTIONS':
            return await self.app(scope, receive, send)
        request = Request(scope)
        try:
            denied = await self._reject(request)
        except Exception as exc:
            logger.error('Identity unavailable: %s', type(exc).__name__)
            denied = 503, 'identity_unavailable'
        if denied:
            code, detail = denied
            response = JSONResponse({'detail': detail}, status_code=code, headers={'Cache-Control': 'no-store'})
            return await response(scope, receive, send)

        if not self.origin:
            return await self.app(scope, receive, send)
        request.state.deliveries = self.deliveries

        async def private_send(message):
            if message['type'] == 'http.response.start':
                MutableHeaders(scope=message)['Cache-Control'] = 'no-store'
                # A clear/logout can commit while the final query is releasing its connection.
                clearing = getattr(request.state, 'clearing', None)
                if clearing and message['status'] == 200:
                    for item in self.deliveries:
                        if item.owner == request.state.principal.id and item.chat == clearing:
                            item.cleared = True
                if scope['path'] == _PREFIX + '/auth/logout' and message['status'] == 204:
                    token = request.cookies.get(cookie_name(self.origin))
                    for item in self.deliveries:
                        if item.token == token:
                            item.revoked = True
            await send(message)

        try:
            await self.app(scope, receive, private_send)
        finally:
            self.deliveries.discard(getattr(request.state, 'delivery', None))


def install_api(app: FastAPI, origin: str | None, *, allow_local_http: bool = False) -> None:
    from backend.api import routes, sse, upload

    @app.get(_PREFIX + '/auth/mode')
    async def workspace_mode():
        # Local requests still pass the empty-account check in IdentityGate.
        return JSONResponse({'mode': 'account' if origin else 'local'}, headers={'Cache-Control': 'no-store'})

    if origin is not None:
        app.include_router(auth_router(origin, allow_local_http=allow_local_http), prefix=_PREFIX)
    app.include_router(routes.router, prefix=_PREFIX, tags=['REST API'])
    app.include_router(sse.post_router if origin else sse.router, prefix=_PREFIX, tags=['SSE Stream'])
    app.include_router(upload.router, prefix=_PREFIX, tags=['Documents'])
    app.add_middleware(IdentityGate, origin=origin)
