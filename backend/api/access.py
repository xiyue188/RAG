"""One HTTP boundary for anonymous local use and private accounts."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from fastapi import FastAPI, HTTPException, Request
from starlette.datastructures import MutableHeaders
from starlette.responses import JSONResponse

from backend.api.auth import auth_router, cookie_name
from backend.services import identity, libraries
from backend.db.session import session_scope

logger = logging.getLogger(__name__)
_PREFIX = '/api/v1'
_RUNS = _PREFIX + '/runs/'
_RESEARCH = _PREFIX + '/research'
_PUBLIC = {'/live', '/health', '/', '/docs', '/redoc', '/openapi.json', '/docs/oauth2-redirect'}
_AUTH = {_PREFIX + '/auth/' + action for action in ('login', 'me', 'logout', 'mode')}


@dataclass(eq=False, repr=False)
class _Delivery:
    """Request-local guard for a single application event loop, removed even on disconnect."""
    owner: str | None
    chat: str
    token: str | None
    grants: frozenset[str] = frozenset()
    listing: bool = False
    membership_changed: bool = False
    clearing: bool = False
    cleared: bool = False
    revoked: bool = False
    sending: bool = False
    pending_add_path: str | None = None
    removing_path: str | None = None
    chats: set[str] = field(default_factory=set)

    def covers_chat(self, session_id: str) -> bool:
        return self.listing or self.chat == session_id or session_id in self.chats

    def check_add(self) -> None:
        if self.membership_changed:
            raise libraries.Conflict

    async def confirm_membership(self, library: libraries.LibraryScope) -> None:
        # A delete may still roll back. A fresh read acquires the same library lock
        # after the writer releases it, covering retries while this query is closing.
        while self.membership_changed:
            self.membership_changed = False
            async with session_scope() as sql:
                await library.recheck(sql, self.owner)


def track_delivery(request: Request, chat='', grants=frozenset(), *, chats=(), listing=False) -> _Delivery:
    delivery = getattr(request.state, 'delivery', None)
    if delivery is None:
        delivery = _Delivery(request.state.principal.id, chat, request.state.login_token, grants)
        request.state.delivery = delivery
        request.state.deliveries.add(delivery)
    delivery.listing = delivery.listing or listing
    delivery.chats.update(chats)
    return delivery


def interrupt_member(request: Request, member_id: str, *, removed_from: str | None = None) -> None:
    # Called under the library and member write locks. Never wait on a network send.
    active = [d for d in request.state.deliveries if member_id in d.grants]
    if any(d.sending for d in active):
        raise libraries.Conflict
    for delivery in active:
        delivery.membership_changed = True
    if removed_from is not None:
        # A PUT may still be authenticating or reading its body. Invalidate all
        # pending additions to this library without retaining account IDs.
        path = f'{_PREFIX}/libraries/{removed_from}/members'
        track_delivery(request).removing_path = path
        for delivery in request.state.deliveries:
            if delivery.pending_add_path == path:
                delivery.membership_changed = True


async def chat_options(
    request: Request | None, session_id: str | None, *, retrieval: bool | None = None,
    clear: bool = False, recheck: bool = False, kb_id: str | None = None, document_ids: list[str] | None = None,
):
    """Reject foreign and unknown IDs before loading even a cached conversation."""
    actor = getattr(request.state, 'principal', None) if request is not None else None
    if (actor is None or not retrieval) and (kb_id is not None or document_ids is not None):
        raise HTTPException(422, 'unexpected_library_scope')
    if actor is None:
        return {}
    if retrieval and not kb_id:
        raise HTTPException(403, 'library_access_unavailable')
    library = None
    if session_id is not None or retrieval:
        try:
            library = await libraries.bind_chat(actor.id, session_id, retrieval=retrieval,
                                                kb_id=kb_id, document_ids=document_ids)
        except libraries.Unavailable:
            raise HTTPException(404, 'conversation_unavailable') from None
        except libraries.Conflict:
            raise HTTPException(409, 'new_conversation_required') from None
        except Exception as exc:
            logger.error('Ownership unavailable: %s', type(exc).__name__)
            raise HTTPException(503, 'identity_unavailable') from None
    delivery = None
    if not clear and (library or retrieval is None):
        grants = frozenset([library.member_id]) if library and library.member_id else frozenset()
        delivery = track_delivery(request, session_id or '', grants)
    if recheck:
        try:
            current = await identity.current_user(request.state.login_token, touch=False)
            if library:
                await delivery.confirm_membership(library)
        except libraries.Unavailable:
            raise HTTPException(404, 'conversation_unavailable') from None
        except Exception:
            raise HTTPException(503, 'identity_unavailable') from None
        if current is None or current.id != actor.id or delivery.revoked:
            raise HTTPException(401, 'authentication_required')
        if delivery.cleared:
            raise HTTPException(404, 'conversation_unavailable')
        delivery.sending = True
    if retrieval is None and not clear:
        if recheck:
            return {'owner_id': actor.id, 'library_scope': library}
        return {'owner_id': actor.id}
    token = request.state.login_token
    pending = request.state.deliveries
    if clear:
        if any(d.sending and d.owner == actor.id and d.covers_chat(session_id) for d in pending):
            raise HTTPException(409, 'conversation_busy')
        # A run lookup can finish after this guard, while the delete is still pending.
        track_delivery(request, session_id).clearing = True

    async def still_authorized(transaction=None, *, answer=None):
        nonlocal delivery
        if answer is not None:
            delivery = track_delivery(request, answer[0])
            delivery.chat = answer[0]
        if transaction is None:
            current = await identity.current_user(token, touch=False, answer=answer)
        else:
            current = await identity.locked_user(transaction, token)
        if current is None or current.id != actor.id:
            return False
        if library is not None:
            if transaction is not None:
                await library.recheck(transaction, actor.id)
            else:
                async with session_scope() as sql:
                    await library.recheck(sql, actor.id)
                if delivery:
                    await delivery.confirm_membership(library)
        if delivery and delivery.revoked:
            return False
        if answer is not None:
            if delivery.cleared:
                raise identity.AnswerUnavailable
            delivery.sending = True
        return True

    options = {'owner_id': actor.id, 'still_authorized': still_authorized}
    if library is not None and not clear:
        options['library_scope'] = library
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
        run_path = path.startswith(_RUNS)
        run_tail = path[len(_RUNS):] if run_path else ''
        # 状态查询与回放都必须先经过同一身份边界；回放不是公开的
        # 静态详情，不能靠路由存在就绕过账号和原库授权核验。
        read_run = (
            run_path and request.method == 'GET'
            and ('/' not in run_tail
                 or (run_tail.count('/') == 1 and run_tail.endswith('/replay')))
        )
        research = path == _RESEARCH or path.startswith(_RESEARCH + '/')
        polling = research and request.method == 'GET'
        actor = await identity.current_user(token, touch=not (run_path or polling))
        expected = request.headers.getlist('x-workspace-user')
        if actor is None or (expected and expected != [actor.id]):
            return 401, 'authentication_required'
        if not (read_run or research or path in {_PREFIX + '/chat/message', _PREFIX + '/chat/stream',
                                     _PREFIX + '/config/thresholds', _PREFIX + '/libraries',
                                     _PREFIX + '/chat/sessions'}
                or path.startswith((_PREFIX + '/chat/history/', _PREFIX + '/chat/session/', _PREFIX + '/libraries/'))):
            return 403, 'resource_unavailable'
        request.state.principal = actor
        request.state.login_token = token
        return None

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http' or scope['path'] in _PUBLIC or scope['method'] == 'OPTIONS':
            return await self.app(scope, receive, send)
        request = Request(scope)
        # Register before the first login await. Only requests already inside
        # this application instance can be ordered against a removal.
        if self.origin and scope['method'] == 'PUT' and scope['path'].endswith('/members'):
            delivery = _Delivery(None, '', None, pending_add_path=scope['path'])
            # The removal may already have scanned pending requests and be committing.
            delivery.membership_changed = any(d.removing_path == scope['path'] for d in self.deliveries)
            request.state.delivery = delivery
            self.deliveries.add(delivery)
        try:
            await self._dispatch(request, receive, send)
        finally:
            self.deliveries.discard(getattr(request.state, 'delivery', None))

    async def _dispatch(self, request, receive, send):
        scope = request.scope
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
            delivery = getattr(request.state, 'delivery', None)
            if message['type'] == 'http.response.start':
                MutableHeaders(scope=message)['Cache-Control'] = 'no-store'
                # A clear/logout can commit while the final query is releasing its connection.
                if delivery and delivery.clearing and message['status'] == 200:
                    for item in self.deliveries:
                        if item.owner == delivery.owner and item.covers_chat(delivery.chat):
                            item.cleared = True
                if scope['path'] == _PREFIX + '/auth/logout' and message['status'] == 204:
                    token = request.cookies.get(cookie_name(self.origin))
                    for item in self.deliveries:
                        if item.token == token:
                            item.revoked = True
            if delivery and delivery.grants and not delivery.sending and message.get('body'):
                # Only protect the actual send of a streaming frame, never model generation.
                delivery.sending = True
                try:
                    await send(message)
                finally:
                    delivery.sending = False
            else:
                await send(message)

        await self.app(scope, receive, private_send)


def install_api(app: FastAPI, origin: str | None, *, allow_local_http: bool = False) -> None:
    from backend.api import routes, sse, upload

    @app.get(_PREFIX + '/auth/mode')
    async def workspace_mode():
        # Local requests still pass the empty-account check in IdentityGate.
        return JSONResponse({'mode': 'account' if origin else 'local'}, headers={'Cache-Control': 'no-store'})

    if origin is not None:
        from backend.api.libraries import router as library_router
        from backend.api.library_documents import router as documents_router
        from backend.api.runs import router as runs_router
        from backend.api.research import router as research_router
        from backend.services.research import ResearchTasks
        app.state.research = ResearchTasks()
        app.include_router(research_router, prefix=_PREFIX)
        app.include_router(library_router, prefix=_PREFIX)
        app.include_router(documents_router, prefix=_PREFIX)
        app.include_router(runs_router, prefix=_PREFIX)
        app.include_router(auth_router(origin, allow_local_http=allow_local_http), prefix=_PREFIX)
    app.include_router(routes.router, prefix=_PREFIX, tags=['REST API'])
    app.include_router(sse.post_router if origin else sse.router, prefix=_PREFIX, tags=['SSE Stream'])
    app.include_router(upload.router, prefix=_PREFIX, tags=['Documents'])
    app.add_middleware(IdentityGate, origin=origin)
