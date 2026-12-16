'''Account-only status recovery. Never regenerate an answer during a lookup.'''
import logging

from fastapi import APIRouter, HTTPException, Request

from backend.api.access import track_delivery
from backend.db.session import session_scope
from backend.services import libraries, run_lookup, run_replay

logger = logging.getLogger(__name__)
router = APIRouter(prefix='/runs', tags=['Runs'])


@router.get('/{trace_id}/replay')
async def get_replay(request: Request, trace_id: str):
    """Return persisted facts only; never regenerate the answer."""
    actor = request.state.principal.id
    delivery = track_delivery(request)
    try:
        async with run_lookup.authorized_status(request.state.login_token, actor, trace_id) as (result, scope):
            delivery.chat = result['session_id'] or ''
            if scope and scope.member_id:
                delivery.grants = frozenset([scope.member_id])
        if scope:
            await delivery.confirm_membership(scope)
        if delivery.revoked:
            raise libraries.NotSignedIn
        if delivery.cleared:
            raise libraries.Unavailable
        if delivery.chat and any(d.clearing and d.owner == actor and d.chat == delivery.chat
                                 for d in request.state.deliveries):
            raise libraries.Conflict
        delivery.sending = True
        replay = await run_replay.read_replay(trace_id, actor, versions=scope.versions if scope else None)
        if replay is None:
            raise libraries.Unavailable
        if scope:
            async with session_scope() as sql:
                await scope.recheck(sql, actor)
        if delivery.revoked:
            raise libraries.NotSignedIn
        if delivery.cleared:
            raise libraries.Unavailable
        return replay
    except libraries.NotSignedIn:
        raise HTTPException(401, 'authentication_required') from None
    except libraries.Unavailable:
        raise HTTPException(404, 'resource_unavailable') from None
    except libraries.Conflict:
        raise HTTPException(409, 'conversation_busy') from None
    except Exception as exc:
        logger.error('Run replay failed: %s', type(exc).__name__)
        raise HTTPException(503, 'run_replay_unavailable') from None


@router.get('/{trace_id}')
async def get_run(request: Request, trace_id: str):
    actor = request.state.principal.id
    delivery = track_delivery(request)
    try:
        async with run_lookup.authorized_status(request.state.login_token, actor, trace_id) as (result, scope):
            # Register before releasing the read locks. No transaction spans the ASGI send.
            delivery.chat = result['session_id'] or ''
            if scope and scope.member_id:
                delivery.grants = frozenset([scope.member_id])
        if scope:
            await delivery.confirm_membership(scope)
        if delivery.revoked:
            raise libraries.NotSignedIn
        if delivery.cleared:
            raise libraries.Unavailable
        if delivery.chat and any(d.clearing and d.owner == actor and d.chat == delivery.chat
                                 for d in request.state.deliveries):
            raise libraries.Conflict
        delivery.sending = True
        return result
    except libraries.NotSignedIn:
        raise HTTPException(401, 'authentication_required') from None
    except libraries.Unavailable:
        raise HTTPException(404, 'resource_unavailable') from None
    except libraries.Conflict:
        raise HTTPException(409, 'conversation_busy') from None
    except Exception as exc:
        logger.error('Run lookup failed: %s', type(exc).__name__)
        raise HTTPException(503, 'run_lookup_unavailable') from None
