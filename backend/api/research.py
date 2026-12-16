"""Private, asynchronous research runs. No public tool execution endpoint."""
import asyncio
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.api.access import track_delivery
from backend.api.libraries import _operation
from backend.services import libraries, research

router = APIRouter(prefix='/research', tags=['Research'])
Identifier = Annotated[str, Field(min_length=1, max_length=36, pattern=r'^[^\s\x00]+$')]


class StartResearch(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, str_strip_whitespace=True)
    goal: str = Field(min_length=1, max_length=1000, pattern=r'^[^\x00]+$')
    mode: Literal['smart', 'strict'] = 'strict'
    strategy: Literal['direct', 'fixed', 'adaptive'] = 'adaptive'
    kb_id: Identifier | None = None
    document_ids: list[Identifier] | None = Field(default=None, max_length=500)
    parent_trace_id: Identifier | None = None

    @field_validator('document_ids')
    @classmethod
    def selection(cls, ids):
        if ids is None or len(set(ids)) != len(ids):
            raise ValueError('invalid selection')
        return ids

    @model_validator(mode='after')
    def source(self):
        if not self.kb_id and not self.parent_trace_id:
            raise ValueError('research requires a library or a parent run')
        return self


async def _deliver(request, delivery, scopes):
    # Do not hold SQL locks while sending. Recheck once after the last result read.
    async with _operation(request) as (sql, actor):
        for scope in scopes:
            await scope.recheck(sql, actor)
    if delivery.revoked:
        raise HTTPException(401, 'authentication_required')
    if delivery.membership_changed:
        raise HTTPException(404, 'resource_unavailable')
    delivery.sending = True


@router.post('', status_code=202)
async def create(request: Request, body: StartResearch):
    delivery = track_delivery(request)
    trace = None
    try:
        async with _operation(request) as (sql, actor):
            trace, scope = await research.register(sql, actor, **body.model_dump())
            if scope.member_id:
                delivery.grants = frozenset([scope.member_id])
        request.app.state.research.start(request.state.login_token, actor, trace, scope, body.goal, body.strategy)
    except (Exception, asyncio.CancelledError):
        if trace:
            await asyncio.shield(research.abandon(actor, trace))
        raise
    await _deliver(request, delivery, [scope])
    return {'trace_id': trace, 'status': 'running'}


@router.get('')
async def recent(request: Request, before: Identifier | None = None, limit: int = Query(20, ge=1, le=50)):
    delivery = track_delivery(request)
    async with _operation(request) as (sql, actor):
        result, scopes = await research.recent(sql, actor, before, limit)
        delivery.grants = frozenset(s.member_id for s in scopes if s.member_id)
    await _deliver(request, delivery, scopes)
    return result


async def _read(request, trace_id, *, cancel):
    if '\x00' in trace_id or len(trace_id) > 36:
        raise HTTPException(404, 'resource_unavailable')
    delivery = track_delivery(request)
    async with _operation(request) as (sql, actor):
        result, scope = await research.detail(sql, actor, trace_id, cancel=cancel)
        if scope.member_id:
            delivery.grants = frozenset([scope.member_id])
    if cancel and result['status'] == 'cancelled':
        request.app.state.research.cancel(trace_id)
    await _deliver(request, delivery, [scope])
    return result


@router.get('/{trace_id}')
async def read(request: Request, trace_id: str):
    return await _read(request, trace_id, cancel=False)


@router.post('/{trace_id}/cancel')
async def cancel(request: Request, trace_id: str):
    return await _read(request, trace_id, cancel=True)
