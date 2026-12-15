"""Authenticated library endpoints. The account comes exclusively from IdentityGate."""
from contextlib import asynccontextmanager
import logging
from typing import Literal

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from backend.api.access import interrupt_member, track_delivery
from backend.services import libraries as service

logger = logging.getLogger(__name__)
router = APIRouter(prefix='/libraries', tags=['Libraries'])


class NewLibrary(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=80, pattern=r'^[^\x00-\x1f\x7f]+$')


class Member(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    username: str = Field(pattern=r'^[a-zA-Z0-9._-]{3,64}$')
    role: Literal['viewer', 'editor']
    member_id: str | None = Field(default=None, min_length=36, max_length=36)


@asynccontextmanager
async def _operation(request):
    actor = request.state.principal.id
    try:
        async with service.operation(request.state.login_token, actor) as sql:
            yield sql, actor
    except HTTPException:
        raise
    except service.NotSignedIn:
        raise HTTPException(401, 'authentication_required') from None
    except service.Unavailable:
        raise HTTPException(404, 'resource_unavailable') from None
    except service.Forbidden:
        raise HTTPException(403, 'owner_required') from None
    except service.Conflict:
        raise HTTPException(409, 'membership_conflict') from None
    except Exception as exc:
        logger.error('Library operation failed: %s', type(exc).__name__)
        raise HTTPException(503, 'library_unavailable') from None


@router.get('')
async def list_libraries(request: Request):
    async with _operation(request) as (sql, actor):
        entries, grants = await service.list_libraries(sql, actor)
        track_delivery(request, grants=grants).sending = True
        return {'libraries': entries}


@router.post('', status_code=201)
async def create_library(request: Request, body: NewLibrary):
    async with _operation(request) as (sql, actor):
        return await service.create(sql, actor, body.name)


@router.get('/{kb_id}/members')
async def members(request: Request, kb_id: str):
    async with _operation(request) as (sql, actor):
        return {'members': await service.members(sql, actor, kb_id)}


@router.put('/{kb_id}/members')
async def set_member(request: Request, kb_id: str, body: Member):
    async with _operation(request) as (sql, actor):
        saved = await service.set_member(sql, actor, kb_id, **body.model_dump())
        if body.member_id and body.role == 'viewer':
            interrupt_member(request, body.member_id)
        return saved


@router.delete('/{kb_id}/members/{member_id}', status_code=204)
async def remove_member(request: Request, kb_id: str, member_id: str):
    async with _operation(request) as (sql, actor):
        await service.remove_member(sql, actor, kb_id, member_id)
        interrupt_member(request, member_id)
    return Response(status_code=204)


@router.get('/{kb_id}/documents')
async def documents(request: Request, kb_id: str):
    async with _operation(request) as (sql, actor):
        grant = await service.authorize(sql, actor, kb_id)
        entries = await service.published(sql, grant)
        if grant.member_id:
            track_delivery(request, grants=frozenset([grant.member_id])).sending = True
            return {'documents': entries, 'member_id': grant.member_id}
        return {'documents': entries}
