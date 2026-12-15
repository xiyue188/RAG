"""Authenticated library endpoints. The account comes exclusively from IdentityGate."""
from contextlib import asynccontextmanager
import json
import logging
from typing import Literal

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field

from backend.api.access import interrupt_member, track_delivery
from backend.services import libraries as service

logger = logging.getLogger(__name__)
router = APIRouter(prefix='/libraries', tags=['Libraries'])


class NewLibrary(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=80, pattern=r'^[^\x00-\x1f\x7f]+$')


class _MemberWrite(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, str_strip_whitespace=True)
    username: str = Field(pattern=r'^[a-zA-Z0-9._-]{3,64}$')
    role: Literal['viewer', 'editor']


class AddMember(_MemberWrite):
    account_id: str = Field(min_length=1, repr=False)


class ChangeRole(_MemberWrite):
    member_id: str = Field(min_length=36, max_length=36)


def _unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError('duplicate field')
    return fields


class _MemberRoute(APIRoute):
    def get_route_handler(self):
        handle = super().get_route_handler()

        async def validated(request: Request):
            # FastAPI's JSON decoder would silently retain only the last value.
            try:
                json.loads(await request.body(), object_pairs_hook=_unique_fields)
            except (ValueError, RecursionError):
                raise HTTPException(422, 'invalid_request') from None
            try:
                return await handle(request)
            except RequestValidationError:
                # The default 422 can echo the entire body, including the account ID.
                raise HTTPException(422, 'invalid_request') from None

        return validated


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


async def set_member(request: Request, kb_id: str, body: AddMember | ChangeRole):
    check_add = request.state.delivery.check_add if isinstance(body, AddMember) else None
    async with _operation(request) as (sql, actor):
        saved = await service.set_member(sql, actor, kb_id, check_add=check_add, **body.model_dump())
        if isinstance(body, ChangeRole) and body.role == 'viewer':
            interrupt_member(request, body.member_id)
    return saved


router.add_api_route('/{kb_id}/members', set_member, methods=['PUT'], route_class_override=_MemberRoute)


@router.delete('/{kb_id}/members/{member_id}', status_code=204)
async def remove_member(request: Request, kb_id: str, member_id: str):
    removal = track_delivery(request)
    try:
        async with _operation(request) as (sql, actor):
            await service.remove_member(sql, actor, kb_id, member_id)
            interrupt_member(request, member_id, removed_from=kb_id)
    finally:
        removal.removing_path = None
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
