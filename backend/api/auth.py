"""Browser identity endpoints with an explicit deployment origin."""
from __future__ import annotations

import logging

from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from backend.services import identity

logger = logging.getLogger(__name__)
_NO_STORE = {"Cache-Control": "no-store"}


class _Credentials(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128, repr=False)


async def _credentials(request: Request) -> _Credentials | None:
    # Bound the body before decoding. FastAPI's default validation error echoes inputs.
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
        return None
    body = bytearray()
    async for part in request.stream():
        if len(body) + len(part) > 4096:
            return None
        body.extend(part)
    try:
        return _Credentials.model_validate_json(body)
    except ValidationError:
        return None


def _error(status: int, code: str) -> JSONResponse:
    return JSONResponse({"detail": code}, status_code=status, headers=_NO_STORE)


def _failure(exc: Exception) -> JSONResponse:
    logger.error("Identity operation failed: %s", type(exc).__name__)
    return _error(503, "identity_unavailable")


def _profile(user: identity.Principal) -> JSONResponse:
    return JSONResponse({"id": user.id, "username": user.username, "role": user.role}, headers=_NO_STORE)


def cookie_name(origin: str) -> str:
    return "__Host-dbb" if origin.startswith("https://") else "dbb_local"


def auth_router(origin: str, *, allow_local_http: bool = False) -> APIRouter:
    """Bind a single trusted browser origin supplied by the deployment, never the request."""
    origin = identity.browser_origin(origin, allow_local_http=allow_local_http)
    secure = origin.startswith('https://')
    cookie = cookie_name(origin)
    options = dict(path="/", secure=secure, httponly=True, samesite="strict")
    router = APIRouter(prefix="/auth")

    @router.post("/login")
    async def login(request: Request) -> Response:
        if request.headers.getlist("origin") != [origin]:
            return _error(403, "origin_denied")
        credentials = await _credentials(request)
        if credentials is None:
            return _error(422, "invalid_request")
        try:
            token = request.cookies.get(cookie)
            if token and await identity.current_user(token):
                return _error(409, "already_signed_in")
            result = await identity.login(credentials.username, credentials.password)
        except Exception as exc:
            return _failure(exc)
        if result is None:
            return _error(401, "invalid_credentials")
        user, token = result
        response = _profile(user)
        response.set_cookie(cookie, token, **options)
        return response

    @router.get("/me")
    async def me(request: Request) -> Response:
        try:
            state = await identity.session_status(request.cookies.get(cookie))
        except Exception as exc:
            return _failure(exc)
        if state is None:
            return _error(401, "authentication_required")
        user, remaining_ms = state
        response = _profile(user)
        response.headers['X-Session-Remaining-Ms'] = str(remaining_ms)
        return response

    @router.post("/logout", status_code=204)
    async def logout(request: Request) -> Response:
        if request.headers.getlist("origin") != [origin]:
            return _error(403, "origin_denied")
        try:
            token = request.cookies.get(cookie)
            expected = request.headers.getlist('x-workspace-user')
            if expected:
                actor = await identity.current_user(token, touch=False)
                if actor and expected != [actor.id]:
                    return _error(409, 'account_changed')
            await identity.logout(token)
        except Exception as exc:
            return _failure(exc)
        response = Response(status_code=204, headers=_NO_STORE)
        response.delete_cookie(cookie, **options)
        return response

    return router
