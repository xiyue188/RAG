"""
FastAPI主应用
六边形架构 - Web适配层入口点
"""

import asyncio
import logging
import sys
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    if sys.platform == "win32":
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8")

from fastapi import FastAPI, Request, Response, status
from fastapi.exception_handlers import http_exception_handler
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from config import AUTH_ORIGIN, AUTH_ALLOW_LOCAL_HTTP
from backend.cache import redis_client
from backend.services import identity
from backend.db import session as db_session
from backend.settings import (
    CORS_ORIGINS, BACKEND_HOST, BACKEND_PORT,
    DATABASE_URL, RATE_LIMIT_PER_MINUTE,
)
from backend.rate_limit import RateLimitMiddleware
from backend.env_validation import validate_env, get_env_info

logger = logging.getLogger(__name__)


async def _identity_ready() -> bool:
    """单机模式必须能确认数据库没有账号，探测失败时保持关闭。"""
    if AUTH_ORIGIN:
        return True
    try:
        return not await identity.has_accounts()
    except Exception as exc:
        logger.warning("账号就绪检查失败: %s", type(exc).__name__)
        return False


@asynccontextmanager
async def lifespan(app: FastAPI):
    """未迁移只开放探针。显式升级后重启，避免接收无人消费的任务。"""
    from backend.services import ingest_service

    validate_env()
    async with AsyncExitStack() as stack:
        stack.push_async_callback(db_session.dispose_engine)
        stack.push_async_callback(redis_client.close)
        db_ok = await db_session.readiness()
        redis_ok = await redis_client.ping()
        ready = db_ok and await _identity_ready()
        if ready:
            from backend.repositories import RunRepository
            async with db_session.session_scope() as sql:
                interrupted = await RunRepository(sql).interrupt_direct_chats()
            if interrupted:
                logger.warning('Interrupted direct chats on startup: %d', interrupted)
            stack.push_async_callback(ingest_service.stop)
            if AUTH_ORIGIN:
                from backend.repositories.research import ResearchRepository
                async with db_session.session_scope() as sql:
                    recovered = await ResearchRepository(sql).interrupt()
                if recovered:
                    logger.warning('Interrupted research on startup: %d', recovered)
                stack.push_async_callback(app.state.research.stop)
                await ingest_service.start(account=True)
            else:
                await ingest_service.start()

        print("DeepBlue Intelligence API starting...")
        print(f"  Docs:   http://localhost:{BACKEND_PORT}/docs")
        print(f"  LLM:    {get_env_info()['llm_provider']}")
        print(f"  Rate Limit: {RATE_LIMIT_PER_MINUTE} requests/minute per IP")
        db_status = "ok" if db_ok else "not ready; check migrations and restart"
        print(f"  DB:     {DATABASE_URL.split('://')[0]} {db_status}")
        if db_ok and not ready:
            logger.warning("无法确认单机模式可用，请检查账号存储和 AUTH_ORIGIN 后重启")
        print(f"  Redis:  {'ok' if redis_ok else 'degraded'}")
        app.state.probe_lock = asyncio.Lock()
        app.state.startup_ready = app.state.ready = ready
        try:
            yield
        finally:
            app.state.startup_ready = app.state.ready = False
            app.state.probe_lock = None
    print("DeepBlue Intelligence API stopped.")


app = FastAPI(
    title="DeepBlue Intelligence API",
    description=(
        "RAG交互系统后端API - 六边形架构适配层\n\n"
        f"速率限制：每IP每分钟 {RATE_LIMIT_PER_MINUTE} 次请求"
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

from backend.api.access import install_api

install_api(app, AUTH_ORIGIN, allow_local_http=AUTH_ALLOW_LOCAL_HTTP)

# CORS中间件（必须在速率限制之前）
app.add_middleware(
    CORSMiddleware,
    allow_origins=[AUTH_ORIGIN] if AUTH_ORIGIN else CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class _RequestGate(RateLimitMiddleware):
    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http' or scope['path'] in {'/live', '/health'}:
            return await self.app(scope, receive, send)
        if not getattr(scope['app'].state, 'ready', False):
            response = JSONResponse({'detail': 'Service not ready'}, status_code=503)
            return await response(scope, receive, send)
        return await super().__call__(scope, receive, send)


app.add_middleware(_RequestGate, requests_per_minute=RATE_LIMIT_PER_MINUTE)

from backend.schemas import ErrorResponse, ErrorDetail


# ==================== 全局异常处理 ====================

@app.exception_handler(Exception)
async def global_exception_handler(request, exc: Exception):
    """全局异常处理器 - 统一错误响应格式"""
    error_response = ErrorResponse(
        error=ErrorDetail(
            message="Service unavailable",
            type="internal_error",
            detail=None
        ),
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        path=str(request.url.path)
    )

    return JSONResponse(
        status_code=error_response.status_code,
        content=error_response.model_dump()
    )


@app.exception_handler(404)
async def not_found_handler(request, exc):
    """404 错误处理"""
    if exc.detail in ("conversation_unavailable", "resource_unavailable", "library_access_revoked"):
        return await http_exception_handler(request, exc)
    error_response = ErrorResponse(
        error=ErrorDetail(
            message="Resource not found",
            type="NotFoundError",
            detail=f"The requested path '{request.url.path}' does not exist"
        ),
        status_code=404,
        path=str(request.url.path)
    )

    return JSONResponse(
        status_code=404,
        content=error_response.model_dump()
    )


# ==================== 系统端点 ====================


@app.get("/", tags=["System"])
async def root():
    return {
        "service": "DeepBlue Intelligence RAG API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/live", tags=["System"])
async def live():
    return {"status": "alive"}


@app.get("/health", tags=["System"])
async def health_check(request: Request, response: Response):
    state = request.app.state
    lock = getattr(state, "probe_lock", None)
    if lock is None:
        return JSONResponse({"status": "not_ready"}, status_code=503)
    # 串行发布探针结果，避免较早的慢探针覆盖已发现的结构漂移。
    async with lock:
        db_ok = await db_session.readiness()
        ready = db_ok and state.startup_ready and await _identity_ready()
        state.ready = ready
    if not ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {
        "status": "healthy" if ready else "not_ready",
        "version": "1.0.0",
        "components": {
            "database": "ok" if db_ok else "unavailable",
            # Redis 不可用不影响正确性（限流放行、缓存穿透），
            # 因此这里是 degraded 而非 unavailable
            "redis": "ok" if await redis_client.ping() else "degraded",
        },
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "backend.main:app",
        host=BACKEND_HOST,
        port=BACKEND_PORT,
        reload=True,
        log_level="info"
    )
