"""
FastAPI主应用
六边形架构 - Web适配层入口点
"""

import asyncio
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
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from backend.cache import redis_client
from backend.db import session as db_session
from backend.settings import (
    CORS_ORIGINS, BACKEND_HOST, BACKEND_PORT,
    DATABASE_URL, RATE_LIMIT_PER_MINUTE,
)
from backend.rate_limit import RateLimitMiddleware
from backend.env_validation import validate_env, get_env_info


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
        if db_ok:
            stack.push_async_callback(ingest_service.stop)
            await ingest_service.start()

        print("DeepBlue Intelligence API starting...")
        print(f"  Docs:   http://localhost:{BACKEND_PORT}/docs")
        print(f"  LLM:    {get_env_info()['llm_provider']}")
        print(f"  Rate Limit: {RATE_LIMIT_PER_MINUTE} requests/minute per IP")
        db_status = "ok" if db_ok else "not ready; check migrations and restart"
        print(f"  DB:     {DATABASE_URL.split('://')[0]} {db_status}")
        print(f"  Redis:  {'ok' if redis_ok else 'degraded'}")
        app.state.probe_lock = asyncio.Lock()
        app.state.worker_started = app.state.ready = db_ok
        try:
            yield
        finally:
            app.state.worker_started = app.state.ready = False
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

# CORS中间件（必须在速率限制之前）
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class _RequestGate(RateLimitMiddleware):
    async def dispatch(self, request: Request, call_next):
        if request.url.path in {"/live", "/health"}:
            return await call_next(request)
        if not getattr(request.app.state, "ready", False):
            return JSONResponse({"detail": "Service not ready"}, status_code=503)
        return await super().dispatch(request, call_next)


app.add_middleware(_RequestGate, requests_per_minute=RATE_LIMIT_PER_MINUTE)

# 注册路由
from backend.api import routes, sse, upload
from backend.schemas import ErrorResponse, ErrorDetail

app.include_router(routes.router, prefix="/api/v1", tags=["REST API"])
app.include_router(sse.router, prefix="/api/v1", tags=["SSE Stream"])
app.include_router(upload.router, prefix="/api/v1", tags=["Documents"])


# ==================== 全局异常处理 ====================

@app.exception_handler(Exception)
async def global_exception_handler(request, exc: Exception):
    """全局异常处理器 - 统一错误响应格式"""
    error_response = ErrorResponse(
        error=ErrorDetail(
            message=str(exc),
            type=type(exc).__name__,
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
        ready = state.ready = db_ok and state.worker_started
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
