"""REST API 路由（非流式）

**这一层只做协议的事**：解析请求参数、调用 service、组装响应。
不碰 ChromaDB、不做数据变换、不 import `rag` —— 文档的列举/分组/删除
都在 `services/document_service.py`。

判据是"换成 CLI 还需不需要这段代码"：按文件分组 chunk 不需要 HTTP，
所以它不属于这里。`tests/test_architecture.py` 会检查
`backend/api/` 不得 import `rag`。
"""

import logging
from contextlib import aclosing

from fastapi import APIRouter, HTTPException, Request
from backend.api.access import chat_options, track_delivery
from backend.db.session import session_scope
from backend.schemas import (
    QueryRequest, QueryResponse, DocumentListResponse,
    DocumentInfo, ChunkInfo, ThresholdConfig,
)
from backend.api.sse import checked_chat_events, get_chat_service
from backend.services.chat_service import AccessRevoked, ConversationBusy, IdentityUnavailable, OwnershipError
from backend.services.document_service import get_document_service
from backend.services import libraries
from backend.services.session_listing import InvalidCursor, list_sessions

# 用标准库 logging 而非 rag.logger：协议层不 import rag。
# 日志格式由 rag.logger 在应用启动时统一配置到 root logger，
# 这里拿到的 logger 会继承那份配置。
logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/config/thresholds", response_model=ThresholdConfig,
            summary="获取相关性阈值")
async def get_thresholds():
    """相关性阈值，供前端配色与分档使用。

    **为什么要有这个端点**：阈值是领域规则的参数，只能有一份。此前前端
    两个组件各自硬编码了一份且值不同（`50` 与 `0.75`），而后端实际用的是
    第三个值 —— 同一个 relevance 在仪表盘显示"足以支撑回答"、在引用卡片
    显示警告色，后端却判定不可答。跨进程的常量副本没有编译器会管，
    只能运行时下发。

    由入口统一校验身份。前端每次启动只取一次。
    """
    from config import ANSWERABLE_MIN_RELEVANCE, RETRIEVAL_MIN_RELEVANCE

    return ThresholdConfig(
        retrieval_min=RETRIEVAL_MIN_RELEVANCE,
        answerable_min=ANSWERABLE_MIN_RELEVANCE,
    )


@router.post("/chat/message", response_model=QueryResponse,
             response_model_exclude_none=True, summary="发送对话消息（非流式）")
async def send_message(request: QueryRequest, http: Request):
    """仅返回与 SSE 同样确认过的、已提交的完整回答。"""
    access = await chat_options(http, request.session_id, retrieval=request.use_retrieval,
                                kb_id=request.kb_id, document_ids=request.document_ids)
    failure_headers = None
    try:
        chat_service = get_chat_service()
        session_id = chat_service.ensure_session_id(request.session_id)
        resolved_question = None
        answer_chunks = []
        citations = []
        error = None
        chat_args = request.model_dump(exclude={"session_id", "kb_id", "document_ids"})
        # smart 是旧客户端的兼容默认值，不把新字段强塞给未升级的适配器；
        # strict 则必须显式传入，不能静默退回智能补充。
        if chat_args.get("source_policy") == "smart":
            chat_args.pop("source_policy")
        stream = chat_service.answer_stream(session_id=session_id, **chat_args, **access)
        async with aclosing(checked_chat_events(stream, session_id=session_id, access=access)) as events:
            async for event in events:
                kind, data = event["type"], event["data"]
                if kind in ("connected", "error") and "trace_id" in data:
                    failure_headers = {"X-Trace-Id": data["trace_id"]}
                if kind == "resolved":
                    resolved_question = data["resolved"]
                elif kind == "answer_chunk":
                    answer_chunks.append(data["content"])
                elif kind == "citations":
                    citations = data["citations"]
                elif kind == "done":
                    return QueryResponse(
                        session_id=session_id, question=request.question,
                        resolved_question=resolved_question, answer="".join(answer_chunks),
                        citations=citations, metadata=data,
                    )
                elif kind == "error":
                    error = data
                    break
    except Exception as exc:
        logger.error("对话请求失败: %s", type(exc).__name__)
        raise HTTPException(500, "对话请求失败，请稍后重试", headers=failure_headers) from None
    code = error.get('code') if error else None
    if code in ('library_access_revoked', 'conversation_unavailable'):
        raise HTTPException(404, code, headers=failure_headers)
    if code == 'access_revoked':
        raise HTTPException(401, 'authentication_required', headers=failure_headers)
    if code == 'identity_unavailable':
        raise HTTPException(503, 'identity_unavailable', headers=failure_headers)
    raise HTTPException(502, detail=error, headers=failure_headers)


def _history_scope(library: libraries.LibraryScope | None) -> dict:
    if library is None:
        return {'scope': None, 'scope_versions': None, 'scope_member_id': None}
    versions = library.snapshot()['versions']
    scope = {'kb_id': library.kb_id}
    if not library.all_documents:
        scope['document_ids'] = list(versions)
    return {'scope': scope, 'scope_versions': versions, 'scope_member_id': library.member_id}


@router.get("/chat/history/{session_id}", summary="获取会话历史")
async def get_history(session_id: str, http: Request, include_scope: bool = False):
    access = await chat_options(http, session_id)
    try:
        chat_service = get_chat_service()
        history = await chat_service.get_session_history(session_id, **access)
        result = {"session_id": session_id, "history": history}
        if access:
            checked = await chat_options(http, session_id, recheck=True)
            if include_scope:
                result.update(_history_scope(checked['library_scope']))
        return result
    except HTTPException:
        raise
    except (OwnershipError, libraries.Unavailable):
        raise HTTPException(404, "conversation_unavailable") from None
    except Exception as exc:
        logger.error("读取会话历史失败: %s", type(exc).__name__)
        raise HTTPException(status_code=500, detail="读取会话历史失败，请稍后重试") from None


@router.get("/chat/sessions", summary="获取会话列表")
async def list_chat_sessions(request: Request, limit: int = 20, cursor: str | None = None):
    """List the current account's sessions without exposing message contents."""
    delivery = track_delivery(request, listing=True)

    def register_scope(session_id, scope):
        delivery.chats.add(session_id)
        if scope.member_id:
            delivery.grants = frozenset(delivery.grants | {scope.member_id})

    try:
        result = await list_sessions(request.state.principal.id, limit=limit, cursor=cursor,
                                     on_scope=register_scope)
        sessions = result["sessions"]
        session_ids = {item["session_id"] for item in sessions}
        delivery.chats.update(session_ids)
        delivery.grants = frozenset(delivery.grants | set(result.pop("_delivery_grants", [])))
        scopes = result.pop("_delivery_scopes", {})
        if delivery.revoked:
            raise HTTPException(401, "authentication_required")
        if delivery.cleared or delivery.membership_changed:
            raise HTTPException(409, "conversation_busy")
        if any(item.clearing and item.owner == request.state.principal.id
               and any(item.covers_chat(session_id) for session_id in session_ids)
               for item in request.state.deliveries if item is not delivery):
            raise HTTPException(409, "conversation_busy")

        unavailable = set()
        async with session_scope() as sql:
            for session_id, scope in scopes.items():
                try:
                    await scope.recheck(sql, request.state.principal.id)
                except libraries.Unavailable:
                    unavailable.add(session_id)

        if delivery.revoked:
            raise HTTPException(401, "authentication_required")
        if delivery.cleared or delivery.membership_changed:
            raise HTTPException(409, "conversation_busy")
        if unavailable:
            result["sessions"] = [item for item in sessions if item["session_id"] not in unavailable]
            delivery.chats.difference_update(unavailable)
        delivery.sending = True
        return result
    except HTTPException:
        raise
    except (InvalidCursor, ValueError):
        raise HTTPException(422, "invalid_session_list") from None
    except Exception as exc:
        logger.error("读取会话列表失败: %s", type(exc).__name__)
        raise HTTPException(status_code=500, detail="读取会话列表失败，请稍后重试") from None


@router.delete("/chat/session/{session_id}", summary="清空会话")
async def clear_session(session_id: str, http: Request):
    access = await chat_options(http, session_id, clear=True)
    try:
        chat_service = get_chat_service()
        success = await chat_service.clear_session(session_id, **access)
    except AccessRevoked:
        raise HTTPException(401, 'authentication_required') from None
    except IdentityUnavailable:
        raise HTTPException(503, 'identity_unavailable') from None
    except ConversationBusy:
        raise HTTPException(409, 'conversation_busy') from None
    except (OwnershipError, libraries.Unavailable):
        raise HTTPException(404, "conversation_unavailable") from None
    except Exception as exc:
        logger.error("清空会话失败: %s", type(exc).__name__)
        raise HTTPException(status_code=500, detail="清空会话失败，请稍后重试") from None
    if not success:
        raise HTTPException(status_code=404, detail="会话不存在")
    return {"message": "会话已清空", "session_id": session_id}


# ==================== 文档 ====================
#
# 这四个端点原先直接持有 VectorDB、调 ChromaDB、并内联了两段
# "按文件分组 chunk" 的逻辑（共约 60 行）。问题有三：
#   1. 分组逻辑换成 CLI 一字不变，是应用逻辑不是 HTTP 逻辑
#   2. 每个请求新建一次 VectorDB()，重复初始化客户端
#   3. ChromaDB 的 Python 客户端是同步的，直接在 async def 里调
#      会占住事件循环，其中列举文档那条还会拉全库正文
# 现在全部收敛到 services/document_service.py，并 offload 到线程池。


@router.get("/documents", response_model=DocumentListResponse, summary="获取文档列表")
async def list_documents(include_chunks: bool = False):
    """获取文档列表。

    `include_chunks=True` 会拉全库正文，代价随语料线性增长，
    默认关闭 —— 前端按需再调 `/documents/{file}/chunks`。
    """
    try:
        documents = await get_document_service().list_documents(include_chunks)
        return DocumentListResponse(
            documents=[DocumentInfo(**d) for d in documents],
            total=len(documents),
        )
    except Exception as e:
        logger.error(f"获取文档列表错误: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/documents/{file_name:path}/chunks", response_model=list[ChunkInfo],
            summary="获取文档切片")
async def get_document_chunks(file_name: str, expected_version: str | None = None):
    """按需获取指定文档的切片内容。"""
    try:
        chunks = await get_document_service().get_chunks(file_name, expected_version)
        return [ChunkInfo(**c) for c in chunks]
    except ValueError as e:
        raise HTTPException(status_code=409, detail="请刷新后核对文档版本") from e
    except Exception as e:
        logger.error(f"获取文档切片错误: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/documents/{file_name:path}", summary="删除指定文档")
async def delete_document(file_name: str, expected_version: str):
    """退役指定版本，历史证据保留。

    service 返回删除数量而非抛异常，**404 在这里判** ——
    HTTP 状态码是协议层的事，service 抛 HTTPException 会让
    CLI 调用方也得去 catch 一个 HTTP 异常。
    """
    try:
        deleted = await get_document_service().delete_document(file_name, expected_version)
        if deleted == 0:
            raise HTTPException(status_code=404, detail=f"文档 '{file_name}' 不存在")
        return {
            "message": "文档已删除",
            "file": file_name,
            "chunks_deleted": deleted,
        }
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    except Exception as e:
        logger.error(f"删除文档错误: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/stats", summary="获取系统统计")
async def get_stats():
    try:
        stats = await get_document_service().stats()
        return {
            **stats,
            "active_sessions": await get_chat_service().count_active_sessions(),
        }
    except Exception as e:
        logger.error(f"获取统计错误: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
