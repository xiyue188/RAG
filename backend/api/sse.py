"""
SSE (Server-Sent Events) 流式接口
"""

import json
import logging
from contextlib import aclosing

from anyio import CancelScope
from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from backend.schemas import AnswerMetadata, CitationInfo, QueryRequest
from backend.services import chat_service as service
# 用标准库 logging：协议层不 import rag（见 tests/test_architecture.py）
logger = logging.getLogger(__name__)
router = APIRouter()

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


def get_chat_service():
    """在请求时取单例，保留路由与服务模块两处的替换入口。"""
    return service.get_chat_service()


# 只公开协议中的进度信息，内部事件、提示词和诊断字段不随流转发。
_PROGRESS_FIELDS = {
    "connected": ("session_id",),
    "resolved": ("original", "resolved"),
    "query_rewritten": ("original", "rewritten"),
    "retrieval_status": ("status",),
    "multi_query_start": ("original",),
    "multi_query_done": ("original", "variants", "count"),
    "hybrid_search_start": ("method", "fusion", "rrf_k"),
    "bm25_indexing": ("doc_count",),
    "bm25_indexed": ("doc_count",),
    "rerank_start": ("model", "candidates"),
    "rerank_done": ("candidates", "top_k"),
    "retrieval_results": ("total", "method"),
    "retrieval_done": ("num_documents",),
    "generation_start": ("num_docs",),
}
_RESULT_FIELDS = (
    "rank", "file", "category", "relevance", "relevance_basis", "retrieved_by",
    "cosine_distance", "rrf_score",
)


def _failure():
    return {"type": "error", "data": {
        "code": "chat_unconfirmed", "message": "未能确认回答完成，请查看会话历史后再试",
    }}


async def checked_chat_events(stream):
    """HTTP 与两种 SSE 共用。正文即时转发，成功终态须等正常 EOF 和关闭。"""
    terminal = None
    has_text = False
    try:
        async for event in stream:
            if terminal is not None:
                raise ValueError("event after done")
            kind, data = event["type"], event["data"]
            if kind == "done":
                if not has_text or data.get("success") is not True:
                    raise ValueError("unconfirmed answer")
                metadata = AnswerMetadata.model_validate(data)
                terminal = {"type": "done", "data": {"success": True, **metadata.model_dump()}}
                continue
            if kind == "error":
                # 旧协议没有 code，message 可能是原始异常，不能外发。
                code, message = data.get("code"), data.get("message")
                if isinstance(code, str) and code.strip() and isinstance(message, str) and message.strip():
                    terminal = {"type": "error", "data": {"code": code, "message": message}}
                break
            if kind == "answer_chunk":
                text = data["content"]
                if not isinstance(text, str):
                    raise ValueError("invalid answer chunk")
                has_text = has_text or bool(text.strip())
                public = {"content": text}
            elif kind == "citations":
                public = {"citations": [CitationInfo.model_validate(c).model_dump()
                                        for c in data["citations"]]}
            elif kind in _PROGRESS_FIELDS:
                public = {key: data[key] for key in _PROGRESS_FIELDS[kind] if key in data}
                if kind == "retrieval_results":
                    public["results"] = [
                        {key: row[key] for key in _RESULT_FIELDS if key in row}
                        for row in data["results"]
                    ]
            else:
                continue
            yield {"type": kind, "data": public}
    except Exception as exc:
        logger.warning("对话流异常: %s", type(exc).__name__)
        terminal = None
    finally:
        # 清理失败不能覆盖 GeneratorExit 或取消，否则会向已关闭的流补发错误帧。
        try:
            with CancelScope(shield=True):
                await stream.aclose()
        except Exception as exc:
            logger.warning("关闭对话流失败: %s", type(exc).__name__)
            terminal = None
    yield terminal if terminal is not None else _failure()


class _ChatResponse(StreamingResponse):
    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            # 断开也可能发生在 ASGI send，此时生成器仍停在 yield。
            with CancelScope(shield=True):
                await self.body_iterator.aclose()


async def _sse_event_generator(
    question: str,
    session_id: str = None,
    use_retrieval: bool = True,
    enable_multi_query: bool = True,
    enable_rerank: bool = False,
    enable_hybrid: bool = True,
    enable_citation: bool = True
):
    """SSE事件生成器（POST/GET共用）"""
    try:
        chat_service = get_chat_service()

        session_id = chat_service.ensure_session_id(session_id)
        stream = chat_service.answer_stream(
            session_id=session_id,
            question=question,
            use_retrieval=use_retrieval,
            enable_multi_query=enable_multi_query,
            enable_rerank=enable_rerank,
            enable_hybrid=enable_hybrid,
            enable_citation=enable_citation
        )
        async with aclosing(checked_chat_events(stream)) as events:
            async for event in events:
                yield f"data: {json.dumps(event, ensure_ascii=False, allow_nan=False)}\n\n"
    except Exception as exc:
        logger.error("对话流发送失败: %s", type(exc).__name__)
        yield f"data: {json.dumps(_failure(), ensure_ascii=False)}\n\n"


@router.post("/chat/stream")
async def chat_stream_post(request: QueryRequest):
    """
    SSE流式对话接口（POST版本）

    适合前端使用 fetch + ReadableStream 调用。
    session_id 从请求体中读取（前端通过 JSON body 传递）。
    """
    return _ChatResponse(
        _sse_event_generator(**request.model_dump()),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )


@router.get("/chat/stream-get")
async def chat_stream_get(
    question: str,
    session_id: str = None,
    use_retrieval: bool = True,
    enable_multi_query: bool = True,
    enable_rerank: bool = False,
    enable_hybrid: bool = True,
    enable_citation: bool = True
):
    """
    SSE流式对话接口（GET版本）

    适合前端 EventSource API（只支持GET请求）。

    使用方法:
    ```javascript
    const url = '/api/v1/chat/stream-get?' + new URLSearchParams({
        question: '什么是宠物政策？',
        session_id: 'test123',
        use_retrieval: 'true',
        enable_citation: 'true'
    });
    const eventSource = new EventSource(url);
    eventSource.onmessage = (event) => {
        const data = JSON.parse(event.data);
        if (data.type === 'answer_chunk') {
            document.getElementById('answer').innerText += data.data.content;
        } else if (data.type === 'done' || data.type === 'error') {
            eventSource.close();
        }
    };
    ```
    """
    return _ChatResponse(
        _sse_event_generator(
            question=question,
            session_id=session_id,
            use_retrieval=use_retrieval,
            enable_multi_query=enable_multi_query,
            enable_rerank=enable_rerank,
            enable_hybrid=enable_hybrid,
            enable_citation=enable_citation
        ),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )
