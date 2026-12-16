"""
对话服务
六边形架构 - 适配器层，桥接rag/核心模块
"""

import asyncio
import time
import uuid
from collections import OrderedDict
from contextlib import aclosing
from dataclasses import dataclass, field
from functools import cached_property
from threading import Event, get_ident
from typing import Any, AsyncIterator, Dict, List, Optional, Protocol

from anyio import CancelScope
from sqlalchemy.ext.asyncio import AsyncSession
from config import SYSTEM_PROMPT_STRICT

from rag import Retriever, LLMClient, Embedder
from backend.repositories.sessions import OwnershipError
from backend.services import identity, libraries, retrieval_facts
from backend.services.document_service import get_vectordb
from backend.services.retrieval_snapshot import retrieval_snapshot
from rag.conversation import ConversationManager, ReferenceResolver
from rag.llm import select_context_results
from rag.citation import InlineCitations
from rag.evidence_location import (
    MAX_REPLAY_ANSWER_CHARS, MAX_REPLAY_CANDIDATES, MAX_REPLAY_OCCURRENCES,
    attach_sentence_spans, build_locator,
)
from rag.logger import get_logger
from rag.scoring import compute_relevance, has_relevance_signal

# 保留未改造适配器的旧 `answer_smart_stream` 契约；生产默认实现是该类型，
# 测试与第三方替身则走兼容分支，不强行传入新关键字参数。
_CoreLLMClient = LLMClient

logger = get_logger(__name__)

# 内存里保留的最大会话数。内存只是热缓存，真相在 messages 表 ——
# 被淘汰的会话下次访问时从库里回填，不丢上下文
from backend.settings import MAX_SESSIONS  # noqa: E402

# 回填时从库里取的消息条数，与 ConversationManager 的 max_turns 对齐
_HISTORY_TURNS = 20

# 保留单机调用方的字符串键，私有键与任何单机 ID 都不相等。
_CacheKey = str | tuple[str, str]


def _cache_key(session_id: str, owner_id: str | None) -> _CacheKey:
    return session_id if owner_id is None else (owner_id, session_id)


def _access_revoked() -> Dict:
    return {'type': 'error', 'data': {'code': 'access_revoked', 'message': '当前会话不可访问'}}


def library_revoked() -> Dict:
    return {'type': 'error', 'data': {'code': 'library_access_revoked', 'message': '来源已不可访问'}}


class LoginCheck(Protocol):
    async def __call__(
        self, transaction: AsyncSession | None = None, *, answer: tuple[str, str] | None = None,
    ) -> bool: ...


class AccessRevoked(PermissionError):
    """The login was revoked before the operation could be committed."""


class ConversationBusy(ValueError):
    """A response for this conversation is still in progress."""


class ConversationUnavailable(PermissionError):
    """A follow-up must not recreate a chat deleted during generation."""


class IdentityUnavailable(Exception):
    """身份服务故障与明确撤权需要不同的失败终态。"""


async def _check_login(check: LoginCheck | None, transaction: AsyncSession | None = None) -> None:
    if check is None:
        raise AccessRevoked
    try:
        allowed = await check(transaction)
    except libraries.Unavailable:
        raise
    except Exception as exc:
        raise IdentityUnavailable from exc
    if allowed is not True:
        raise AccessRevoked


@dataclass
class _Attempt:
    owner_id: str | None
    trace_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    run_id: int | None = None

    async def register(self, session_id, query, check, require_existing, library_scope):
        from backend.db.session import session_scope
        from backend.repositories import RunRepository

        ready = False
        try:
            async with session_scope() as db:
                if self.owner_id is not None:
                    await _check_login(check, db)
                repo = RunRepository(db)
                run = await repo.create(query, trace_id=self.trace_id, owner_id=self.owner_id,
                                        session_id=session_id if require_existing else None, route='direct')
                self.run_id = run.id
                if library_scope is not None:
                    await repo.add_step(run.id, seq=0, node='library_scope', owner_id=self.owner_id,
                                        state_snapshot=library_scope.snapshot())
                await repo.add_step(run.id, seq=1, node='direct_chat', owner_id=self.owner_id,
                                    state_snapshot={'follow_up': require_existing, 'library': library_scope is not None})
                ready = True
        except Exception:
            # 只有完整写入后提交回执丢失可按同号核对，不能重新登记或调用模型两次。
            if not ready:
                raise
            async with session_scope() as db:
                saved = await RunRepository(db).get_by_trace(self.trace_id, owner_id=self.owner_id)
                if not saved or saved.id != self.run_id or saved.status != 'running':
                    raise

    async def interrupt(self, stage: str, code: str, started: float, first: float | None) -> bool:
        if self.run_id is None:
            return False
        # ASGI 取消域和原生 Task.cancel() 各自生效。等短事务归还连接后再传递取消。
        with CancelScope(shield=True):
            write = asyncio.create_task(self._write_interruption(stage, code, started, first))
            cancelled = None
            while not write.done():
                try:
                    await asyncio.shield(write)
                except asyncio.CancelledError as exc:
                    cancelled = exc
            if cancelled is not None:
                raise cancelled
            return write.result()

    async def _write_interruption(self, stage: str, code: str, started: float, first: float | None) -> bool:
        from backend.db.session import session_scope
        from backend.repositories import RunRepository

        # 只重试同一条条件更新，绝不重新登记、检索或生成。
        for _ in range(2):
            try:
                async with session_scope() as db:
                    return await RunRepository(db).interrupt_attempt(
                        self.run_id, self.trace_id, owner_id=self.owner_id, stage=stage, code=code,
                        total_ms=int((time.monotonic() - started) * 1000),
                        first_token_ms=None if first is None else int((first - started) * 1000),
                    )
            except Exception as exc:
                logger.warning('Unconfirmed run %s at %s: %s', self.trace_id, stage, type(exc).__name__)
        return False


async def _persist_run_async(
    *,
    attempt: _Attempt,
    session_id: str,
    owner_id: str | None = None,
    still_authorized: LoginCheck | None = None,
    require_existing: bool = False,
    library_scope: libraries.LibraryScope | None = None,
    query: str,
    route: str,
    results: List[Dict],
    context_chunk_ids: List[str],
    selection_reason: str,
    score_basis: str,
    top_relevance: Optional[float],
    full_answer: str,
    citations: List[Dict],
    total_ms: int,
    first_token_ms: Optional[int],
    source: str = 'documents',
    source_policy: str = 'smart',
    retrieval: dict | None = None,
) -> str:
    """提交完整一轮后返回可回查的 trace_id；提交确认丢失时核对同一轮。"""
    from backend.db.session import session_scope
    from backend.repositories import EvidenceRepository, RunRepository, SessionRepository

    trace_id = attempt.trace_id
    if attempt.run_id is None or attempt.owner_id != owner_id:
        raise OwnershipError('Run unavailable')
    if (len(full_answer) > MAX_REPLAY_ANSWER_CHARS
            or max(len(results), len(context_chunk_ids), len(citations)) > MAX_REPLAY_CANDIDATES):
        raise ValueError('Answer exceeds replay limit')
    candidate_ids = [r.get('id') for r in results]
    cited_ids = [c.get('chunk_id') for c in citations]
    if any(not isinstance(chunk_id, str) or not chunk_id for chunk_id in candidate_ids):
        raise ValueError('Evidence candidate is missing a chunk id')
    if any(not isinstance(chunk_id, str) or not chunk_id for chunk_id in context_chunk_ids):
        raise ValueError('Selected context is missing a chunk id')
    if any(not isinstance(chunk_id, str) or not chunk_id for chunk_id in cited_ids):
        raise ValueError('Citation is missing a chunk id')
    candidate_id_set = set(candidate_ids)
    context_id_set = set(context_chunk_ids)
    if not context_id_set.issubset(candidate_id_set) or not set(cited_ids).issubset(context_id_set):
        raise ValueError('Context and citations must refer to retrieved candidates')
    citation_occurrences = []
    seen_offsets = set()
    answer_utf16 = full_answer.encode('utf-16-le', errors='surrogatepass')
    cited_number_by_chunk = {}
    cited_chunk_by_number = {}
    for citation in citations:
        chunk_id = citation['chunk_id']
        occurrences = citation.get('occurrences', [])
        if not isinstance(occurrences, list) or not occurrences:
            raise ValueError('Citation has no answer occurrence')
        if len(citation_occurrences) + len(occurrences) > MAX_REPLAY_OCCURRENCES:
            raise ValueError('Citation count exceeds replay limit')
        for occurrence in occurrences:
            if not isinstance(occurrence, dict):
                raise ValueError('Citation occurrence is invalid')
            number = occurrence.get('number')
            offset = occurrence.get('answer_offset')
            if (isinstance(number, bool) or not isinstance(number, int) or number < 1
                    or isinstance(offset, bool) or not isinstance(offset, int) or offset < 0
                    or chunk_id not in context_id_set or offset in seen_offsets):
                raise ValueError('Citation occurrence is invalid')
            if (number in cited_number_by_chunk and cited_number_by_chunk[number] != chunk_id
                    or chunk_id in cited_chunk_by_number and cited_chunk_by_number[chunk_id] != number):
                raise ValueError('Citation numbering is inconsistent')
            marker = f'[{number}]'.encode('utf-16-le')
            start = offset * 2
            if answer_utf16[start:start + len(marker)] != marker:
                raise ValueError('Citation offset does not point to its answer marker')
            seen_offsets.add(offset)
            cited_number_by_chunk[number] = chunk_id
            cited_chunk_by_number[chunk_id] = number
            normalized = {
                'number': number,
                'chunk_id': chunk_id,
                'answer_offset': offset,
            }
            sentence_fields = ('sentence_idx', 'start_utf16', 'end_utf16')
            if not all(field in occurrence for field in sentence_fields):
                raise ValueError('Citation sentence span is incomplete')
            sentence_idx, span_start, span_end = (occurrence[field] for field in sentence_fields)
            if (any(isinstance(value, bool) or not isinstance(value, int) or value < 0
                    for value in (sentence_idx, span_start, span_end))
                    or span_start > offset or span_end < offset + len(f'[{number}]'.encode('utf-16-le')) // 2
                    or span_end > len(answer_utf16) // 2):
                raise ValueError('Citation sentence span is invalid')
            normalized.update({field: occurrence[field] for field in sentence_fields})
            citation_occurrences.append(normalized)
    if set(cited_ids) != set(cited_chunk_by_number):
        raise ValueError('Cited evidence must have answer occurrences')
    derived_occurrences = attach_sentence_spans(full_answer, citation_occurrences)
    span_fields = ('sentence_idx', 'start_utf16', 'end_utf16')
    if (len(derived_occurrences) != len(citation_occurrences)
            or any(any(item[field] != derived[field] for field in span_fields)
                   for item, derived in zip(citation_occurrences, derived_occurrences))):
        raise ValueError('Citation sentence span does not match the answer')
    citation_occurrences.sort(key=lambda item: item['answer_offset'])
    scope = {} if owner_id is None else {'owner_id': owner_id}
    try:
        async with session_scope() as db:
            if owner_id is not None:
                await _check_login(still_authorized, db)
            session_repo = SessionRepository(db)
            run_repo = RunRepository(db)
            evidence_repo = EvidenceRepository(db)

            # 追问只能写入原会话，否则删除先提交时会把旧会话重新建回来。
            saved_scope = library_scope.snapshot() if library_scope else None
            if require_existing:
                parent = await session_repo.get_owned(session_id, for_update=True, **scope)
                if parent is None:
                    raise ConversationUnavailable
            else:
                meta = {'library_scope': saved_scope} if saved_scope else {}
                parent = await session_repo.get_or_create(session_id, meta=meta, **scope)
            if owner_id and parent.meta.get('library_scope') != saved_scope:
                raise ConversationUnavailable

            await run_repo.attach_answer(attempt.run_id, trace_id, session_id, route, **scope)

            # 3. 批量写证据。bulk_insert 要求 chunk_id 字段名，
            #    而检索层的结果用 'id'；在这里做一次字段映射，
            #    不改 EvidenceRepository 的接口契约。
            normed = [
                {
                    "chunk_id": r.get("id", ""),
                    "file": r.get("metadata", {}).get("file"),
                    "relevance": (
                        r.get("relevance")
                        if not isinstance(r.get("relevance"), bool)
                        and isinstance(r.get("relevance"), (int, float))
                        else compute_relevance(r) if has_relevance_signal(r) else None
                    ),
                    "retrieved_by": r.get("retrieved_by"),
                }
                for r in results
            ]
            decision = {
                **({'retrieval': retrieval} if retrieval is not None else {}),
                'selection_reason': selection_reason,
                'score_basis': score_basis,
                'top_relevance': top_relevance,
                'context_chunk_ids': list(context_chunk_ids),
                'source': source,
                'source_policy': source_policy,
            }
            if retrieval is not None and not retrieval_facts.valid_record(
                decision, [dict(item, rank=i) for i, item in enumerate(normed)],
                versions=library_scope.versions if library_scope else None,
            ):
                raise ValueError('Inconsistent retrieval snapshot')
            await evidence_repo.bulk_insert(attempt.run_id, normed)

            # 4. 把答案实际引用的 chunk 标记为 used_in_answer=True
            cited_ids = [c["chunk_id"] for c in citations if c.get("chunk_id")]
            if cited_ids:
                await evidence_repo.mark_used(attempt.run_id, cited_ids)

            await run_repo.add_step(
                attempt.run_id,
                seq=2,
                node='context_evidence',
                owner_id=owner_id,
                state_snapshot={
                    'schema_version': 1,
                    **decision,
                    'cited_chunk_ids': list(cited_ids),
                    'answer_offset_unit': 'utf16_code_unit',
                    'citation_occurrences': citation_occurrences,
                    'support_verification': 'not_performed',
                    'citations': [
                        {key: citation[key] for key in (
                            'number', 'chunk_id', 'doc_id', 'file', 'category',
                            'relevance', 'occurrences', 'locator'
                        ) if key in citation}
                        for citation in citations
                    ],
                },
            )

            # 5. 写用户消息与助手消息，顺带刷新 session.last_active_at
            await session_repo.append_message(
                session_id,
                role="user",
                content=query,
                **scope,
            )
            await session_repo.append_message(
                session_id,
                role="assistant",
                content=full_answer,
                run_id=attempt.run_id,
                **scope,
            )

            # 6. 收尾：把 run 标为 ok 并记录耗时
            finished = await run_repo.finish(
                attempt.run_id, trace_id=trace_id,
                status="ok",
                total_ms=total_ms,
                first_token_ms=first_token_ms,
                **scope,
            )
            if not finished:
                raise RuntimeError('Run was not finalized')
    except (AccessRevoked, ConversationUnavailable, OwnershipError, IdentityUnavailable, libraries.Unavailable):
        raise
    except Exception:
        async with session_scope() as check:
            saved = await RunRepository(check).get_by_trace(trace_id, **scope)
        if not saved or saved.status != 'ok' or saved.session_id != session_id:
            raise
    return trace_id


async def _load_history_async(
    session_id: str, limit: Optional[int], *, owner_id: str | None = None,
    library_scope: libraries.LibraryScope | None = None,
) -> List[Dict[str, Any]]:
    """查无消息与无法读取消息是两个不同结果。"""
    from sqlalchemy import select
    from backend.db.models import Run
    from backend.db.session import session_scope
    from backend.repositories import SessionRepository

    async with session_scope() as db:
        scope = {} if owner_id is None else {'owner_id': owner_id}
        if owner_id is not None:
            meta, original = await libraries.check_history(db, owner_id, session_id)
            if limit is not None and meta is not None and original != library_scope:
                raise ConversationUnavailable
        rows = await SessionRepository(db).history(session_id, limit=limit, **scope)
        run_ids = [m.run_id for m in rows if m.run_id is not None]
        traces = dict((await db.execute(select(Run.id, Run.trace_id).where(
            Run.owner_id == owner_id, Run.session_id == session_id, Run.id.in_(run_ids)))).all()) if run_ids else {}
        return [dict(role=m.role, content=m.content, timestamp=m.created_at.isoformat(),
                     metadata={'run_id': m.run_id, 'trace_id': traces[m.run_id]} if m.run_id in traces else {})
                for m in rows]


async def _sync_generator_to_async(sync_gen_factory) -> AsyncIterator:
    """一次只拉取一段。取消后不再消费，正在进行的 SDK 读取结束后关闭。"""
    stream = iter(sync_gen_factory())
    end = object()
    loop = asyncio.get_running_loop()
    pending = None

    def close():
        try:
            if hasattr(stream, 'close'):
                stream.close()
        except Exception as exc:
            logger.warning('Stream cleanup failed: %s', type(exc).__name__)

    def after_read(future):
        if not future.cancelled():
            future.exception()  # 消费迟到的 SDK 异常，不覆盖原取消信号。
        loop.run_in_executor(None, close)

    try:
        while True:
            pending = loop.run_in_executor(None, next, stream, end)
            item = await asyncio.shield(pending)
            pending = None
            if item is end:
                return
            yield item
    finally:
        # next() 正在另一线程执行时调用 generator.close() 会失败。
        if pending is not None:
            pending.add_done_callback(after_read)
        else:
            await asyncio.to_thread(close)


class _WorkerCheck:
    """Bridge a blocking SDK attempt to the request loop without sharing a SQL session."""

    def __init__(self, check):
        self.loop = asyncio.get_running_loop()
        self.thread = get_ident()
        self.closed = Event()
        self.check = check
        self.failure = None

    def __call__(self):
        if get_ident() == self.thread:
            raise RuntimeError('Attempt checks must run in a worker')
        if self.closed.is_set():
            raise AccessRevoked
        if self.failure is not None:
            raise self.failure
        try:
            asyncio.run_coroutine_threadsafe(self.check(), self.loop).result()
        except Exception as exc:
            # Optional query expansion can catch an exception. Never allow its fallback to continue.
            self.failure = exc
            raise
        if self.closed.is_set():
            raise AccessRevoked


class ChatService:
    """
    对话服务（单例模式）

    职责：
    1. 管理多个用户会话（基于SessionID）
    2. 桥接rag/核心模块（不含业务逻辑）
    3. 提供异步流式输出接口

    ## 会话的两份状态

    - **messages 表**：真相源。每次问答结束由 `_persist_run_async` 写入。
    - **`self.sessions`**：`ConversationManager` 的热缓存，指代消解与
      上下文拼接要用它。按 LRU 保留至多 `MAX_SESSIONS` 个，进程重启或被
      淘汰后，首次访问时从 messages 表回填。

    此前只有内存一份：重启即丢上下文，字典无上限，过期清理方法无人调用。
    """

    def __init__(self):
        logger.info("初始化ChatService...")
        self.sessions: OrderedDict[_CacheKey, ConversationManager] = OrderedDict()
        self.resolvers: Dict[_CacheKey, ReferenceResolver] = {}
        logger.info("ChatService初始化完成")

    @cached_property
    def _active_by_id(self) -> dict[str, str | None]:
        # 主键在所有归属范围内唯一，首次创建也按同一 ID 互斥。
        return {}

    def _busy(self, session_id: str, owner_id: str | None) -> bool:
        if session_id not in self._active_by_id:
            return False
        if self._active_by_id[session_id] != owner_id:
            raise OwnershipError('Session unavailable')
        return True

    @cached_property
    def llm(self) -> LLMClient:
        return LLMClient()

    @cached_property
    def retriever(self) -> Retriever:
        # 私人聊天和历史读取不打开单机资料库。
        return Retriever(get_vectordb(), Embedder(), self.llm)

    @staticmethod
    def ensure_session_id(session_id: Optional[str] = None) -> str:
        """没给就生成一个。不创建内存状态 —— 那由 answer_stream 异步完成，
        因为可能要从数据库回填，而回填是 I/O，不能在同步方法里做。"""
        return session_id or str(uuid.uuid4())

    async def _get_conversation(
        self, session_id: str, *, owner_id: str | None = None,
        library_scope: libraries.LibraryScope | None = None,
    ) -> ConversationManager:
        """冷读由 history 校验归属。热读也要在使用上下文前重新查库。"""
        from backend.db.session import get_sessionmaker
        from backend.repositories import SessionRepository

        key = _cache_key(session_id, owner_id)
        if key in self.sessions:
            async with get_sessionmaker()() as db:
                row = await SessionRepository(db).get_owned(session_id, owner_id=owner_id)
                if owner_id and row and row.meta.get('library_scope') != (library_scope.snapshot() if library_scope else None):
                    raise ConversationUnavailable
            conversation = self.sessions.get(key)
            if conversation is not None and (row is not None or not conversation.history):
                self.sessions.move_to_end(key)
                return conversation
            self.sessions.pop(key, None)
            self.resolvers.pop(key, None)

        scope = {} if owner_id is None else {'owner_id': owner_id}
        history = await _load_history_async(session_id, limit=_HISTORY_TURNS, library_scope=library_scope, **scope)
        loaded = ConversationManager(max_turns=_HISTORY_TURNS)
        for turn in history:
            if turn["role"] == "user":
                loaded.add_user_message(turn["content"])
            else:
                loaded.add_assistant_message(turn["content"])

        # await 期间同一会话的另一个请求可能已经回填并开始写入，
        # 用 setdefault 保留先到的那份，不覆盖
        conversation = self.sessions.setdefault(key, loaded)
        self.sessions.move_to_end(key)
        if conversation is loaded:
            self.resolvers[key] = ReferenceResolver(conversation)
        if history:
            logger.info(f"[{session_id}] 从数据库回填 {len(history)} 条历史消息")

        while len(self.sessions) > MAX_SESSIONS:
            evicted, _ = self.sessions.popitem(last=False)
            self.resolvers.pop(evicted, None)
        return conversation

    async def answer_stream(
        self,
        session_id: str,
        question: str,
        use_retrieval: bool = True,
        enable_multi_query: bool = True,
        enable_rerank: bool = False,
        enable_hybrid: bool = True,
        enable_citation: bool = True,
        *,
        owner_id: str | None = None,
        still_authorized: LoginCheck | None = None,
        require_existing: bool = False,
        library_scope: libraries.LibraryScope | None = None,
        source_policy: str = 'smart',
    ) -> AsyncIterator[Dict]:
        """
        每次回答仅在消息及证据提交后发送 done。失败以 error 结束，客户端取消不补发成功。
        """
        async def check_access() -> None:
            if owner_id is None:
                if library_scope is not None:
                    raise AccessRevoked
                return
            if use_retrieval != (library_scope is not None):
                raise AccessRevoked
            await _check_login(still_authorized)

        session_id = self.ensure_session_id(session_id)
        key = _cache_key(session_id, owner_id)
        scope = {} if owner_id is None else {'owner_id': owner_id}
        acquired = False
        _t0 = time.monotonic()
        _first_token_time = None
        citations = []
        stage = 'history'
        attempt = _Attempt(owner_id)
        registered = False
        settled = False
        settlement_requested = False

        async def failure(event):
            nonlocal settled, settlement_requested
            data = event['data']
            if not settlement_requested:
                settlement_requested = True
                settled = await attempt.interrupt(stage, data['code'], _t0, _first_token_time)
            if registered or settled:
                data['trace_id'] = attempt.trace_id
            return event

        worker_check = _WorkerCheck(check_access) if library_scope is not None else None
        try:
            await check_access()
            if self._busy(session_id, owner_id):
                yield {'type': 'error', 'data': {'code': 'busy', 'message': '当前会话仍在处理，请稍后再试'}}
                return
            self._active_by_id[session_id] = owner_id
            acquired = True
            conversation = await self._get_conversation(session_id, library_scope=library_scope, **scope)
            resolver = self.resolvers[key]
            if require_existing and not await identity.owns_chat(owner_id, session_id):
                raise ConversationUnavailable
            await check_access()
            stage = 'registration'
            await attempt.register(session_id, question, still_authorized, require_existing, library_scope)
            registered = True
            yield {'type': 'connected', 'data': {'session_id': session_id, 'trace_id': attempt.trace_id}}
            stage = 'retrieval'
            if library_scope:
                await check_access()
            # 1. 指代消解
            resolved_question = await asyncio.to_thread(resolver.resolve, question)
            await check_access()
            yield {
                "type": "resolved",
                "data": {"original": question, "resolved": resolved_question}
            }

            # 1.5 对话感知查询增强（实体注入，无需 LLM，快速可靠）
            # 策略：追问通常很短且模糊，从对话历史中提取实体拼接到查询前
            # 示例："能查到原因吗" → "船员头晕 能查到原因吗" → 检索命中正确文档
            retrieval_query = resolved_question
            if library_scope:
                await check_access()
            if use_retrieval and len(conversation.history) >= 2:
                q = resolved_question.strip()
                logger.info('查询增强：历史 %d 条，问题长度 %d', len(conversation.history), len(q))
                # 仅对短查询（≤20字）注入实体，长查询本身已有足够语义
                if len(q) <= 20:
                    entities = conversation.extract_entities()
                    if entities:
                        entity_prefix = " ".join(entities[:3])
                        retrieval_query = f"{entity_prefix} {q}"
                        yield {
                            "type": "query_rewritten",
                            "data": {"original": resolved_question, "rewritten": retrieval_query}
                        }
                    else:
                        # 实体提取失败时回退：直接拼接上一轮用户问题作为上下文
                        last_user_q = conversation.get_last_user_message()
                        if last_user_q and last_user_q.strip() != q:
                            retrieval_query = f"{last_user_q} {q}"
                            yield {
                                "type": "query_rewritten",
                                "data": {"original": resolved_question, "rewritten": retrieval_query}
                            }

            # 2. 检索阶段（如果不使用知识库则跳过）
            results = []
            retrieval = None
            if use_retrieval and (library_scope is None or library_scope.documents):
                # 2. 高级检索（带详细日志事件）
                if library_scope:
                    await check_access()
                yield {"type": "retrieval_status", "data": {"status": "searching"}}
                logger.info(f"[{session_id}] 已发送 retrieval_status 事件")

                # 2.1 多查询扩展开始（hybrid 和 multi_query 互斥，hybrid 优先）
                if enable_multi_query and not enable_hybrid:
                    if library_scope:
                        await check_access()
                    logger.info(f"[{session_id}] 准备发送 multi_query_start 事件")
                    yield {
                        "type": "multi_query_start",
                        "data": {"original": retrieval_query}
                    }
                    logger.info(f"[{session_id}] 已发送 multi_query_start 事件")

                await check_access()
                if library_scope is None:
                    scoped = await retrieval_snapshot(self.retriever)
                else:
                    original = await asyncio.to_thread(lambda: self.retriever)
                    await check_access()
                    scoped = await retrieval_snapshot(original, versions=library_scope.versions, check=worker_check)
                    await check_access()
                try:
                    advanced_result = await asyncio.to_thread(
                        scoped.retrieve_advanced,
                        retrieval_query,
                        enable_multi_query=enable_multi_query,
                        enable_rerank=enable_rerank,
                        enable_hybrid=enable_hybrid
                    )
                except Exception:
                    # BM25 wraps storage errors. Report a failed access check at its original boundary.
                    if worker_check is not None and worker_check.failure is not None:
                        raise worker_check.failure from None
                    raise
                await check_access()
                results = advanced_result['results']
                retrieval = retrieval_facts.capture(advanced_result, getattr(scoped, 'embedder', None))
                stats = advanced_result.get('stats', {})
                expanded_queries = advanced_result.get('expanded_queries', [])

                # 2.2 多查询扩展完成
                if enable_multi_query and expanded_queries:
                    yield {
                        "type": "multi_query_done",
                        "data": {
                            "original": resolved_question,
                            "variants": expanded_queries,
                            "count": len(expanded_queries)
                        }
                    }

                # 2.3 检索方法通知
                retrieval_method = stats.get('retrieval_method', 'unknown')
                if retrieval_method == 'hybrid':
                    if library_scope:
                        await check_access()
                    # RRF 融合没有权重参数：只用排名，不用分数。
                    # 此前这里硬编码 0.7/0.3，即使配置改了前端显示也不会变。
                    from config import RRF_K
                    yield {
                        "type": "hybrid_search_start",
                        "data": {
                            "method": "hybrid",
                            "fusion": "rrf",
                            "rrf_k": RRF_K
                        }
                    }


                # 2.4 Rerank 精排序
                if enable_rerank and stats.get('rerank_candidates', 0) > 0:
                    if library_scope:
                        await check_access()
                    yield {
                        "type": "rerank_start",
                        "data": {
                            "model": retrieval['rerank_id'] if retrieval is not None else None,
                            "candidates": stats['rerank_candidates']
                        }
                    }
                    if library_scope:
                        await check_access()
                    yield {
                        "type": "rerank_done",
                        "data": {
                            "candidates": stats['rerank_candidates'],
                            "top_k": len(results)
                        }
                    }

                # 2.5 检索结果详情
                # relevance 由 rag.scoring 统一计算（[0,1] 越大越相关）。
                # 此前用 `or` 链在 rerank_score / hybrid_score / 1-distance
                # 之间回退，既混用不同物理量，又会把合法的 0.0 判为缺失。
                result_details = []
                for i, r in enumerate(results[:5], 1):  # 只推送前5个
                    relevance = r.get('relevance')
                    if not isinstance(relevance, (int, float)):
                        relevance = compute_relevance(r)

                    detail = {
                        "rank": i,
                        "file": r.get('metadata', {}).get('file', 'unknown'),
                        "category": r.get('metadata', {}).get('category', 'unknown'),
                        "relevance": round(float(relevance), 3),
                        # relevance 的物理含义取决于是否经过精排，前端据此标注口径：
                        #   rerank — cross-encoder 判定相关的概率 sigmoid(logit)
                        #   cosine — 归一化向量的余弦相似度 1 - d/2
                        "relevance_basis": (
                            "rerank" if isinstance(r.get('rerank_logit'), (int, float))
                            else "cosine"
                        ),
                        "retrieved_by": r.get('retrieved_by', []),
                    }

                    cosine_distance = r.get('cosine_distance')
                    if isinstance(cosine_distance, (int, float)):
                        detail["cosine_distance"] = round(float(cosine_distance), 3)
                    if isinstance(r.get('rrf_score'), (int, float)):
                        detail["rrf_score"] = round(float(r['rrf_score']), 5)

                    result_details.append(detail)

                await check_access()
                yield {
                    "type": "retrieval_results",
                    "data": {
                        "results": result_details,
                        "total": len(results),
                        "method": retrieval_method
                    }
                }

                await check_access()
                logger.info(f"[{session_id}] 检索完成，找到 {len(results)} 个文档")
                yield {"type": "retrieval_done", "data": {"num_documents": len(results)}}

            if source_policy not in ('smart', 'strict'):
                raise ValueError('invalid source policy')

            # 3. 一次决定可答性、实际上下文和来源策略；进度事件中的
            # num_docs 必须描述真正会送入模型的集合，而不是原始候选数。
            await check_access()
            stage = 'generation'
            context_assessment = (select_context_results(results, retrieval['answerable_min'], retrieval['context_min'])
                                  if retrieval is not None else select_context_results(results))
            should_use_context = context_assessment.answerable
            selected_results = list(context_assessment.selected_documents)
            yield {"type": "generation_start", "data": {"num_docs": len(selected_results)}}

            conversation_context = conversation.get_context_for_llm(max_turns=4)
            full_answer = ""

            logger.info(
                f"[{session_id}] 可答性检查: top_relevance="
                f"{'None' if context_assessment.top_relevance is None else f'{context_assessment.top_relevance:.3f}'}, "
                f"use_context={should_use_context}"
            )

            source = 'documents' if should_use_context else (
                'disabled' if not use_retrieval else
                'insufficient' if source_policy == 'strict' else 'general'
            )
            cite = enable_citation and should_use_context
            generation_system_prompt = SYSTEM_PROMPT_STRICT if source_policy == 'strict' else None
            await check_access()
            model = self.llm
            if worker_check is not None and hasattr(model, 'with_attempt_check'):
                model = model.with_attempt_check(worker_check)
            if source_policy == 'strict' and not should_use_context:
                stream = self._stream_strict_insufficient(searched=use_retrieval)
            elif cite:
                stream = self._stream_with_citations(
                    resolved_question, selected_results, conversation_context, model=model,
                    system_prompt=generation_system_prompt,
                )
            else:
                stream = self._stream_smart(
                    resolved_question, selected_results, conversation_context, model=model,
                    context_assessment=context_assessment,
                    system_prompt=generation_system_prompt,
                )
            async with aclosing(stream):
                async for event in stream:
                    # SDK 读取或客户端消费上一段时都可能发生退出。
                    await check_access()
                    if event['type'] == '_citations':
                        citations = event['data']
                        continue
                    if _first_token_time is None:
                        _first_token_time = time.monotonic()
                    full_answer += event['data']['content']
                    yield event
                    await check_access()
            if not full_answer.strip():
                raise RuntimeError('empty generation')
            if citations:
                await check_access()
                yield {'type': 'citations', 'data': {'citations': citations}}

            await check_access()
            stage = 'persistence'
            trace_id = await _persist_run_async(
                attempt=attempt,
                session_id=session_id, query=question, route='citation' if cite else 'smart',
                results=results,
                context_chunk_ids=[r['id'] for r in context_assessment.selected_documents],
                selection_reason=context_assessment.reason,
                score_basis=context_assessment.score_basis,
                top_relevance=context_assessment.top_relevance,
                full_answer=full_answer, citations=citations,
                source=source, source_policy=source_policy,
                retrieval=retrieval,
                total_ms=int((time.monotonic() - _t0) * 1000),
                first_token_ms=int((_first_token_time - _t0) * 1000),
                still_authorized=still_authorized, require_existing=require_existing,
                library_scope=library_scope,
                **scope,
            )
            settled = True
            settlement_requested = True
            await check_access()
            conversation.add_user_message(question)
            conversation.add_assistant_message(full_answer)
            stage = 'complete'
            receipt = {'success': True, 'trace_id': trace_id, 'source': source}
            if source_policy != 'smart':
                receipt['source_policy'] = source_policy
            yield {'type': 'done', 'data': receipt}
        except libraries.Unavailable:
            yield await failure(library_revoked())
        except ConversationUnavailable:
            yield await failure({'type': 'error', 'data': {'code': 'conversation_unavailable', 'message': '当前对话不可用'}})
        except (AccessRevoked, OwnershipError):
            yield await failure(_access_revoked())
        except IdentityUnavailable:
            logger.warning('Identity unavailable during %s', stage)
            yield await failure({'type': 'error', 'data': {'code': 'identity_unavailable', 'message': '暂时无法核实登录状态'}})
        except Exception as exc:
            logger.warning('Answer interrupted at %s: %s', stage, type(exc).__name__)
            messages = {'history': '会话历史读取失败，请稍后重试',
                        'registration': '问答未确认受理，请稍后重试',
                        'retrieval': '检索未完成，请核对知识库状态',
                        'generation': '回答生成中断，内容不完整',
                        'persistence': '回答已生成，但未确认保存，请核对会话历史'}
            yield await failure({'type': 'error', 'data': {'code': stage, 'message': messages[stage]}})
        finally:
            if worker_check is not None:
                worker_check.closed.set()
            try:
                if not settlement_requested and attempt.run_id is not None:
                    settlement_requested = True
                    await attempt.interrupt(stage, 'interrupted', _t0, _first_token_time)
            finally:
                if acquired:
                    del self._active_by_id[session_id]
                # 取消可能恰逢 COMMIT，下轮从权威存储读回。
                if stage == 'persistence' or (library_scope is not None and acquired):
                    self.sessions.pop(key, None)
                    self.resolvers.pop(key, None)

    async def _stream_smart(
        self, question, results, conversation_context, *, model=None, context_assessment=None,
        system_prompt=None,
    ):
        if model is None:
            model = self.llm
        if system_prompt is not None:
            answer_method = getattr(model, 'answer_smart_stream', None)
            if getattr(answer_method, '__func__', None) is not _CoreLLMClient.answer_smart_stream:
                raise RuntimeError('严格模式的模型适配器不支持受限提示词')
            generate = lambda: model.answer_smart_stream(
                question, results, conversation_context=conversation_context,
                assessment=context_assessment, system_prompt=system_prompt,
            )
        elif context_assessment is None:
            generate = lambda: model.answer_smart_stream(
                question, results, conversation_context=conversation_context
            )
        elif getattr(getattr(model, 'answer_smart_stream', None), '__func__', None) is _CoreLLMClient.answer_smart_stream:
            generate = lambda: model.answer_smart_stream(
                question, results, conversation_context=conversation_context,
                assessment=context_assessment,
            )
        else:
            # 旧适配器只接受原始参数。它收到的已经是筛选后的集合，
            # 因而不会把被排除候选送入模型；默认 LLM 则走上面的单一决策入口。
            generate = lambda: model.answer_smart_stream(
                question, results, conversation_context=conversation_context
            )
        tokens = _sync_generator_to_async(generate)
        async with aclosing(tokens):
            async for token in tokens:
                if isinstance(token, str) and token:
                    yield {'type': 'answer_chunk', 'data': {'content': token}}

    async def _stream_strict_insufficient(self, *, searched: bool = True) -> AsyncIterator[Dict]:
        """Strict mode has a successful execution but no supported answer."""
        content = (
            '本轮所选资料没有找到足够依据，无法在严格模式下回答。'
            if searched else '本轮未启用资料检索，无法给出仅依据授权资料的回答。'
        )
        yield {'type': 'answer_chunk', 'data': {
            'content': content
        }}

    async def _stream_with_citations(
        self,
        question: str,
        results: List[Dict],
        conversation_context: str, *, model=None, system_prompt=None,
    ) -> AsyncIterator[Dict]:
        """流式答案和全量解析共享首次出现编号。"""
        parser = InlineCitations(results)
        formatted_answer = ''
        if model is None:
            model = self.llm
        answer_method = getattr(model, 'answer_with_citations_stream', None)
        if system_prompt is not None:
            if getattr(answer_method, '__func__', None) is not _CoreLLMClient.answer_with_citations_stream:
                raise RuntimeError('严格模式的模型适配器不支持受限提示词')
            generate = lambda: model.answer_with_citations_stream(
                question, results, conversation_context, system_prompt=system_prompt
            )
        else:
            generate = lambda: model.answer_with_citations_stream(
                question, results, conversation_context
            )
        tokens = _sync_generator_to_async(generate)
        async with aclosing(tokens):
            async for token in tokens:
                if isinstance(token, dict):
                    continue
                text = parser.feed(token)
                if text:
                    formatted_answer += text
                    yield {'type': 'answer_chunk', 'data': {'content': text}}
        tail = parser.finish()
        if not parser.has_body:
            raise RuntimeError('missing answer body')
        if tail:
            formatted_answer += tail
            yield {'type': 'answer_chunk', 'data': {'content': tail}}

        citations = []
        for name in parser.sources:
            doc = parser.documents[name]
            meta = doc.get('metadata', {})
            relevance = doc.get('relevance')
            citations.append({
                'number': parser.numbers[name], 'chunk_id': doc['id'], 'doc_id': name,
                'file': meta.get('file', 'unknown'), 'category': meta.get('category', 'unknown'),
                'content': doc.get('document', ''),
                'relevance': (
                    relevance if not isinstance(relevance, bool)
                    and isinstance(relevance, (int, float)) else compute_relevance(doc)
                ),
            })
        if citations:
            occurrences = attach_sentence_spans(formatted_answer, [
                {'number': item['number'], 'chunk_id': item['chunk_id'],
                 'answer_offset': item['answer_offset']}
                for item in parser.occurrences
            ])
            occurrences_by_chunk = {}
            for occurrence in occurrences:
                occurrences_by_chunk.setdefault(occurrence['chunk_id'], []).append({
                    key: occurrence[key] for key in (
                        'number', 'answer_offset', 'sentence_idx', 'start_utf16', 'end_utf16'
                    ) if key in occurrence
                })
            for citation in citations:
                citation['occurrences'] = occurrences_by_chunk.get(citation['chunk_id'], [])
                source_doc = next(
                    (parser.documents[name] for name in parser.sources
                     if parser.documents[name].get('id') == citation['chunk_id']),
                    None,
                )
                locator = build_locator(source_doc) if source_doc is not None else None
                if locator is not None:
                    citation['locator'] = locator
            yield {'type': '_citations', 'data': citations}

    async def get_session_history(
        self, session_id: str, *, owner_id: str | None = None,
    ) -> List[Dict[str, Any]]:
        """完整会话历史，以数据库为准。重启后仍可读（验收 C5）。"""
        scope = {} if owner_id is None else {'owner_id': owner_id}
        return await _load_history_async(session_id, limit=None, **scope)

    async def clear_session(
        self, session_id: str, *, owner_id: str | None = None,
        still_authorized: LoginCheck | None = None,
    ) -> bool:
        """删除会话：内存与数据库都清。返回是否存在过。

        数据库里 messages 随 sessions 级联删除；runs.session_id 是
        SET NULL —— 执行轨迹保留，可追溯性不随会话删除而丢失。
        """
        from backend.db.session import session_scope
        from backend.repositories import SessionRepository

        if self._busy(session_id, owner_id):
            raise ConversationBusy('会话处理中，请稍后再清空')
        self._active_by_id[session_id] = owner_id
        try:
            key = _cache_key(session_id, owner_id)
            scope = {} if owner_id is None else {'owner_id': owner_id}
            async with session_scope() as db:
                if owner_id is not None:
                    await _check_login(still_authorized, db)
                in_db = await SessionRepository(db).clear(session_id, **scope)
            in_memory = self.sessions.pop(key, None) is not None
            self.resolvers.pop(key, None)
            return in_memory or in_db
        finally:
            del self._active_by_id[session_id]

    async def count_active_sessions(self, within_seconds: int = 3600) -> int:
        """近期活跃会话数，以数据库为准；数据库不可用时退回内存计数。"""
        from backend.db.session import session_scope
        from backend.repositories import SessionRepository

        try:
            async with session_scope() as db:
                return await SessionRepository(db).count_active(within_seconds)
        except Exception:
            logger.warning("统计活跃会话失败，退回内存计数", exc_info=True)
            return sum(isinstance(key, str) for key in self.sessions)


# 全局单例
_chat_service_instance: Optional[ChatService] = None

def get_chat_service() -> ChatService:
    """获取ChatService单例"""
    global _chat_service_instance
    if _chat_service_instance is None:
        _chat_service_instance = ChatService()
    return _chat_service_instance
