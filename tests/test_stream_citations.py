"""Offline answer contract, with real prompt assembly and SQL transactions."""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import select

from backend.db.models import Run, RunStep
from backend.db import session as db_session
from backend.services import chat_service as chat
from rag.citation import CitationManager
from rag.llm import ContextAssessment, LLMClient
from config import SYSTEM_PROMPT_STRICT

pytestmark = pytest.mark.asyncio
DOCS = [dict(id=k, document=k, metadata={'file': k + '.md'}, relevance=0.93,
             retrieved_by=['vector']) for k in ('one', 'two', 'one')]


class OfflineLLM(LLMClient):
    def __init__(self, chunks):
        self.chunks = chunks
        self.prompts = []
        self.system_prompts = []

    def stream_generate(self, prompt, *args, **kwargs):
        self.prompts.append(prompt)
        self.system_prompts.append(kwargs.get("system_prompt"))
        for part in self.chunks:
            if isinstance(part, Exception):
                raise part
            yield part


def service(monkeypatch, chunks, results=()):
    model = OfflineLLM(chunks)
    for name in ('LLMClient', 'Embedder', 'get_vectordb', 'Retriever'):
        monkeypatch.setattr(chat, name, lambda *args: model)
    scoped = SimpleNamespace(retrieve_advanced=lambda *args, **kwargs: {'results': list(results)})
    monkeypatch.setattr(chat, 'retrieval_snapshot', AsyncMock(return_value=scoped))
    return chat.ChatService()


@pytest.mark.parametrize('raw, expected', [
    ('A[doc_2]B[doc_1][doc_3][doc_2]', 'A[1]B[2][2][1]'),
    ('[x][doc_0]文[doc_2]字[doc_99][doc_1]尾[do', '[x]文[1]字[2]尾[do'),
    ('[[doc_2]][链接](x)[doc_1][doc_1', '[[1]][链接](x)[2][doc_1'),
])
async def test_all_split_points_match_full_text(monkeypatch, raw, expected):
    full = CitationManager().parse_inline_citations(raw, DOCS)
    assert full['formatted_answer'] == expected
    for pieces in [[raw], list(raw), *[[raw[:n], raw[n:]] for n in range(len(raw)+1)]]:
        svc = service(monkeypatch, pieces)
        events = [e async for e in svc._stream_with_citations('q', DOCS, '')]
        actual = ''.join(e['data']['content'] for e in events if e['type'] == 'answer_chunk')
        assert actual == expected, pieces
        citations, = [e['data'] for e in events if e['type'] == '_citations']
        assert [(c['number'], c['chunk_id']) for c in citations] == [(1, 'two'), (2, 'one')]
        assert [c['doc_id'] for c in citations] == [c.source_doc for c in full['citations']]


async def test_huge_unknown_marker_does_not_hide_later_evidence(monkeypatch):
    svc = service(monkeypatch, ['x[doc_', '9'*10000, ']a[doc_2]'])
    events = [e async for e in svc._stream_with_citations('q', DOCS, '')]
    assert ''.join(e['data']['content'] for e in events if e['type']=='answer_chunk') == 'xa[1]'


async def test_citation_marker_offsets_match_formatted_answer(monkeypatch):
    svc = service(monkeypatch, ['A[doc_2]B[doc_1]'])
    events = [e async for e in svc._stream_with_citations('q', DOCS, '')]
    answer = ''.join(e['data']['content'] for e in events if e['type'] == 'answer_chunk')
    citations, = [e['data'] for e in events if e['type'] == '_citations']

    assert answer == 'A[1]B[2]'
    assert [(c['chunk_id'], c['number']) for c in citations] == [('two', 1), ('one', 2)]
    assert [c['occurrences'] for c in citations] == [
        [{'number': 1, 'answer_offset': 1, 'sentence_idx': 0, 'start_utf16': 0, 'end_utf16': 8}],
        [{'number': 2, 'answer_offset': 5, 'sentence_idx': 0, 'start_utf16': 0, 'end_utf16': 8}],
    ]


async def test_unselected_marker_cannot_become_a_citation(monkeypatch):
    selected = [DOCS[0]]
    svc = service(monkeypatch, ['X[doc_2]Y[doc_1]'], selected)
    events = [e async for e in svc._stream_with_citations('q', selected, '')]

    assert ''.join(e['data']['content'] for e in events if e['type'] == 'answer_chunk') == 'XY[1]'
    citations, = [e['data'] for e in events if e['type'] == '_citations']
    assert [item['chunk_id'] for item in citations] == ['one']


async def test_citation_offsets_use_utf16_code_units(monkeypatch):
    svc = service(monkeypatch, ['😀[doc_1]'], [DOCS[0]])
    events = [e async for e in svc._stream_with_citations('q', [DOCS[0]], '')]
    citations, = [e['data'] for e in events if e['type'] == '_citations']

    assert ''.join(e['data']['content'] for e in events if e['type'] == 'answer_chunk') == '😀[1]'
    assert citations[0]['occurrences'] == [
        {'number': 1, 'answer_offset': 2, 'sentence_idx': 0, 'start_utf16': 0, 'end_utf16': 5}
    ]


async def ask(svc, use=True):
    return [e async for e in svc.answer_stream('qa', 'question', use_retrieval=use)]


@pytest.mark.parametrize('use, docs, source', [(False, [], 'disabled'), (True, [], 'general'),
                                                (True, DOCS[:2], 'documents')])
async def test_done_means_readable_and_no_prompt(db, monkeypatch, use, docs, source):
    svc = service(monkeypatch, ['body[doc_2][doc_1]' if docs else 'body'], docs)
    events = await ask(svc, use)
    assert events[-1]['type'] == 'done', events[-1]
    receipt = events[-1]['data']
    assert 'full_prompt' not in str(events)
    assert receipt['source'] == source and receipt['success'] is True
    await db.dispose_engine()
    async with db.session_scope() as session:
        from backend.db.models import Evidence
        run = (await session.scalars(select(Run))).one()
        assert run.trace_id == receipt['trace_id'] and run.status == 'ok'
        used = (await session.scalars(select(Evidence).where(Evidence.used_in_answer))).all()
        assert {row.chunk_id for row in used} == {d['id'] for d in docs}
    history = await svc.get_session_history('qa')
    assert [m['content'] for m in history] == ['question', 'body[1][2]' if docs else 'body']
    assert history[-1]['metadata']['trace_id'] == receipt['trace_id']


async def test_strict_insufficient_is_not_reported_as_retrieval_disabled(db, monkeypatch):
    svc = service(monkeypatch, ['unused'], [])
    events = [e async for e in svc.answer_stream(
        'qa', 'question', use_retrieval=True, source_policy='strict'
    )]

    assert events[-1]['type'] == 'done'
    assert events[-1]['data']['source'] == 'insufficient'
    assert events[-1]['data']['source_policy'] == 'strict'
    async with db_session.session_scope() as sql:
        step = (await sql.scalars(select(RunStep).where(RunStep.node == 'context_evidence'))).one()
        assert step.state_snapshot['source'] == 'insufficient'
        assert step.state_snapshot['source_policy'] == 'strict'


@pytest.mark.parametrize('enable_citation', [False, True])
async def test_strict_generation_uses_strict_prompt(db, monkeypatch, enable_citation):
    svc = service(monkeypatch, ["Document-based answer"], DOCS[:1])
    events = [event async for event in svc.answer_stream(
        "qa", "question", enable_citation=enable_citation, source_policy="strict"
    )]

    assert events[-1]["type"] == "done"
    assert events[-1]["data"]["source"] == "documents"
    assert svc.llm.system_prompts == [SYSTEM_PROMPT_STRICT]


async def test_strict_disabled_does_not_claim_to_have_searched(db, monkeypatch):
    svc = service(monkeypatch, ['unused'])
    events = [e async for e in svc.answer_stream(
        'qa', 'question', use_retrieval=False, source_policy='strict'
    )]
    answer = ''.join(e['data']['content'] for e in events if e['type'] == 'answer_chunk')
    assert events[-1]['data']['source'] == 'disabled'
    assert not svc.llm.prompts
    assert answer == '本轮未启用资料检索，无法给出仅依据授权资料的回答。'


async def test_answer_sentence_anchors_survive_storage(db, monkeypatch):
    svc = service(monkeypatch, ['前句。😀[doc_', '1]'], DOCS[:1])
    events = await ask(svc)
    assert events[-1]['type'] == 'done'
    card, = next(e['data']['citations'] for e in events if e['type'] == 'citations')
    assert card['occurrences'] == [dict(number=1, answer_offset=5, sentence_idx=1,
                                        start_utf16=3, end_utf16=8)]
    async with db_session.session_scope() as sql:
        step = await sql.scalar(select(RunStep).where(RunStep.node == 'context_evidence'))
        assert step.state_snapshot['citations'][0]['occurrences'] == card['occurrences']


async def test_unselected_low_relevance_candidate_is_not_sent_to_citation_model(db, monkeypatch):
    results = [
        {
            'id': 'selected-high',
            'document': 'HIGH_RELEVANCE_EVIDENCE',
            'metadata': {'file': 'high.md', 'category': 'test'},
            'cosine_distance': 0.1,
            'retrieved_by': ['vector'],
        },
        {
            'id': 'unselected-low',
            'document': 'UNSELECTED_LOW_RELEVANCE_EVIDENCE',
            'metadata': {'file': 'low.md', 'category': 'test'},
            'cosine_distance': 1.8,
            'retrieved_by': ['vector'],
        },
    ]
    svc = service(monkeypatch, ['X[doc_1]'], results)

    events = await ask(svc)

    assert events[-1]['type'] == 'done', events[-1]
    prompt, = svc.llm.prompts
    assert 'HIGH_RELEVANCE_EVIDENCE' in prompt
    assert 'UNSELECTED_LOW_RELEVANCE_EVIDENCE' not in prompt

    async with db.session_scope() as session:
        from backend.db.models import Evidence, RunStep
        evidence = (await session.scalars(select(Evidence))).all()
        step = await session.scalar(select(RunStep).where(RunStep.node == 'context_evidence'))
        assert {row.chunk_id for row in evidence} == {'selected-high', 'unselected-low'}
        assert step is not None
        assert step.state_snapshot['context_chunk_ids'] == ['selected-high']
        assert step.state_snapshot['cited_chunk_ids'] == ['selected-high']
        assert step.state_snapshot['citation_occurrences'] == [
            {'number': 1, 'chunk_id': 'selected-high', 'answer_offset': 1,
             'sentence_idx': 0, 'start_utf16': 0, 'end_utf16': 4}
        ]


async def test_smart_generation_uses_exact_context_assessment(db, monkeypatch):
    results = [
        {
            'id': 'selected-high',
            'document': 'HIGH_RELEVANCE_EVIDENCE',
            'metadata': {'file': 'high.md', 'category': 'test'},
            'relevance': 0.95,
        },
        {
            'id': 'unselected-low',
            'document': 'UNSELECTED_LOW_RELEVANCE_EVIDENCE',
            'metadata': {'file': 'low.md', 'category': 'test'},
            'relevance': 0.1,
        },
    ]
    svc = service(monkeypatch, ['Generated answer'], results)
    decision = ContextAssessment(
        True, 'PROMPT_CONTEXT_FROM_DECISION', 0.95, (results[0],), 'selected', 'cosine'
    )
    monkeypatch.setattr(chat, 'select_context_results', lambda _: decision)

    events = [event async for event in svc.answer_stream('qa', 'question', enable_citation=False)]

    assert events[-1]['type'] == 'done'
    prompt, = svc.llm.prompts
    assert 'PROMPT_CONTEXT_FROM_DECISION' in prompt
    assert 'UNSELECTED_LOW_RELEVANCE_EVIDENCE' not in prompt


@pytest.mark.parametrize('chunks', [[], [' '], ['A', RuntimeError('private-marker')]])
async def test_generation_failure_is_not_a_turn(db, monkeypatch, chunks):
    svc = service(monkeypatch, chunks)
    events = await ask(svc)
    assert [e['type'] for e in events if e['type'] in ('error','done')] == ['error']
    assert 'private-marker' not in str(events)
    assert not await svc.get_session_history('qa')
    assert not svc.sessions['qa'].history


async def test_failed_message_transaction_is_not_success(db, monkeypatch):
    from backend.repositories import SessionRepository
    svc = service(monkeypatch, ['visible'])
    monkeypatch.setattr(SessionRepository, 'append_message', AsyncMock(side_effect=OSError('failed')))
    events = await ask(svc)
    assert events[-1]['type'] == 'error' and events[-1]['data']['code'] == 'persistence'
    assert not (await svc._get_conversation('qa')).history
    assert not await svc.get_session_history('qa')
    async with db.session_scope() as session:
        run = (await session.scalars(select(Run))).one()
        from backend.db.models import RunStep
        assert await session.scalar(select(RunStep).where(RunStep.node == 'context_evidence')) is None
        assert run.status == 'error' and run.session_id is None and run.error.startswith('persistence:')


async def test_session_exclusion_and_close_release(db, monkeypatch):
    svc = service(monkeypatch, ['visible', 'next'])
    stream = svc.answer_stream('qa', 'first')
    async for item in stream:
        if item['type'] == 'answer_chunk':
            break
    second = await ask(svc)
    assert second[-1]['type'] == 'error' and second[-1]['data']['code'] == 'busy'
    await stream.aclose()
    assert not await svc.get_session_history('qa')
    assert (await ask(svc))[-1]['type'] == 'done'


@pytest.mark.parametrize('which', ['registration', 'answer'])
async def test_receipt_lost_after_commit_is_confirmed_once(db, monkeypatch, which):
    from sqlalchemy.ext.asyncio import AsyncSession

    svc = service(monkeypatch, ['visible'])
    await svc._get_conversation('qa')
    commit = AsyncSession.commit
    lost_at = []
    async def lost(session):
        await commit(session)
        if which == 'answer' and not svc.llm.prompts:
            return
        lost_at.append(len(svc.llm.prompts))
        monkeypatch.setattr(AsyncSession, 'commit', commit)
        raise OSError('lost commit acknowledgement')
    monkeypatch.setattr(AsyncSession, 'commit', lost)
    reply = await ask(svc, use=False)
    assert reply[-1]['type'] == 'done'
    assert lost_at == [int(which == 'answer')] and len(svc.llm.prompts) == 1
    history = await svc.get_session_history('qa')
    assert len(history) == 2
    assert history[-1]['metadata']['trace_id'] == reply[-1]['data']['trace_id']


async def test_answer_during_clear_does_not_resurrect_previous_context(db, monkeypatch):
    import asyncio
    from backend.repositories import SessionRepository

    svc = service(monkeypatch, ['old'])
    assert (await ask(svc, False))[-1]['type'] == 'done'
    entered, release = asyncio.Event(), asyncio.Event()
    clear = SessionRepository.clear
    async def paused(repo, session_id):
        entered.set()
        await release.wait()
        return await clear(repo, session_id)
    monkeypatch.setattr(SessionRepository, 'clear', paused)
    clearing = asyncio.create_task(svc.clear_session('qa'))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        reply = await asyncio.wait_for(ask(svc, False), 2)
        assert reply[-1]['type'] == 'error' and reply[-1]['data']['code'] == 'busy'
    finally:
        release.set()
        await clearing
    assert not (await svc._get_conversation('qa')).history


@pytest.mark.parametrize('pieces', [['[doc_1]'], ['  [doc_', '2] [doc_1]  ']])
async def test_citations_without_visible_body_are_not_an_answer(db, monkeypatch, pieces):
    svc = service(monkeypatch, pieces, DOCS[:2])
    events = await ask(svc)
    assert events[-1]['type'] == 'error'
    assert not await svc.get_session_history('qa')


async def test_cancel_during_blocked_read_closes_generator_without_draining():
    import asyncio
    import threading
    started, release, closed = threading.Event(), threading.Event(), threading.Event()
    consumed = []
    def source():
        try:
            started.set()
            release.wait(5)
            yield 'late'
            consumed.append('unwanted')
        finally:
            closed.set()
    iterator = source()
    stream = chat._sync_generator_to_async(lambda: iterator)
    reader = asyncio.create_task(anext(stream))
    try:
        assert await asyncio.to_thread(started.wait, 2)
        reader.cancel()
        with pytest.raises(asyncio.CancelledError):
            await reader
    finally:
        release.set()
    assert await asyncio.to_thread(closed.wait, 2)
    assert not consumed


async def test_cancel_after_commit_rehydrates_without_a_false_done(db, monkeypatch):
    import asyncio
    from sqlalchemy.ext.asyncio import AsyncSession
    svc = service(monkeypatch, ['answer'])
    await svc._get_conversation('qa')
    committed = asyncio.Event()
    commit = AsyncSession.commit
    async def pause(session):
        await commit(session)
        if not svc.llm.prompts:
            return
        monkeypatch.setattr(AsyncSession, 'commit', commit)
        committed.set()
        await asyncio.Event().wait()
    monkeypatch.setattr(AsyncSession, 'commit', pause)
    received = []
    async def receive():
        async for event in svc.answer_stream('qa', 'test', use_retrieval=False):
            received.append(event['type'])
    request = asyncio.create_task(receive())
    await asyncio.wait_for(committed.wait(), 3)
    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request
    assert 'done' not in received and 'error' not in received
    assert [m.content for m in (await svc._get_conversation('qa')).history] == ['test', 'answer']
