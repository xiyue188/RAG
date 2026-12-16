'''Read-only replay of a persisted direct-chat run.'''
from contextlib import asynccontextmanager
from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy import select
from fastapi import HTTPException

from backend.api import runs
from backend.db.models import Evidence, Message, Run, RunStep, Session
from backend.services import libraries
from library_support import accounts, profile
from test_identity_access import BASE, application, client, sign_in

pytestmark = pytest.mark.asyncio
REPLAY = BASE + '/runs/'
SECRET = 'synthetic user password'


def snapshot(*, answer_offset=3, include_extended=True):
    value = {
        'schema_version': 1,
        'selection_reason': 'context_threshold',
        'score_basis': 'relevance',
        'top_relevance': 0.95,
        'context_chunk_ids': ['chunk-a'],
        'cited_chunk_ids': ['chunk-a'],
        'answer_offset_unit': 'utf16_code_unit',
        'citation_occurrences': [
            {'number': 1, 'chunk_id': 'chunk-a', 'answer_offset': answer_offset},
        ],
        'support_verification': 'not_performed',
    }
    if include_extended:
        value.update({
            'source': 'documents',
            'source_policy': 'strict',
            'citations': [{
                'number': 1,
                'chunk_id': 'chunk-a',
                'doc_id': 'doc-a',
                'file': 'guide.pdf',
                'category': 'policy',
                'relevance': 0.95,
                'occurrences': [{'number': 1, 'answer_offset': answer_offset}],
                'locator': {
                    'document_id': 'document-a',
                    'version_id': 'version-a',
                    'chunk_id': 'chunk-a',
                    'seq': 0,
                    'char_start': 0,
                    'char_end': 12,
                },
            }],
        })
    return value


async def record(db, owner, *, answer='甲😀[1]', state=None, with_message=True,
                 status='ok', include_candidate=True):
    session_id = str(uuid4())
    trace_id = str(uuid4())
    async with db.session_scope() as sql:
        sql.add(Session(id=session_id, owner_id=owner, meta={}))
        await sql.flush()
        run = Run(trace_id=trace_id, owner_id=owner, session_id=session_id,
                  status=status, query='历史问题', route='citation')
        run.steps = [RunStep(seq=1, node='direct_chat',
                             state_snapshot={'follow_up': False, 'library': False})]
        if state is not None:
            run.steps.append(RunStep(seq=2, node='context_evidence', state_snapshot=state))
        sql.add(run)
        await sql.flush()
        if include_candidate:
            sql.add_all([
                Evidence(run_id=run.id, chunk_id='chunk-a', file='guide.pdf',
                         relevance=0.95, rank=0, retrieved_by='vector', used_in_answer=True),
                Evidence(run_id=run.id, chunk_id='chunk-b', file='other.pdf',
                         relevance=0.20, rank=1, retrieved_by='bm25', used_in_answer=False),
            ])
            await sql.flush()
        if with_message:
            sql.add(Message(session_id=session_id, role='assistant', content=answer, run_id=run.id))
    return trace_id, session_id


async def test_replay_returns_persisted_metadata_without_source_text(db):
    async with accounts() as (alice, _):
        owner = (await profile(alice))['id']
        trace, session_id = await record(db, owner, state=snapshot())
        response = await alice.get(REPLAY + trace + '/replay')

    assert response.status_code == 200, response.text
    body = response.json()
    assert body['trace_id'] == trace
    assert body['session_id'] == session_id
    assert body['replay_status'] == 'complete'
    assert body['replay_source'] == 'persisted'
    assert body['answer'] == '甲😀[1]'
    evidence = body['context_evidence']
    assert evidence['candidate'][0]['chunk_id'] == 'chunk-a'
    assert evidence['candidate'][1]['chunk_id'] == 'chunk-b'
    assert evidence['context']['chunk_ids'] == ['chunk-a']
    assert evidence['cited']['chunk_ids'] == ['chunk-a']
    assert evidence['source'] == 'documents'
    assert evidence['source_policy'] == 'strict'
    assert evidence['citations'][0]['locator'] == {
        'document_id': 'document-a',
        'version_id': 'version-a',
        'chunk_id': 'chunk-a',
        'seq': 0,
        'char_start': 0,
        'char_end': 12,
    }
    assert evidence['citations'][0]['occurrences'] == [{'number': 1, 'answer_offset': 3}]
    assert evidence['citation_occurrences'] == [
        {'number': 1, 'chunk_id': 'chunk-a', 'answer_offset': 3},
    ]
    assert evidence['support_verification'] == {
        'status': 'not_performed', 'verified': None, 'verify_score': None,
    }
    # The response may contain the source kind ``documents``; the invariant
    # is that no raw chunk field named ``document`` is returned.
    assert all('document' not in item for item in evidence['candidate'])


async def test_replay_rejects_candidate_usage_conflicting_with_citations(db):
    async with accounts() as (alice, _):
        owner = (await profile(alice))['id']
        trace, _ = await record(db, owner, state=snapshot())
        async with db.session_scope() as sql:
            row = await sql.scalar(select(Evidence).where(Evidence.chunk_id == 'chunk-a'))
            row.used_in_answer = False
        response = await alice.get(REPLAY + trace + '/replay')

    assert response.status_code == 200, response.text
    assert response.json()['replay_status'] == 'corrupt'
    assert response.json()['context_evidence'] is None


async def test_replay_rejects_offset_that_does_not_point_to_utf16_marker(db):
    async with accounts() as (alice, _):
        owner = (await profile(alice))['id']
        trace, _ = await record(db, owner, state=snapshot(answer_offset=2))
        response = await alice.get(REPLAY + trace + '/replay')

    assert response.status_code == 200, response.text
    assert response.json()['replay_status'] == 'corrupt'
    assert response.json()['context_evidence'] is None


async def test_replay_rejects_conflicting_citation_chunk_mapping(db):
    async with accounts() as (alice, _):
        owner = (await profile(alice))['id']
        state = snapshot()
        state['context_chunk_ids'] = ['chunk-a', 'chunk-b']
        state['cited_chunk_ids'] = ['chunk-a', 'chunk-b']
        state['citations'][0]['chunk_id'] = 'chunk-b'
        trace, _ = await record(db, owner, state=state)
        response = await alice.get(REPLAY + trace + '/replay')

    assert response.status_code == 200, response.text
    assert response.json()['replay_status'] == 'corrupt'
    assert response.json()['context_evidence'] is None


@pytest.mark.parametrize('bad', [
    'array_id', 'bool_number', 'orphan_cited', 'orphan_occurrence', 'false_span',
    'extra_citation_field', 'extra_occurrence_field', 'extra_locator_field',
    'invalid_source', 'invalid_policy', 'invalid_relevance',
    'invalid_source_type', 'invalid_policy_type',
])
async def test_replay_rejects_malformed_or_orphaned_citations(db, bad):
    state = snapshot()
    if bad == 'array_id':
        state['citations'][0]['chunk_id'] = ['chunk-a']
    elif bad == 'bool_number':
        state['citations'][0]['occurrences'][0]['number'] = True
    elif bad == 'orphan_cited':
        state['citations'][0]['occurrences'] = []
        state['citation_occurrences'] = []
    elif bad == 'false_span':
        state['citations'][0]['occurrences'][0].update(
            sentence_idx=0, start_utf16=2, end_utf16=6
        )
    elif bad == 'extra_citation_field':
        state['citations'][0]['private_prompt'] = 'must not be returned'
    elif bad == 'extra_occurrence_field':
        state['citations'][0]['occurrences'][0]['raw_context'] = 'must not be returned'
    elif bad == 'extra_locator_field':
        state['citations'][0]['locator']['source_text'] = 'must not be returned'
    elif bad == 'invalid_source':
        state['source'] = 'unexpected-source'
    elif bad == 'invalid_policy':
        state['source_policy'] = 'unexpected-policy'
    elif bad == 'invalid_relevance':
        state['citations'][0]['relevance'] = float('nan')
    elif bad == 'invalid_source_type':
        state['source'] = ['documents']
    elif bad == 'invalid_policy_type':
        state['source_policy'] = ['strict']
    else:
        state['cited_chunk_ids'] = []
    async with accounts() as (alice, _):
        trace, _ = await record(db, (await profile(alice))['id'], state=state)
        response = await alice.get(REPLAY + trace + '/replay')
    assert response.status_code == 200, response.text
    assert response.json()['replay_status'] == 'corrupt'
    assert response.json()['context_evidence'] is None
    assert 'must not be returned' not in response.text
    assert 'unexpected-source' not in response.text
    assert 'unexpected-policy' not in response.text
    assert 'NaN' not in response.text
    assert "['documents']" not in response.text
    assert "['strict']" not in response.text


async def test_replay_marks_old_snapshot_as_not_recorded_without_recomputing_context(db):
    async with accounts() as (alice, _):
        owner = (await profile(alice))['id']
        trace, _ = await record(db, owner, state=None)
        response = await alice.get(REPLAY + trace + '/replay')

    assert response.status_code == 200, response.text
    body = response.json()
    assert body['replay_status'] == 'not_recorded'
    assert body['context_evidence'] is None
    assert body['answer'] == '甲😀[1]'


async def test_replay_does_not_fail_on_unrecognized_support_status(db):
    async with accounts() as (alice, _):
        owner = (await profile(alice))['id']
        state = snapshot()
        state['support_verification'] = []
        trace, _ = await record(db, owner, state=state)
        response = await alice.get(REPLAY + trace + '/replay')

    assert response.status_code == 200, response.text
    body = response.json()
    assert body['replay_status'] == 'complete'
    assert body['context_evidence']['support_verification']['status'] == 'not_recorded'
    assert body['context_evidence']['support_verification']['verified'] is None


async def test_replay_is_bound_to_owner_and_cleared_session(db):
    async with accounts() as (alice, bob):
        owner = (await profile(alice))['id']
        trace, session_id = await record(db, owner, state=snapshot())
        hidden = await bob.get(REPLAY + trace + '/replay')
        assert hidden.status_code == 404
        assert 'guide.pdf' not in hidden.text

        assert (await alice.delete(BASE + '/chat/session/' + session_id)).status_code == 200
        cleared = await alice.get(REPLAY + trace + '/replay')

    assert cleared.status_code == 404
    assert 'guide.pdf' not in cleared.text


async def test_replay_does_not_accept_status_endpoint_as_replay(db):
    async with client(application(None)) as local:
        assert (await local.get(REPLAY + str(uuid4()) + '/replay')).status_code == 404


async def test_replay_rechecks_library_version_after_assembling_snapshot(monkeypatch):
    class RetiredScope:
        member_id = 'member-generation'
        versions = {'retired-version': 1}

        async def recheck(self, _sql, _actor):
            raise libraries.Unavailable

    scope = RetiredScope()

    @asynccontextmanager
    async def authorized_status(_token, _actor, _trace_id):
        yield {'session_id': 'session-a'}, scope

    async def read_replay(_trace_id, _actor, *, versions):
        assert versions == scope.versions
        return {'answer': 'old answer', 'context_evidence': {'citations': [{'file': 'retired.pdf'}]}}

    monkeypatch.setattr(runs.run_lookup, 'authorized_status', authorized_status)
    monkeypatch.setattr(runs.run_replay, 'read_replay', read_replay)
    request = SimpleNamespace(state=SimpleNamespace(
        principal=SimpleNamespace(id='user-a'), login_token='token-a', deliveries=set()
    ))

    with pytest.raises(HTTPException) as raised:
        await runs.get_replay(request, 'trace-a')

    assert raised.value.status_code == 404
    assert raised.value.detail == 'resource_unavailable'
