'''Replay uses only the registered selection and the persisted observation sequence.'''
import asyncio
from copy import deepcopy

import pytest

from backend.db.models import User
from backend.repositories.research import ResearchRepository
from backend.services import libraries, retrieval_facts
from backend.services.research_replay import reconcile
from rag.research.engine import run_research
from rag.research.types import Action, Assessment, Observation, Passage
from rag.selection import select_candidates


SCOPE = libraries.LibraryScope('kb', 'grant', False, (('doc', 'v', 3), ('doc2', 'w', 2)))
SEARCH = dict(tool='search', query='subsidy', anchor='')
NEIGHBORS = dict(tool='neighbors', query='', anchor='v_chunk_0')


def passage(index):
    return dict(id=f'v_chunk_{index}', version_id='v', document_id='doc', index=index, source='policy.md')


def observation(index=0):
    item = passage(index)
    claim = dict(target='subsidy', state='found' if index else 'unverified',
                 text='100 per month' if index else 'private excerpt', citations=[item['id']])
    return dict(action=dict(NEIGHBORS if index else SEARCH), observation='insufficient' if index else 'initial',
                started=True, ms=1.25, ok=True, result='sufficient' if index else 'insufficient',
                metadata=[], retrieval=None, added=[item['id']], evidence=[item], claims=[claim])


def placeholder(action, running=False):
    return dict(action=dict(action), ms=None, ok=None, added=[], status='pending' if running else 'unknown',
                result='pending' if running else 'interrupted')


def interrupted(reason='cancelled', ms=12):
    return dict(reason=reason, complete=False, claims=[], evidence=[], cost=dict(ms=ms, generation_tokens=0, fee=0))


def complete():
    steps = [observation(), observation(1)]
    report = dict(reason='sufficient', complete=True, claims=deepcopy(steps[1]['claims']),
                  evidence=[passage(0), passage(1)], cost=dict(calls=2, rewrites=0, ms=5.2, generation_tokens=0, fee=0))
    return dict(status='ok', steps=steps, report=report)


def test_cancel_second_step_recovers_only_known_cost_and_first_claim():
    steps = [observation(), placeholder(NEIGHBORS)]
    facts = dict(status='cancelled', steps=steps, report=interrupted())
    before = deepcopy(facts)
    saved = reconcile(facts, SCOPE)
    assert saved['status'] == 'cancelled' and saved['steps'] == before['steps']
    report = saved['report']
    assert report['reason'] == 'cancelled' and report['complete'] is False
    assert report['claims'] == before['steps'][0]['claims']
    assert report['evidence'] == [passage(0)]
    assert report['cost']['calls'] == 1 and report['cost']['unknown_attempts'] == 1
    assert report['cost']['ms'] == 12
    assert facts == before


@pytest.mark.parametrize('pending', [True, False])
def test_restart_keeps_unknown_elapsed_and_never_promotes_a_claim(pending):
    steps = [placeholder(SEARCH)] if pending else complete()['steps']
    facts = dict(status='unknown', steps=steps, report=interrupted('interrupted', None))
    report = reconcile(facts, SCOPE)['report']
    assert report['complete'] is False and report['reason'] == 'interrupted'
    assert report['cost']['ms'] is None
    assert report['cost']['calls'] == (0 if pending else 2)
    assert report['cost']['unknown_attempts'] == int(pending)
    assert report['claims'] == ([] if pending else steps[-1]['claims'])
    assert report['evidence'] == ([] if pending else [passage(0), passage(1)])


def test_running_and_complete_reports_round_trip():
    running = dict(status='running', steps=[observation(), placeholder(NEIGHBORS, running=True)], report=None)
    for facts in (running, complete()):
        before = deepcopy(facts)
        assert reconcile(facts, SCOPE) == before


def rejected(facts):
    before = deepcopy(facts)
    with pytest.raises(libraries.Unavailable) as captured:
        reconcile(facts, SCOPE)
    assert not captured.value.args
    assert facts == before


@pytest.mark.parametrize('path,value', [
    (('report', 'claims', 0, 'text'), 'replacement excerpt'),
    (('report', 'claims', 0, 'citations'), ['v_chunk_0']),
    (('steps', 0, 'claims', 0, 'citations'), ['v_chunk_1']),
    (('steps', 0, 'claims', 0, 'citations'), ['v_chunk_0', 'v_chunk_0']),
    (('steps', 0, 'claims', 0, 'state'), 'gap'),
    (('steps', 1, 'action', 'anchor'), 'v_chunk_1'),
    (('steps', 0, 'added'), []),
    (('steps', 0, 'ok'), False),
    (('steps', 0, 'started'), 1),
    (('steps', 0, 'ms'), float('inf')),
    (('steps', 0, 'observation'), 'private excerpt'),
    (('steps', 1, 'result'), 'insufficient'),
    (('steps', 1, 'metadata'), [{'version_id': 'other', 'document_id': 'doc'}]),
    (('report', 'evidence'), [passage(1), passage(0)]),
    (('report', 'evidence', 0, 'index'), False),
    (('report', 'cost', 'ms'), -1),
    (('report', 'cost', 'ms'), 1),
    (('report', 'cost', 'calls'), 1),
    (('report', 'cost', 'calls'), 2.0),
    (('report', 'cost', 'rewrites'), 1),
    (('report', 'cost', 'fee'), 1),
    (('report', 'cost', 'generation_tokens'), 1),
    (('report', 'cost', 'unknown_attempts'), 1),
    (('report', 'complete'), False),
    (('report', 'reason'), 'failed'),
    (('status',), 'running'),
    (('status',), 'no_answer'),
    (('status',), 'unknown'),
    (('report',), None),
    (('steps',), []),
])
def test_report_and_step_disagreements_never_return_excerpts(path, value):
    facts = complete()
    parent = facts
    for key in path[:-1]:
        parent = parent[key]
    parent[path[-1]] = value
    rejected(facts)


@pytest.mark.parametrize('item', [
    passage(0), passage(2), passage(3), dict(passage(1), id='v_chunk_01'),
    dict(passage(1), index=True), dict(passage(1), document_id='doc2'),
    dict(passage(1), source='different.md'), dict(passage(1), text='private excerpt'),
    dict(passage(1), version_id='w', document_id='doc2', id='w_chunk_1'),
    dict(passage(1), version_id='old', id='old_chunk_1'),
])
def test_even_matching_rows_must_be_new_in_scope_and_adjacent(item):
    facts = complete()
    step = facts['steps'][1]
    step.update(added=[item['id']], evidence=[item])
    step['claims'][0]['citations'] = [item['id']]
    facts['report'].update(evidence=[passage(0), item], claims=step['claims'])
    rejected(facts)


@pytest.mark.parametrize('status', ['running', 'cancelled', 'unknown', 'error'])
def test_partial_and_live_facts_cannot_hide_corrupt_evidence(status):
    first = observation()
    first['evidence'][0]['document_id'] = 'doc2'
    reasons = {'cancelled': 'cancelled', 'unknown': 'interrupted', 'error': 'revoked'}
    report = None if status == 'running' else interrupted(reasons[status])
    rejected(dict(status=status, steps=[first], report=report))


@pytest.mark.parametrize('change', [dict(claims=observation()['claims']), dict(complete=True),
                                    dict(reason='sufficient'), dict(evidence=[passage(2)]),
                                    dict(cost={'calls': 2, 'ms': 10})])
def test_inconsistent_interruption_cannot_be_silently_repaired(change):
    facts = dict(status='cancelled', steps=[observation(), placeholder(NEIGHBORS)],
                 report=dict(interrupted(), **change))
    rejected(facts)


@pytest.mark.parametrize('change', [dict(action=dict(NEIGHBORS, anchor='w_chunk_0')),
                                    dict(ok=False), dict(ms=0), dict(started=True),
                                    dict(added=['v_chunk_1']), dict(claims=observation()['claims'])])
def test_placeholder_cannot_supply_a_result_or_invent_an_anchor(change):
    pending = dict(placeholder(NEIGHBORS), **change)
    rejected(dict(status='cancelled', steps=[observation(), pending], report=interrupted()))


@pytest.mark.parametrize('started,reason', [(True, 'timeout'), (False, 'budget')])
def test_known_failure_or_skipped_rewrite_is_distinct_from_unknown(started, reason):
    first = observation()
    last = dict(action=dict(SEARCH, query='other'), observation='insufficient', ok=False, result=reason,
                started=started, evidence=[], added=[], claims=first['claims'], metadata=[], ms=0.1)
    report = interrupted(reason)
    report.update(evidence=first['evidence'], claims=first['claims'])
    report['cost'].update(calls=1 + int(started), rewrites=int(started))
    facts = dict(status='error' if started else 'no_answer', steps=[first, last], report=report)
    assert reconcile(facts, SCOPE) == facts
    facts.update(status='error', report=interrupted('failed'))
    restored = reconcile(facts, SCOPE)['report']
    assert restored['cost']['calls'] == 1 + int(started) and restored['cost']['unknown_attempts'] == 0
    assert restored['cost']['rewrites'] == int(started)
    assert restored['claims'] == first['claims']
    last.update(claims=[], added=['v_chunk_1'], evidence=[passage(1)])
    rejected(facts)


def test_budget_can_expire_after_recording_a_successful_step():
    facts = complete()
    facts.update(status='no_answer')
    facts['report'].update(reason='budget', complete=False)
    assert reconcile(facts, SCOPE) == facts


def test_missing_and_malformed_fields_are_unavailable_without_exception_detail():
    for facts in ({}, None, {'status': 'running', 'steps': [None], 'report': None},
                  {'status': 'ok', 'steps': [], 'report': 'private excerpt'}):
        rejected(facts)


def retrieval(*selected):
    pool = [dict(id=key, cosine_distance=0.0) for key in selected]
    pool.append(dict(id='v_chunk_2', cosine_distance=1.9))
    _, selection = select_candidates(pool, pool, top_k=3, min_relevance=0.5)
    stats = dict(retrieval_method='hybrid', rerank_enabled=False, rerank_executed=False, rerank_limit=None)
    return retrieval_facts.capture(dict(selection=selection, stats=stats), None)


def test_repeated_hits_do_not_add_evidence_twice():
    facts = complete()
    first, second = facts['steps']
    first['retrieval'] = retrieval('v_chunk_0')
    second.update(action=dict(SEARCH, query='rewrite'), retrieval=retrieval('v_chunk_0', 'v_chunk_1'))
    facts['report']['cost']['rewrites'] = 1
    assert reconcile(facts, SCOPE) == facts
    second['retrieval'] = retrieval('v_chunk_0')
    rejected(facts)


@pytest.mark.parametrize('damage', ['outside', 'other', 'text', 'metadata', 'shape', 'non_search'])
def test_recheck_selection_including_rejected_candidates_before_returning_steps(damage):
    facts = complete()
    first, second = facts['steps']
    record = first['retrieval'] = retrieval('v_chunk_0')
    chosen, filtered = record['selection']['pool']
    if damage == 'outside':
        filtered['chunk_id'] = 'old_chunk_0'
    elif damage == 'other':
        chosen['chunk_id'] = 'w_chunk_0'
    elif damage == 'text':
        filtered['document'] = 'private excerpt'
    elif damage == 'metadata':
        record['shadow']['private'] = 'private excerpt'
    elif damage == 'shape':
        record['selection'] = None
    else:
        second['retrieval'] = retrieval('v_chunk_1')
    rejected(facts)


def test_metadata_agrees_with_the_anchored_version_and_contains_no_body():
    facts = complete()
    anchor = dict(version_id='v', document_id='doc', filename='policy.md', chunk_count=3)
    last = dict(facts['steps'][-1], action=dict(NEIGHBORS, tool='metadata'), observation='sufficient',
                added=[], evidence=[], metadata=[anchor])
    facts['steps'].append(last)
    facts['report']['cost']['calls'] = 3
    assert reconcile(facts, SCOPE) == facts
    for item in (dict(anchor, version_id='w'), dict(anchor, chunk_count=0), dict(anchor, text='private excerpt')):
        last['metadata'] = [item]
        rejected(facts)


def test_engine_failure_and_interruption_are_distinct_from_budget():
    facts = complete()
    facts['status'] = 'error'
    facts['report'].update(reason='failed', complete=False)
    facts['report']['cost']['unknown_attempts'] = 0
    rejected(facts)
    first, last = facts['steps']
    last.update(ok=False, result='failed', added=[], evidence=[], claims=first['claims'])
    facts.update(status='no_answer')
    facts['report'].update(reason='budget', claims=first['claims'], evidence=first['evidence'])
    rejected(facts)


def test_only_host_interruptions_use_rounded_elapsed_time():
    step = dict(observation(), ok=False, result='failed', claims=[], evidence=[], added=[])
    facts = dict(status='error', steps=[step], report=interrupted('failed', ms=1))
    assert reconcile(facts, SCOPE)['report']['cost']['calls'] == 1
    facts['report']['cost'].update(calls=1, rewrites=0)
    rejected(facts)
    facts['report']['cost']['ms'] = 1.255
    assert reconcile(facts, SCOPE) == facts


def test_recovered_report_must_still_match_its_source_steps():
    facts = dict(status='unknown', steps=[observation(), placeholder(NEIGHBORS)],
                 report=interrupted('interrupted', None))
    restored = reconcile(facts, SCOPE)
    assert reconcile(restored, SCOPE) == restored
    for key, value in [('calls', 2), ('unknown_attempts', 0), ('rewrites', 1)]:
        changed = deepcopy(restored)
        changed['report']['cost'][key] = value
        rejected(changed)


@pytest.mark.asyncio
@pytest.mark.parametrize('status', ['cancelled', 'unknown', 'error'])
async def test_replay_second_dispatch_from_a_fresh_sqlite_session(db, status):
    async with db.session_scope() as sql:
        owner = User(username='researcher', password_hash='x')
        sql.add(owner)
        await sql.flush()
        run = await ResearchRepository(sql).register(owner.id, 'subsidy', {'scope': SCOPE.snapshot()})
        actor, trace = owner.id, run.trace_id

    async def reserve(seq, action):
        async with db.session_scope() as sql:
            assert await ResearchRepository(sql).reserve(actor, trace, seq, action)

    async def record(seq, step):
        async with db.session_scope() as sql:
            assert await ResearchRepository(sql).record(actor, trace, seq, step)

    async def tool(action):
        if action.tool == 'search':
            hit = Passage(**passage(0), text='private excerpt and unrelated body')
            return Observation((hit,), retrieval=retrieval(hit.id))
        if status == 'error':
            raise RuntimeError('private exception')
        raise asyncio.CancelledError

    def assess(*_):
        return Assessment('insufficient', tuple(observation()['claims']), (Action(**NEIGHBORS),))

    worker = run_research('subsidy', tool, assess=assess, reserve=reserve, record=record)
    if status == 'error':
        report = await worker
        report.pop('steps')
    else:
        with pytest.raises(asyncio.CancelledError):
            await worker
        report = interrupted('cancelled', 60000)
    async with db.session_scope() as sql:
        repo = ResearchRepository(sql)
        if status == 'unknown':
            assert await repo.interrupt() == 1
        else:
            assert await repo.finish(actor, trace, status, report)

    async with db.session_scope() as sql:
        facts = await ResearchRepository(sql).read(actor, trace)
    if status == 'unknown':
        assert facts['report'] is None
        facts['report'] = interrupted('interrupted', None)
    before = deepcopy(facts)
    result = reconcile(facts, SCOPE)
    assert facts == before and result['steps'] == before['steps']
    assert result['status'] == status and len(result['steps']) == 2
    report = result['report']
    assert report['complete'] is False and report['claims'] == observation()['claims']
    assert report['evidence'] == [passage(0)]
    assert 'unrelated body' not in str(result) and 'private exception' not in str(result)
    if status == 'error':
        assert report['reason'] == 'failed' and report['cost']['calls'] == 2
    else:
        assert result['steps'][1] == placeholder(NEIGHBORS)
        assert report['cost']['calls'] == report['cost']['unknown_attempts'] == 1
