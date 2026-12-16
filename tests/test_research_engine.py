import asyncio
from copy import deepcopy

import pytest


@pytest.fixture
def engine():
    from rag.research import engine
    return engine


@pytest.mark.asyncio
@pytest.mark.parametrize('strategy,calls', [('direct', 1), ('fixed', 3), ('adaptive', 2)])
async def test_same_input_changes_only_the_decision(engine, strategy, calls):
    from rag.research.types import Action, Assessment, Observation, Passage
    seen = []

    async def tool(action):
        seen.append(action)
        if action.tool == 'search':
            return Observation((Passage('a', 'v', 0, '补贴'),), retrieval={'selection': {'pool': []}})
        if action.tool == 'neighbors':
            return Observation((Passage('b', 'v', 1, '100 元'),))
        return Observation(metadata=({'version_id': 'v'},))

    def assess(goal, passages, metadata):
        if len(passages) < 2:
            return Assessment('insufficient', options=(Action('neighbors', anchor='a'),))
        return Assessment('sufficient', ({'target': goal, 'state': 'found', 'text': '100 元', 'citations': ['b']},))

    report = await engine.run_research('每月补贴', tool, strategy=strategy, assess=assess)
    assert report['cost']['calls'] == len(seen) == calls
    assert report['complete'] is (strategy != 'direct')
    assert report['steps'][0]['retrieval']['selection']['pool'] == []
    if strategy != 'direct':
        assert report['steps'][1]['added'] == ['b']
        assert report['claims'][0]['citations'] == ['b']


@pytest.mark.asyncio
async def test_duplicate_action_and_unseen_target_never_execute(engine):
    from rag.research.types import Action, Assessment, Observation

    async def tool(action):
        assert action == Action('search', '原题')
        return Observation()

    for action, reason in [(Action('search', ' 原题 '), 'no_progress'),
                           (Action('neighbors', anchor='unknown'), 'failed')]:
        result = await engine.run_research('原题', tool, assess=lambda *_: Assessment('insufficient', options=(action,)))
        assert result['cost']['calls'] == 1 and result['reason'] == reason


@pytest.mark.asyncio
@pytest.mark.parametrize('failure', ['timeout', 'failed', 'incomplete'])
async def test_failure_retains_first_observation_and_charges_attempt(engine, failure):
    from rag.research.types import Action, Assessment, Observation, Passage

    async def tool(action):
        if action.tool == 'search':
            return Observation((Passage('a', 'v', 0, '一条依据'),))
        if failure == 'timeout':
            await asyncio.sleep(10)
        if failure == 'failed':
            raise RuntimeError('private exception')
        return Observation(incomplete=True)

    decision = Assessment('insufficient', options=(Action('neighbors', anchor='a'),))
    result = await engine.run_research('原题', tool, assess=lambda *_: decision, budget=engine.Budget(tool_seconds=.05))
    assert result['reason'] == failure and not result['complete']
    assert result['cost']['calls'] == 2 and result['evidence'][0]['id'] == 'a'
    assert result['steps'][1]['started'] is True
    assert result['steps'][1]['evidence'] == []
    assert 'private exception' not in str(result)


@pytest.mark.asyncio
async def test_budget_and_untrusted_choice(engine):
    from rag.research.types import Action, Assessment, Observation
    seen = []

    async def tool(action):
        seen.append(action.query)
        return Observation()

    def assess(*_):
        return Assessment('insufficient', options=(Action('search', str(len(seen))), Action('search', 'alternative')))

    result = await engine.run_research('q', tool, assess=assess)
    assert seen == ['q', '1', '2'] and result['reason'] == 'budget'
    result = await engine.run_research('q', tool, assess=assess, choose=lambda options: Action('search', 'unlisted'))
    assert seen[-1] == 'q' and result['reason'] == 'failed'


@pytest.mark.asyncio
async def test_invented_citation_cannot_finish(engine):
    from rag.research.types import Assessment, Observation

    async def tool(action):
        return Observation()

    claim = {'target': 'x', 'text': 'x', 'state': 'found', 'citations': ['not-seen']}
    result = await engine.run_research('q', tool, assess=lambda *_: Assessment('sufficient', (claim,)))
    assert result['reason'] == 'failed' and result['claims'] == []


@pytest.mark.asyncio
@pytest.mark.parametrize('expire_at', [1, 2])
async def test_expired_reservation_is_recorded_without_charging_a_call_or_rewrite(engine, monkeypatch, expire_at):
    from rag.research.types import Action, Assessment, Observation

    now = 0
    monkeypatch.setattr(engine, 'monotonic', lambda: now)
    reserved, invoked, recorded = [], [], []

    async def reserve(seq, action):
        nonlocal now
        reserved.append((seq, action))
        if seq == expire_at:
            now = 61

    async def tool(action):
        invoked.append(action.query)
        return Observation()

    async def record(seq, step):
        recorded.append((seq, deepcopy(step)))

    decision = Assessment('insufficient', options=(Action('search', 'rewrite'),))
    result = await engine.run_research('q', tool, assess=lambda *_: decision, reserve=reserve, record=record)
    assert result['reason'] == 'budget' and not result['complete']
    assert invoked == (['q'] if expire_at == 2 else [])
    assert result['cost']['calls'] == len(invoked) and result['cost']['rewrites'] == 0
    assert recorded == list(enumerate(result['steps'], 1))
    assert reserved == [(seq, step['action']) for seq, step in recorded]
    seq, last = recorded[-1]
    assert seq == expire_at and last['started'] is False and last['ok'] is False
    assert last['result'] == 'budget' and last['added'] == last['evidence'] == last['claims'] == []


@pytest.mark.asyncio
@pytest.mark.parametrize('stage', ['assess', 'choose', 'record'])
async def test_deadline_includes_decision_and_final_record(engine, monkeypatch, stage):
    from rag.research.types import Action, Assessment, Observation, Passage

    now = 0
    monkeypatch.setattr(engine, 'monotonic', lambda: now)
    records = []

    async def tool(action):
        return Observation((Passage('a', 'v', 0, 'excerpt'),))

    def assess(*_):
        nonlocal now
        if stage == 'assess':
            now = 61
        if stage == 'choose':
            return Assessment('insufficient', options=(Action('search', 'a'), Action('search', 'b')))
        return Assessment('sufficient', (dict(target='q', state='found', text='excerpt', citations=['a']),))

    def choose(options):
        nonlocal now
        now = 61
        return options[0]

    async def record(seq, step):
        nonlocal now
        records.append(deepcopy(step))
        if stage == 'record':
            now = 61

    result = await engine.run_research('q', tool, assess=assess, choose=choose, record=record)
    assert result['reason'] == 'budget' and not result['complete']
    assert result['cost']['calls'] == 1 and result['cost']['ms'] == 61000
    assert records == result['steps'] and len(records) == 1
    assert records[0]['started'] is True
    if stage == 'record':
        assert records[0]['ok'] is True and records[0]['claims'] == result['claims']
    else:
        assert records[0]['result'] == 'budget' and not records[0]['ok']
        assert result['claims'] == result['evidence'] == []


@pytest.mark.asyncio
@pytest.mark.parametrize('failure', ['passage', 'metadata', 'reused_metadata', 'assessment', 'choice'])
async def test_failed_batch_cannot_change_previous_claims_or_evidence(engine, failure):
    from rag.research.types import Action, Assessment, Observation, Passage

    first = Passage('a', 'v', 0, 'known')
    prior = dict(target='q', state='unverified', text='known', citations=['a'])
    version = {'version_id': 'v', 'source': 'original'}

    async def tool(action):
        if action.tool == 'search':
            return Observation((first,), metadata=(version,))
        batch = (Passage('b', 'v', 1, 'new'),)
        if failure == 'passage':
            batch += (Passage('a', 'v', 0, 'changed'),)
        if failure == 'reused_metadata':
            version['source'] = 'changed'
            return Observation(batch, metadata=(version,))
        meta = ({'version_id': 'v', 'source': 'changed'},) if failure == 'metadata' else ()
        return Observation(batch, metadata=meta)

    def assess(goal, passages, metadata):
        if len(passages) == 1:
            return Assessment('insufficient', (prior,), (Action('neighbors', anchor='a'),))
        if failure == 'assessment':
            metadata[0]['source'] = 'changed'
            raise ValueError('invalid assessment')
        claim = dict(target=goal, state='found', text='new', citations=['b'])
        if failure == 'choice':
            return Assessment('insufficient', (claim,), (Action('metadata', anchor='missing'),))
        return Assessment('sufficient', (claim,))

    result = await engine.run_research('q', tool, assess=assess)
    assert result['reason'] == 'failed' and result['cost']['calls'] == 2
    assert [p['id'] for p in result['evidence']] == ['a']
    assert result['claims'] == [prior]
    assert result['steps'][0]['metadata'] == [{'version_id': 'v', 'source': 'original'}]
    bad = result['steps'][1]
    assert bad['started'] is True and bad['ok'] is False
    assert bad['added'] == bad['evidence'] == bad['metadata'] == []
    assert bad['claims'] == [prior]


@pytest.mark.asyncio
@pytest.mark.parametrize('state,text,refs', [
    ('found', 'invented', ['a']), ('found', 'other', ['a']), ('conflict', 'other', ['a']),
    ('unverified', 'other', ['a']), ('found', ' ', ['a']), ('found', None, ['a']),
    ('found', 'exact', 'a'), ('found', 'exact', ['a', 'a']), ('unknown', 'exact', ['a']),
])
async def test_quote_and_claim_shape_must_match_the_cited_passages(engine, state, text, refs):
    from rag.research.types import Assessment, Observation, Passage

    async def tool(action):
        return Observation((Passage('a', 'v', 0, 'exact quote'), Passage('b', 'v', 1, 'other')))

    claim = dict(target='q', state=state, text=text, citations=refs)
    reason = 'sufficient' if state == 'found' else 'insufficient'
    result = await engine.run_research('q', tool, assess=lambda *_: Assessment(reason, (claim,)))
    assert result['reason'] == 'failed' and not result['complete']
    assert result['claims'] == result['steps'][0]['claims'] == []


@pytest.mark.asyncio
async def test_record_contains_full_claims_and_only_new_evidence_without_passage_text(engine):
    from rag.research.types import Action, Assessment, Observation, Passage

    heading = Passage('a', 'v', 0, 'title', 'file', 'doc')
    amount = Passage('b', 'v', 1, '100 yuan. Extra text.', 'file', 'doc')
    records = []

    async def tool(action):
        return Observation((heading,) if action.tool == 'search' else (heading, amount, amount))

    def assess(goal, passages, metadata):
        if len(passages) == 1:
            partial = dict(target=goal, state='unverified', text='title', citations=['a'])
            return Assessment('insufficient', (partial,), (Action('neighbors', anchor='a'),))
        return Assessment('sufficient', (dict(target=goal, state='found', text='100 yuan.', citations=['a', 'b']),))

    async def record(seq, step):
        records.append(deepcopy(step))

    result = await engine.run_research('q', tool, assess=assess, record=record)
    assert result['complete'] and records == result['steps']
    first, second = records
    assert first['claims'] == [dict(target='q', state='unverified', text='title', citations=['a'])]
    assert second['claims'] == result['claims'] == [
        dict(target='q', state='found', text='100 yuan.', citations=['a', 'b'])]
    assert first['started'] is second['started'] is True
    assert first['added'] == ['a'] and second['added'] == ['b']
    assert first['evidence'] == [dict(id='a', version_id='v', index=0, source='file', document_id='doc')]
    assert second['evidence'] == [dict(id='b', version_id='v', index=1, source='file', document_id='doc')]
    assert result['evidence'] == first['evidence'] + second['evidence']


@pytest.mark.asyncio
@pytest.mark.parametrize('fail_at,error_type', [
    ('reserve', OSError), ('record', OSError), ('reserve', asyncio.TimeoutError),
    ('record', asyncio.TimeoutError), ('cancel', asyncio.CancelledError),
])
async def test_callback_failures_and_worker_cancellation_leave_recovery_to_host(engine, fail_at, error_type):
    from rag.research.types import Assessment, Observation

    events, error = [], error_type(fail_at)

    async def reserve(seq, action):
        events.append('reserve')
        if fail_at == 'reserve':
            raise error

    async def tool(action):
        events.append('tool')
        if fail_at == 'cancel':
            raise error
        return Observation()

    async def record(seq, step):
        events.append('record')
        if fail_at == 'record':
            raise error

    with pytest.raises(error_type) as caught:
        await engine.run_research('q', tool, assess=lambda *_: Assessment('clarify'), reserve=reserve, record=record)
    if fail_at != 'cancel':
        assert caught.value is error
    assert events == {'reserve': ['reserve'], 'cancel': ['reserve', 'tool'],
                      'record': ['reserve', 'tool', 'record']}[fail_at]


@pytest.mark.asyncio
@pytest.mark.parametrize('limits,expected', [({'calls': 0}, 0), ({'calls': 1}, 1), ({'rewrites': 0}, 1)])
async def test_call_limit_does_not_emit_an_unreserved_step(engine, limits, expected):
    from rag.research.types import Action, Assessment, Observation

    events = []

    async def reserve(seq, action):
        events.append(('reserve', seq))

    async def tool(action):
        return Observation()

    async def record(seq, step):
        events.append(('record', seq))

    decision = Assessment('insufficient', options=(Action('search', 'rewrite'),))
    result = await engine.run_research('q', tool, budget=engine.Budget(**limits), assess=lambda *_: decision,
                                       reserve=reserve, record=record)
    assert events == [('reserve', 1), ('record', 1)] * expected
    assert result['reason'] == 'budget' and len(result['steps']) == result['cost']['calls'] == expected


@pytest.mark.asyncio
async def test_tool_timeout_before_dispatch_does_not_count_as_started(engine):
    async def tool(action):
        pytest.fail('unexpected dispatch')

    result = await engine.run_research('q', tool, budget=engine.Budget(tool_seconds=0))
    assert result['reason'] == 'timeout' and result['cost']['calls'] == 0
    assert result['steps'][0]['started'] is False
