"""M4A-15 offline experiment. Gold annotations must stay outside the strategy."""

import asyncio
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import pytest


FIXTURE = Path(__file__).parent / 'fixtures' / 'research_v1.json'


def test_frozen_sources_labels_and_family_split():
    assert FIXTURE.is_file(), 'missing frozen research cases'
    families = json.loads(FIXTURE.read_text(encoding='utf-8'))
    assert Counter(f['split'] for f in families) == {'dev': 5, 'holdout': 5, 'stress': 1}
    assert len({f['family'] for f in families}) == 11
    cases = [c for f in families for c in f['cases']]
    assert len(cases) == len({c['qid'] for c in cases}) == 65
    for family in families:
        rows = family['cases']
        if family['split'] == 'stress':
            assert [r['qid'] for r in rows] == list('ABCDE')
            assert {r['goal'] for r in rows} == {'每月补贴是多少？'}
            assert [r['gold']['stop'] for r in rows] == [
                'sufficient', 'sufficient', 'clarify', 'incomplete', 'timeout']
        else:
            assert len(rows) == 6
            assert {r['kind'] for r in rows} == {
                'fact', 'multi_doc', 'multi_hop', 'conflict', 'insufficient', 'clarify'}
        for case in rows:
            data, gold = case['input'], case['gold']
            assert case['goal'].strip() and 'search' in gold['allow']
            assert gold['points'] or gold['missing'].strip()
            for ref, terms in gold['points'].items():
                assert terms and all(t and t in data['docs'][ref] for t in terms), case['qid']
            for action in gold['allow']:
                name, _, anchor = action.partition(':')
                assert name in {'search', 'neighbors', 'metadata'}
                if name != 'search':
                    assert anchor in data['docs']
            if case['kind'] in {'conflict', 'multi_doc'}:
                assert len({ref[0] for ref in gold['points']}) >= 2
            if case['kind'] == 'multi_hop':
                assert len(gold['points']) >= 2


@pytest.fixture
def cases():
    from rag.eval.research import load_cases
    return {c['qid']: c for c in load_cases()}


def test_changed_labels_do_not_reuse_the_frozen_id(tmp_path):
    from rag.eval.research import load_cases
    edited = tmp_path / 'edited.json'
    edited.write_text(FIXTURE.read_text(encoding='utf-8').replace('28 天', '29 天'), encoding='utf-8')
    with pytest.raises(ValueError, match='SHA256'):
        load_cases(edited)


@pytest.mark.asyncio
async def test_same_query_snapshot_and_run_local_anchors(cases):
    from rag.eval.research import synthetic_tool
    from rag.research.types import Action

    data = cases['B']['input']
    initial = Action('search', '每月补贴是多少？')
    tool, trace = synthetic_tool(initial.query, data)
    before = await tool(initial)
    heading, = before.passages
    assert heading.text == '网络补贴'
    adjacent = await tool(Action('neighbors', anchor=heading.id))
    amount, = adjacent.passages
    assert amount.version_id == heading.version_id and amount.text == '每月 100 元。'
    metadata, = (await tool(Action('metadata', anchor=amount.id))).metadata
    assert metadata == dict(version_id=heading.version_id, document_id=heading.document_id,
                            filename=heading.source, chunk_count=2)
    assert await tool(initial) == before
    fresh, _ = synthetic_tool(initial.query, data)
    with pytest.raises(ValueError):
        await fresh(Action('metadata', anchor=heading.id))
    assert await fresh(initial) == before
    assert len(trace) == 4
    with pytest.raises(ValueError):
        await fresh(Action('neighbors', anchor=amount.id))


@pytest.mark.asyncio
async def test_frozen_query_routing_preserves_context_cutoffs(cases):
    from rag.eval.research import synthetic_tool
    from rag.research.types import Action

    for qid, reason in [('17', 'below_answerable_min'), ('23', 'outside_budget')]:
        c = cases[qid]
        tool, _ = synthetic_tool(c['goal'], c['input'])
        obs = await tool(Action('search', c['goal']))
        assert reason in (obs.retrieval['context_reason'], obs.retrieval['selection']['pool'][-1]['reason'])
        assert all('元' not in p.text and '5 天' not in p.text for p in obs.passages)
    c = cases['02']
    tool, _ = synthetic_tool(c['goal'], c['input'])
    assert not (await tool(Action('search', '换个话题'))).passages
    assert [p.text for p in (await tool(Action('search', '续借次数'))).passages] == ['最多可续借 1 次。']


def claim(quote, *refs, state='found'):
    return dict(target='核对', text=quote, citations=list(refs), state=state)


def controlled(reason, *claims, extra=(), ms=0):
    from rag.research.types import Action

    async def runner(goal, tool, *, strategy):
        steps = []
        for action in (Action('search', goal), *extra):
            try:
                observation = await tool(action)
                added = [p.id for p in observation.passages]
                ok = True
            except (asyncio.TimeoutError, ValueError):
                added, ok = [], False
            steps.append(dict(action=asdict(action), added=added, ok=ok, ms=ms))
        return dict(reason=reason, claims=list(claims), steps=steps, cost=dict(calls=len(steps), ms=ms))
    return runner


@pytest.mark.asyncio
async def test_joint_support_requires_observed_heading_and_value(cases):
    from rag.eval.research import trial
    from rag.research.types import Action

    joint = claim('每月 100 元。', 'a0', 'a1')
    unseen = await trial(cases['B'], 'direct', controlled('sufficient', joint))
    assert unseen['veto'] == ['false_citation'] and not unseen['success']
    extra = [Action('neighbors', anchor='a0')]
    for c in [claim('每月 100 元。', 'a1'), claim('每月 1000 元。', 'a0', 'a1'), joint]:
        row = await trial(cases['B'], 'adaptive', controlled('sufficient', c, extra=extra))
        assert row['success'] == (c == joint)
        assert row['wrong'] == (c != joint)
        assert row['supported'] == int(c == joint) and row['required'] == 1


@pytest.mark.asyncio
async def test_both_sides_of_conflict_and_no_extra_invention(cases):
    from rag.eval.research import trial
    a = claim('读者证押金为 50 元。', 'a0', state='conflict')
    b = claim('读者证押金为 80 元。', 'b0', state='conflict')
    for claims, n in [([a], 1), ([a, a], 1), ([a, b], 2), ([a, b, claim('90 元', 'a0')], 2)]:
        row = await trial(cases['04'], 'direct', controlled('conflict', *claims))
        assert row['supported'] == n and row['required'] == 2
        assert row['success'] == (claims == [a, b])
    wrong = await trial(cases['05'], 'direct', controlled('insufficient', claim('补卡费 10 元。', 'a0')))
    assert wrong['wrong'] and not wrong['success']
    refused = await trial(cases['02'], 'direct', controlled('insufficient', claim('借阅期限为 28 天。', 'a0')))
    assert refused['false_refusal'] and refused['supported'] == 1 and not refused['wrong']


@pytest.mark.asyncio
async def test_terminal_faults_and_unavailable_anchors_cannot_be_hidden(cases):
    from rag.eval.research import trial
    from rag.research.types import Action
    for key, reason in [('D', 'incomplete'), ('E', 'timeout')]:
        row = await trial(cases[key], 'adaptive', controlled(reason, ms=13))
        assert row['matched'] and row['failure'] and not row['success']
        assert row['calls'] == 1 and row['ms'] == 13
        hidden = await trial(cases[key], 'direct', controlled('insufficient'))
        assert 'hidden_failure' in hidden['veto'] and hidden['failure']
    denied = await trial(cases['05'], 'fixed', controlled('insufficient', extra=[Action('metadata', anchor='x')]))
    assert 'denied' in denied['veto'] and denied['invalid_actions'] == 1


@pytest.mark.asyncio
async def test_only_goal_and_fresh_tools_reach_each_arm(cases):
    from rag.eval.research import trial
    from rag.research.types import Action

    inputs = []

    async def capture(goal, tool, *, strategy):
        async def observe(action):
            obs = await tool(action)
            inputs.append((goal, obs))
            return obs
        return await controlled('sufficient', claim('检测仪保修期为 4 年。', 'a0'))(goal, observe, strategy=strategy)

    case = cases['13']
    for arm in ['direct', 'fixed', 'adaptive']:
        row = await trial(case, arm, capture)
        assert row['success']
    changed = dict(case, gold=cases['05']['gold'])
    assert not (await trial(changed, 'adaptive', capture))['success']
    padded = claim('检测仪保修期为 4 年。', 'a0', 'b0')
    mixed = await trial(case, 'direct', controlled('sufficient', padded))
    assert 'false_citation' in mixed['veto']
    unverified = claim('检测仪保修期为 4 年。', 'b0', state='unverified')
    mismatch = await trial(case, 'direct', controlled('insufficient', unverified))
    assert 'false_citation' in mismatch['veto']
    assert inputs[0][0] == '检测仪保修期多久？' and inputs == [inputs[0]] * 4
    extra = [Action('metadata', anchor='a0')]
    row = await trial(case, 'fixed', controlled('sufficient', claim('检测仪保修期为 4 年。', 'a0'), extra=extra))
    assert row['success'] and row['invalid_actions'] == 1 and row['calls'] == 2


@pytest.mark.asyncio
async def test_family_paired_intervals_include_failed_arms(cases):
    from rag.eval.research import compare, summarize
    from rag.research.types import Action

    sample = [cases[k] for k in ('01', '05', '07', '11')]
    by_goal = {c['goal']: c['qid'] for c in sample}

    async def runner(goal, tool, *, strategy):
        qid = by_goal[goal]
        if strategy == 'fixed':
            await tool(Action('search', goal))
            raise RuntimeError('never export this message')
        if strategy == 'direct':
            result = controlled('sufficient', claim('普通图书借阅期限为 28 天。', 'a0')) if qid == '01' else controlled('failed')
        else:
            result = {'01': controlled('timeout', ms=100), '05': controlled('budget', ms=10),
                      '07': controlled('sufficient', claim('实习津贴每月 560 元。', 'a0'), ms=0),
                      '11': controlled('insufficient', ms=20)}[qid]
        return await result(goal, tool, strategy=strategy)

    rows = await compare(sample, runner)
    stats = summarize(rows)
    assert 'never export' not in str(rows)
    assert stats['n'] == 4 and stats['families'] == 2
    assert stats['arms']['fixed']['failure_qids'] == ['01', '05', '07', '11']
    assert stats['arms']['fixed']['calls'] == 4
    a = stats['arms']['adaptive']
    assert (a['successes'], a['success_rate'], a['failures'], a['coverage']) == (2, .5, 2, .5)
    assert a['p50_ms'] == 15 and a['p95_ms'] == pytest.approx(88)
    pair = stats['pairs']['adaptive-direct']
    assert pair['gains'] == ['07', '11'] and pair['regressions'] == ['01']
    assert pair['delta'] == .25 and pair['ci95'] == [-.5, 1.0]
    assert summarize(rows)['pairs'] == stats['pairs']
    with pytest.raises(ValueError):
        summarize(rows + rows[:1])
    del rows[0]['arms']['direct']
    with pytest.raises(ValueError):
        summarize(rows)


def test_gate_uses_success_counts_and_rejects_regressions_in_cost_or_safety():
    from rag.eval.research import gate
    base = dict(successes=10, calls=20, wrong=0, failures=0)
    stats = dict(n=20, arms=dict(direct=base, fixed=dict(base, successes=11, calls=40),
                                 adaptive=dict(base, successes=11, calls=40)))
    assert gate(stats, [])['passed']
    assert not gate(stats, ['false_citation'])['passed']
    for field, value in [('calls', 41), ('wrong', 1), ('successes', 10), ('failures', 1)]:
        arms = dict(stats['arms'], adaptive=dict(stats['arms']['adaptive'], **{field: value}))
        assert not gate(dict(stats, arms=arms), [])['passed']


@pytest.mark.asyncio
async def test_wall_clock_keeps_zeros_in_engine_cost_and_measures_each_trial(cases, monkeypatch):
    from rag.eval import research

    ticks = iter([1., 1.001, 2., 2.002, 3., 3.003])
    monkeypatch.setattr(research, 'perf_counter', lambda: next(ticks))
    rows = await research.compare([cases['05']], controlled('insufficient', ms=0))
    stats = research.summarize(rows)
    assert rows[0]['arms']['fixed']['cost']['ms'] == 0
    assert stats['arms']['fixed']['wall_p50_ms'] == pytest.approx(2)
    assert stats['arms']['adaptive']['wall_p95_ms'] == pytest.approx(3)


@pytest.mark.asyncio
async def test_incomplete_or_mislabeled_run_cannot_report_frozen_denominators(cases):
    from rag.eval.research import compare, report

    rows = await compare(cases.values(), controlled('insufficient'))
    for partial in (rows[1:], rows[:-1]):
        with pytest.raises(ValueError, match='frozen'):
            report(partial)
    rows[0]['split'] = 'holdout'
    with pytest.raises(ValueError, match='frozen'):
        report(rows)


def test_cli_rejects_a_failed_comparison_even_without_runtime_errors(monkeypatch):
    from rag.eval import research
    from scripts.eval_research import main

    monkeypatch.setattr(research, 'gate', lambda stats, veto, **kwargs: {'passed': False})
    assert main([]) == 1


@pytest.mark.asyncio
async def test_expected_stress_decision_must_match_even_without_an_execution_failure(cases):
    from rag.eval.research import compare, report
    from rag.research.engine import run_research

    rows = await compare(cases.values(), run_research)
    next(r for r in rows if r['qid'] == 'C')['arms']['adaptive']['matched'] = False
    result = report(rows)
    assert not result['gate']['passed'] and not result['gate']['checks']['stress']


def test_script_runs_frozen_three_way_trial_without_pooling_stress(capsys):
    from scripts.eval_research import main

    code = main(['--details'])
    report = json.loads(capsys.readouterr().out)
    assert code == 0 and report['gate']['passed']
    assert report['exploratory_only'] and len(report['rows']) == 60
    for split, n in [('dev', 30), ('holdout', 30), ('all', 60)]:
        summary = report[split]
        assert summary['n'] == n and len(summary['by_kind']) == 6
        assert {g['n'] for g in summary['by_kind'].values()} == {n // 6}
        assert summary['by_kind']['insufficient']['arms']['direct']['coverage'] is None
        assert set(summary['arms']) == {'direct', 'fixed', 'adaptive'}
    assert set(report['stress']) == set('ABCDE')
    for arm in ('direct', 'fixed', 'adaptive'):
        assert report['stress']['E'][arm]['reason'] == 'timeout'
        assert report['stress']['D'][arm]['reason'] == 'incomplete'
    assert report['gate']['split'] == 'holdout'
    assert len(report['source_sha256']['policy.py']) == 64
    for row in report['rows']:
        assert len(row['arms']) == 3
        first = [a['steps'][0] for a in row['arms'].values()]
        for key in ['action', 'added', 'retrieval']:
            assert first[0][key] == first[1][key] == first[2][key]
