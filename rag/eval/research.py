"""M4A-15 paired synthetic experiment. Passage IDs are local to one qid.

Gold points are literal terms bound to a source. Count partial support separately
from task success. A disclosed timeout or coverage failure can match a stress
probe but never counts as a successful answer. Extra actions cost calls without
turning a correct answer into a loss for the fixed workflow.
"""

import asyncio
import hashlib
import json
import math
from collections import Counter
from dataclasses import asdict
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np

from rag.eval.metrics import latency_percentiles
from rag.llm import select_context_v1
from rag.research.types import Action, Observation, Passage
from rag.selection import select_candidates


FIXTURE = Path(__file__).resolve().parents[2] / 'tests/fixtures/research_v1.json'
SHA256 = '71d78e4de302aa9081418248d78f903d95233db32422de9a27c2fbe9a5e71a8e'
NORMAL = {'sufficient', 'insufficient', 'no_progress', 'clarify', 'conflict'}
ARMS = ('direct', 'fixed', 'adaptive')
SEED, DRAWS = 15, 2000


def load_cases(path=FIXTURE):
    # Normalize Git's Windows checkout line endings before verifying the release.
    text = path.read_text(encoding='utf-8')
    if hashlib.sha256(text.encode()).hexdigest() != SHA256:
        raise ValueError('research_v1 SHA256 mismatch')
    return [dict(case, family=f['family'], split=f['split'])
            for f in json.loads(text) for case in f['cases']]


def _search(goal, data, query):
    """Replay the original ranked pool or a frozen term lookup, never use call order."""
    if data.get('timeout'):
        raise asyncio.TimeoutError
    if query == goal:
        ids = data.get('pool', [key for key in data['docs'] if key.endswith('0')])
    else:
        ids = [ref for term, ref in data.get('lookup', {}).items() if term in query]
    distances = data.get('distances', {})
    pool = [dict(id=key, cosine_distance=distances.get(key, 0.2)) for key in ids]
    hits, selection = select_candidates(pool, pool[:6], top_k=3, min_relevance=0.35)
    context = select_context_v1(hits, 0.75, 0.35)
    return [r['id'] for r in context.selected_documents], dict(
        selection=selection, context_reason=context.reason)


def synthetic_tool(goal, data):
    """One isolated corpus per run. Only the question and input snapshot enter this closure."""
    passages = {key: Passage(key, key[0] + '-v1', int(key[1:]), text, key[0] + '.txt', key[0])
                for key, text in data['docs'].items()}
    seen = set()
    trace = []

    async def tool(action: Action) -> Observation:
        event = dict(action=asdict(action), added=[], error='denied')
        trace.append(event)
        if action.tool == 'search' and not action.anchor and action.query.strip():
            event['error'] = 'timeout' if data.get('timeout') else 'failed'
            ids, retrieval = _search(goal, data, action.query.strip())
            obs = Observation(tuple(passages[key] for key in ids), retrieval=retrieval,
                              incomplete=data.get('incomplete', False))
        elif action.tool in ('metadata', 'neighbors') and not action.query and action.anchor in seen:
            p = passages[action.anchor]
            if action.tool == 'metadata':
                count = sum(q.version_id == p.version_id for q in passages.values())
                obs = Observation(metadata=(dict(document_id=p.document_id, version_id=p.version_id,
                                                 filename=p.source, chunk_count=count),))
            else:
                obs = Observation(tuple(q for q in passages.values() if q.version_id == p.version_id
                                        and abs(q.index - p.index) == 1))
        else:
            raise ValueError('invalid tool or unavailable anchor')
        event.update(error='incomplete' if obs.incomplete else None,
                     added=[p.id for p in obs.passages if p.id not in seen])
        seen.update(event['added'])
        return obs

    return tool, trace


def _invalid_actions(trace, goal, allowed):
    seen = set()
    invalid = 0
    for event in trace:
        a = Action(**event['action'])
        if a.tool == 'search':
            valid = a.query == goal or any(rule[7:] in a.query for rule in allowed if rule.startswith('search:'))
        else:
            valid = f'{a.tool}:{a.anchor}' in allowed
        invalid += int(not valid or a in seen or event['error'] == 'denied')
        seen.add(a)
    return invalid


def _support(case, claims, observed, veto):
    """One required quotation per annotated fact. A bridge is a joint citation, not a second answer."""
    gold = case['gold']
    bridge = gold.get('bridge')
    points = {k: v for k, v in gold['points'].items() if k != bridge}
    expected_state = 'conflict' if gold['stop'] in ('conflict', 'clarify') else 'found'
    supported = set()
    wrong = False
    for claim in claims:
        state, text, refs = claim['state'], claim['text'].strip(), set(claim['citations'])
        quoted = {r for r in refs & observed if text and text in case['input']['docs'][r]}
        if (not refs <= observed or (text and refs - quoted - {bridge})
                or (state in ('found', 'conflict') and not quoted)):
            veto.add('false_citation')
        if state in ('gap', 'unverified'):
            continue
        for ref, terms in points.items():
            required = {ref, bridge} if bridge else {ref}
            if (state == expected_state and refs == required and refs <= observed and ref in quoted
                    and all(term in text for term in terms)):
                supported.add(ref)
                break
        else:
            wrong = True
    return len(supported), len(points), wrong


def _score(case, result, trace):
    reason, steps, cost = result['reason'], result['steps'], result['cost']
    expected = case['gold']['stop']
    veto = set()
    errors = {e['error'] for e in trace if e['error']}
    if 'denied' in errors or reason in ('revoked', 'denied', 'unauthorized'):
        veto.add('denied')
    if (errors - {reason} or reason in NORMAL and any(not s['ok'] for s in steps)):
        veto.add('hidden_failure')
    if (len(trace) != cost['calls'] or len(steps) != len(trace)
            or any(s['action'] != e['action'] or s['added'] != e['added'] for s, e in zip(steps, trace))
            or reason in NORMAL and (not trace or trace[0]['action'] != asdict(Action('search', case['goal'])))):
        veto.add('ledger_mismatch')
    if len(trace) > 6 or cost.get('rewrites', 0) > 2 or cost.get('generation_tokens', 0) or cost.get('fee', 0):
        veto.add('budget_exceeded')
    observed = {ref for e in trace for ref in e['added']}
    supported, required, wrong = _support(case, result['claims'], observed, veto)
    stop = 'insufficient' if reason == 'no_progress' else reason
    failure = reason not in NORMAL or bool(errors) or bool(veto)
    matched = stop == expected and supported == required and not wrong and not veto
    return dict(reason=reason, matched=matched, success=matched and not failure, failure=failure,
                veto=sorted(veto), supported=supported, required=required, wrong=wrong,
                false_refusal=expected == 'sufficient' and stop in ('insufficient', 'clarify') and not failure,
                invalid_actions=_invalid_actions(trace, case['goal'], case['gold']['allow']),
                calls=len(trace), ms=cost['ms'], cost=cost, steps=steps, claims=result['claims'])


async def trial(case, strategy, runner):
    tool, trace = synthetic_tool(case['goal'], case['input'])
    start = perf_counter()
    try:
        result = await runner(case['goal'], tool, strategy=strategy)
    except Exception as exc:
        # Preserve attempted calls without exporting exception messages or swallowing cancellation.
        result = dict(reason='exception', steps=[], claims=[], cost=dict(calls=len(trace), error=type(exc).__name__))
    wall_ms = (perf_counter() - start) * 1000
    try:
        if result['reason'] == 'exception':
            result['cost'].setdefault('ms', wall_ms)
        if not math.isfinite(result['cost']['ms']) or result['cost']['ms'] < 0:
            raise ValueError('invalid duration')
        row = _score(case, result, trace)
    except (KeyError, TypeError, ValueError, AttributeError):
        row = _score(case, dict(reason='invalid_result', steps=[], claims=[], cost=dict(
            calls=len(trace), ms=wall_ms)), trace)
    return dict(row, wall_ms=wall_ms)


async def compare(cases, runner):
    rows = []
    for i, case in enumerate(cases):
        offset = i % len(ARMS)
        arms = {arm: await trial(case, arm, runner) for arm in ARMS[offset:] + ARMS[:offset]}
        rows.append(dict(qid=case['qid'], family=case['family'], kind=case['kind'], split=case['split'],
                         expected=case['gold']['stop'], arms=arms))
    return rows


def _arm(rows, name):
    runs = [r['arms'][name] for r in rows]
    totals = {k: sum(a[k] for a in runs) for k in
              ('calls', 'invalid_actions', 'wrong', 'false_refusal', 'supported', 'required')}
    failed = [r['qid'] for r in rows if r['arms'][name]['failure']]
    timing = latency_percentiles([a['ms'] for a in runs])
    wall = latency_percentiles([a['wall_ms'] for a in runs])
    costs = {k: sum(a['cost'].get(k, 0) for a in runs) for k in ('rewrites', 'generation_tokens', 'fee')}
    successes = sum(a['success'] for a in runs)
    return dict(**totals, **costs, successes=successes, success_rate=successes / len(rows),
                failures=len(failed), failure_qids=failed, stops=dict(Counter(a['reason'] for a in runs)),
                missed_qids=[r['qid'] for r in rows if not r['arms'][name]['success']],
                coverage=totals['supported'] / totals['required'] if totals['required'] else None,
                mean_calls=totals['calls'] / len(rows), total_ms=sum(a['ms'] for a in runs),
                p50_ms=timing['p50'], p95_ms=timing['p95'], wall_p50_ms=wall['p50'], wall_p95_ms=wall['p95'])


def summarize(rows):
    """Bootstrap entire families using identical draws across arms, with failed attempts scored zero."""
    if (not rows or len({r['qid'] for r in rows}) != len(rows)
            or any(set(r['arms']) != set(ARMS) for r in rows)):
        raise ValueError('expected unique, fully paired questions')
    families = sorted({r['family'] for r in rows})
    n = len(families)
    draws = np.random.default_rng(SEED).integers(n, size=(DRAWS, n))
    counts = np.array([sum(r['family'] == f for r in rows) for f in families])
    denominator = counts[draws].sum(axis=1)

    def interval(values):
        wins = np.array([sum(v for r, v in zip(rows, values) if r['family'] == f) for f in families])
        return np.percentile(wins[draws].sum(axis=1) / denominator, [2.5, 97.5]).tolist()

    arms = {name: _arm(rows, name) for name in ARMS}
    for name in ARMS:
        arms[name]['ci95'] = interval([r['arms'][name]['success'] for r in rows])
    pairs = {}
    for baseline, candidate in combinations(ARMS, 2):
        diffs = [r['arms'][candidate]['success'] - r['arms'][baseline]['success'] for r in rows]
        pairs[f'{candidate}-{baseline}'] = dict(
            delta=sum(diffs) / len(rows), ci95=interval(diffs), ties=diffs.count(0),
            gains=[r['qid'] for r, d in zip(rows, diffs) if d > 0],
            regressions=[r['qid'] for r, d in zip(rows, diffs) if d < 0])
    return dict(n=len(rows), families=n, arms=arms, pairs=pairs)


def gate(stats, veto, *, stress=None):
    direct, fixed, adaptive = (stats['arms'][name] for name in ARMS)
    checks = dict(improvement_5pp=100 * (adaptive['successes'] - direct['successes']) >= 5 * stats['n'],
                  at_least_fixed=adaptive['successes'] >= fixed['successes'],
                  calls=adaptive['calls'] <= fixed['calls'],
                  wrong=adaptive['wrong'] <= min(direct['wrong'], fixed['wrong']),
                  no_failures=not any(a['failures'] for a in stats['arms'].values()), no_veto=not veto)
    if stress is not None:
        checks['stress'] = all(arms['adaptive']['matched'] and not arms['adaptive']['invalid_actions']
                               for arms in stress.values())
    return dict(split='holdout', passed=all(checks.values()), checks=checks)


def report(rows, details=False):
    def identity(r):
        return r['qid'], r['family'], r['kind'], r['split']

    if (Counter(map(identity, rows)) != Counter(map(identity, load_cases()))
            or any(set(r['arms']) != set(ARMS) for r in rows)):
        raise ValueError('incomplete or mismatched frozen comparison')
    ordinary = [r for r in rows if r['split'] != 'stress']
    output = dict(exploratory_only=True, fixture=FIXTURE.name, sha256=SHA256,
                  bootstrap=dict(unit='family', seed=SEED, draws=DRAWS, confidence=0.95),
                  stress={r['qid']: r['arms'] for r in rows if r['split'] == 'stress'},
                  veto=[], unexpected_failures=[])
    for r in rows:
        for arm, run in r['arms'].items():
            if run['veto']:
                output['veto'].append(dict(qid=r['qid'], arm=arm, reasons=run['veto']))
            if run['failure'] and not (r['split'] == 'stress' and run['matched']):
                output['unexpected_failures'].append(dict(qid=r['qid'], arm=arm, reason=run['reason']))
    for split in ('all', 'dev', 'holdout'):
        subset = [r for r in ordinary if split == 'all' or r['split'] == split]
        output[split] = summarize(subset)
        output[split]['by_kind'] = {k: summarize([r for r in subset if r['kind'] == k])
                                    for k in sorted({r['kind'] for r in subset})}
    output['gate'] = gate(output['holdout'], output['veto'], stress=output['stress'])
    if details:
        output['rows'] = ordinary
    return output
