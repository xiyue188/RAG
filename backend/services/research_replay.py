'''Reconcile one authorized research snapshot without retrieving or running tools.'''
from __future__ import annotations

import math

from rag.evidence_location import MAX_REPLAY_CANDIDATES
from rag.llm import select_context_v1

from . import libraries, retrieval_facts


_OUTCOMES = {'sufficient', 'insufficient', 'conflict', 'clarify'}
_INCOMPLETE = {'insufficient', 'conflict', 'clarify', 'incomplete', 'budget', 'no_progress'}
_INTERRUPTIONS = {
    'unknown': {'interrupted'},
    'cancelled': {'cancelled', 'interrupted'},
    'error': {'failed', 'revoked', 'interrupted'},
}


def _require(condition):
    if not condition:
        raise libraries.Unavailable


def _elapsed(ms):
    _require(type(ms) in (int, float) and math.isfinite(ms) and ms >= 0)
    return ms


def _check_claims(claims, seen, result):
    _require(isinstance(claims, list))
    for claim in claims:
        _require(claim.keys() == {'target', 'state', 'text', 'citations'})
        target, state, text, ids = claim['target'], claim['state'], claim['text'], claim['citations']
        _require(isinstance(target, str) and target.strip() and isinstance(text, str))
        _require(isinstance(ids, list) and len(ids) == len(set(ids)) and all(key in seen for key in ids))
        if state == 'gap':
            _require(not ids and not text)
        else:
            _require(state in ('found', 'unverified', 'conflict') and ids and text.strip())
    if result == 'sufficient':
        _require(claims and all(c['state'] == 'found' for c in claims))


def _check_action(action, seen):
    _require(action.keys() == {'tool', 'query', 'anchor'} and all(isinstance(v, str) for v in action.values()))
    tool, query, anchor = action['tool'], action['query'], action['anchor']
    if tool == 'search':
        _require(not anchor and query.strip() and len(query) <= 2000 and '\x00' not in query)
    else:
        _require(tool in ('neighbors', 'metadata') and not query and anchor in seen)
    return tool


def _check_retrieval(record, versions, seen, added):
    # A selected hit can still fall below the recorded context threshold or be a repeat.
    pool = record['selection']['pool']
    _require(isinstance(pool, list) and len(pool) <= MAX_REPLAY_CANDIDATES)
    selected = sorted((row for row in pool if row['reason'] == 'selected'), key=lambda row: row['rank'])
    hits = [dict(id=row['chunk_id'], cosine_distance=row['cosine_distance'], rerank_logit=row['rerank_logit'],
                 relevance=row['relevance'] if row['relevance'] is not None else 0.0) for row in selected]
    decision = select_context_v1(hits, record['answerable_min'], record['context_min'])
    ids = [row['id'] for row in decision.selected_documents]
    snapshot = dict(retrieval=record, source_policy='strict', context_chunk_ids=ids,
                    source='documents' if decision.answerable else 'insufficient',
                    top_relevance=decision.top_relevance, score_basis=decision.score_basis,
                    selection_reason=decision.reason)
    candidates = [dict(chunk_id=hit['id'], rank=i, relevance=hit['relevance']) for i, hit in enumerate(hits)]
    _require(retrieval_facts.valid_record(snapshot, candidates, versions=versions))
    _require(added == [key for key in ids if key not in seen])


def _add_evidence(step, seen, documents, sources):
    items, action = step['evidence'], step['action']
    _require(isinstance(items, list) and step['added'] == [item['id'] for item in items])
    anchor = seen.get(action['anchor'])
    metadata = step.get('metadata', [])
    _require(isinstance(metadata, list))
    if action['tool'] == 'metadata':
        _require(not items)
        if metadata:
            version = anchor['version_id']
            expected = dict(version_id=version, document_id=anchor['document_id'], filename=anchor['source'],
                            chunk_count=documents[version][1])
            _require(metadata == [expected] and type(metadata[0]['chunk_count']) is int)
    else:
        _require(metadata == [])
    for item in items:
        _require(item.keys() == {'id', 'document_id', 'version_id', 'source', 'index'})
        version, index, key = item['version_id'], item['index'], item['id']
        doc, count = documents[version]
        _require(item['document_id'] == doc and type(index) is int and 0 <= index < count)
        _require(key == f'{version}_chunk_{index}' and key not in seen)
        source = item['source']
        _require(isinstance(source, str) and source.strip() and sources.setdefault(version, source) == source)
        if anchor:
            _require(version == anchor['version_id'] and abs(index - anchor['index']) == 1)
        seen[key] = item


def _check_placeholder(step, status):
    _require(status == 'running' or status in _INTERRUPTIONS)
    running = status == 'running'
    _require(step == dict(action=step['action'], added=[], ms=None, ok=None,
                          status='pending' if running else 'unknown',
                          result='pending' if running else 'interrupted'))


def _check_steps(steps, status, scope):
    documents = {version: (doc, count) for doc, version, count in scope.documents}
    versions = scope.versions
    seen, sources, claims = {}, {}, []
    calls = rewrites = unknown = 0
    elapsed = 0.0
    previous = 'initial'
    for index, step in enumerate(steps):
        tool = _check_action(step['action'], seen)
        if 'started' not in step:
            _require(index == len(steps) - 1)
            _check_placeholder(step, status)
            unknown += 1
            continue
        _require(step.keys() <= {'action', 'observation', 'started', 'ms', 'ok', 'result', 'metadata',
                                 'retrieval', 'added', 'evidence', 'claims'})
        started, ok, result = step['started'], step['ok'], step['result']
        _require(type(started) is bool and type(ok) is bool and step.get('observation', previous) == previous)
        _require(index == len(steps) - 1 or result in _OUTCOMES)
        elapsed += _elapsed(step['ms'])
        if started:
            calls += 1
            rewrites += int(index > 0 and tool == 'search')
        else:
            _require(result in ('timeout', 'budget'))
        if ok:
            _require(started and (result in _OUTCOMES or result in ('incomplete', 'no_progress')))
            if step.get('retrieval') is not None:
                _require(tool == 'search')
                _check_retrieval(step['retrieval'], versions, seen, step['added'])
            _add_evidence(step, seen, documents, sources)
            claims = step['claims']
            _check_claims(claims, seen, result)
        else:
            _require(result in ('failed', 'timeout', 'budget') and step['claims'] == claims)
            _require(step['added'] == step['evidence'] == step.get('metadata', []) == []
                     and step.get('retrieval') is None)
        previous = result
    counts = dict(calls=calls, rewrites=rewrites, unknown_attempts=unknown)
    return list(seen.values()), claims, counts, elapsed


def _check_report(facts, evidence, claims, counts, elapsed):
    status, report, steps = facts['status'], facts['report'], facts['steps']
    _require(report.keys() == {'reason', 'complete', 'cost', 'claims', 'evidence'})
    reason, cost = report['reason'], report['cost']
    _require(report['complete'] is (status == 'ok'))
    _require(cost.keys() <= {'calls', 'rewrites', 'unknown_attempts', 'ms', 'generation_tokens', 'fee'})
    for key, value in {**counts, 'generation_tokens': 0, 'fee': 0}.items():
        if key in cost:
            _require(type(cost[key]) is int and cost[key] == value)
    # Both layers can report 'failed'. Only the host omits the engine counters.
    interrupted = reason in _INTERRUPTIONS.get(status, ()) and (reason != 'failed' or 'calls' not in cost)
    if cost['ms'] is None:
        _require(interrupted and reason == 'interrupted')
    else:
        # Step durations have three decimal places. Interrupted wall time is rounded to whole ms.
        tolerance = 0.001 * len(steps) + (0.5 if interrupted else 0)
        _require(_elapsed(cost['ms']) + tolerance >= elapsed)

    if 'calls' not in cost:
        _require(interrupted and report['claims'] == report['evidence'] == [])
        return dict(facts, report=dict(report, evidence=evidence, claims=claims, cost={**cost, **counts}))

    _require(report['claims'] == claims and report['evidence'] == evidence)
    _require(all(type(item['index']) is int for item in report['evidence']))
    if interrupted and 'unknown_attempts' in cost:
        return facts
    _require(not counts['unknown_attempts'])
    if status == 'ok':
        _require(reason == 'sufficient')
    elif status == 'no_answer':
        _require(reason in _INCOMPLETE)
    else:
        _require(status == 'error' and reason in ('failed', 'timeout'))
    # Budget may expire between the last committed observation and the next dispatch.
    if reason == 'budget':
        _require(not steps or steps[-1]['result'] not in ('failed', 'timeout'))
    else:
        _require(steps and steps[-1]['result'] == reason)
    return facts


def reconcile(facts: dict, scope: libraries.LibraryScope) -> dict:
    '''Validate all exposed steps, recovering only the host's empty interruption report.'''
    try:
        _require(facts.keys() == {'steps', 'status', 'report'} and isinstance(facts['steps'], list))
        ledger = _check_steps(facts['steps'], facts['status'], scope)
        if facts['status'] == 'running':
            _require(facts['report'] is None)
            return facts
        return _check_report(facts, *ledger)
    except (AttributeError, KeyError, IndexError, TypeError, ValueError, OverflowError):
        raise libraries.Unavailable from None
