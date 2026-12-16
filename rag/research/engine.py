"""Three policies share the same tool boundary and evidence ledger."""
from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import asdict, dataclass
from time import monotonic

from .types import Action, Assessment, Observation, Passage


@dataclass(frozen=True)
class Budget:
    calls: int = 6
    rewrites: int = 2
    seconds: float = 60
    tool_seconds: float = 20
    generation_tokens: int = 0
    fee: int = 0


class _BudgetExpired(Exception):
    pass


def _milliseconds(start):
    return round((monotonic() - start) * 1000, 3)


def _check_deadline(deadline):
    if monotonic() >= deadline:
        raise _BudgetExpired


async def _invoke(tool, action, step, deadline, tool_deadline):
    # wait_for may cancel a queued coroutine before the tool has ever started.
    _check_deadline(deadline)
    if monotonic() >= tool_deadline:
        raise asyncio.TimeoutError
    step['started'] = True
    return await tool(action)


def _evidence(passage):
    return {k: v for k, v in asdict(passage).items() if k != 'text'}


def _stage(result: Observation, passages, metadata):
    # Publish both maps together only after the policy and its decision validate.
    staged, versions = passages.copy(), metadata.copy()
    added = []
    for passage in result.passages:
        if passage.id not in staged:
            added.append(passage.id)
        if staged.setdefault(passage.id, passage) != passage:
            raise ValueError('evidence changed within a snapshot')
    # Observation is frozen, but the tool can reuse its mutable metadata dictionaries.
    observed = deepcopy(list(result.metadata))
    for item in observed:
        if versions.setdefault(item['version_id'], item) != item:
            raise ValueError('metadata changed within a snapshot')
    return staged, versions, added, observed


def _checked(action, passages):
    if action.tool == 'search' and not action.anchor:
        query = ' '.join(action.query.split())
        if query and len(query) <= 2000 and '\x00' not in query:
            return Action('search', query)
    elif action.tool in ('metadata', 'neighbors') and action.anchor in passages and not action.query:
        return action
    raise ValueError('invalid tool target')


def _validate(assessment, passages):
    if assessment.reason not in ('sufficient', 'insufficient', 'conflict', 'clarify'):
        raise ValueError('invalid observation')
    claims = []
    for claim in assessment.claims:
        target, state, text, ids = claim['target'], claim['state'], claim['text'], claim['citations']
        if (not isinstance(target, str) or not target.strip() or not isinstance(text, str)
                or state not in ('found', 'conflict', 'unverified', 'gap')
                or not isinstance(ids, (list, tuple)) or len(set(ids)) != len(ids)
                or any(not isinstance(key, str) or key not in passages for key in ids)):
            raise ValueError('invalid claim')
        if state == 'gap':
            if text or ids:
                raise ValueError('unexpected evidence for a gap')
        # A joint citation can include a heading or bridge alongside the quoted passage.
        elif not text.strip() or not any(text in passages[key].text for key in ids):
            raise ValueError('quote missing from cited evidence')
        claims.append(dict(target=target, state=state, text=text, citations=list(ids)))
    if assessment.reason == 'sufficient' and (not claims or any(c['state'] != 'found' for c in claims)):
        raise ValueError('incomplete claims')
    return Assessment(assessment.reason, tuple(claims), assessment.options)


def _next(strategy, assessment, passages, seen, choose):
    if strategy == 'direct':
        return None, assessment.reason
    if strategy == 'fixed':
        if not passages or len(seen) >= 3:
            return None, assessment.reason
        return Action('neighbors' if len(seen) == 1 else 'metadata', anchor=next(iter(passages))), None
    if assessment.reason == 'sufficient' or not assessment.options:
        return None, assessment.reason
    candidates = tuple(dict.fromkeys(_checked(a, passages) for a in assessment.options))
    options = tuple(a for a in candidates if a not in seen)
    if not options:
        return None, 'no_progress' if assessment.reason == 'insufficient' else assessment.reason
    choice = choose(options) if choose and len(options) > 1 else options[0]
    if choice not in options:
        raise ValueError('unlisted decision')
    return choice, None


async def run_research(goal, tool, *, strategy='adaptive', budget=Budget(), assess=None, choose=None,
                       reserve=None, record=None):
    """Only the host can supply tools, callbacks, and optional tie-breaking logic.

    Callbacks are outside the tool exception boundary. A failed transaction must stop
    execution, not be reported as a search with no evidence.
    """
    if strategy not in ('direct', 'fixed', 'adaptive'):
        raise ValueError('unknown strategy')
    if assess is None:
        from .policy import assess
    start = monotonic()
    deadline = start + budget.seconds
    passages: dict[str, Passage] = {}
    metadata = {}
    steps = []
    seen = set()
    rewrites = 0
    current = Assessment('insufficient')
    action = _checked(Action('search', goal), passages)
    reason = None
    while reason is None:
        seq = len(steps) + 1
        rewrite = action.tool == 'search' and seq > 1
        if seq > budget.calls or (rewrite and rewrites >= budget.rewrites) or monotonic() >= deadline:
            reason = 'budget'
            break
        if reserve is not None:
            await reserve(seq, asdict(action))

        before = monotonic()
        step = {
            'action': asdict(action), 'observation': current.reason if steps else 'initial',
            'added': [], 'evidence': [], 'metadata': [],
            'ok': False, 'started': False,
        }
        try:
            _check_deadline(deadline)
            tool_deadline = min(deadline, before + budget.tool_seconds)
            result = await asyncio.wait_for(
                _invoke(tool, action, step, deadline, tool_deadline), tool_deadline - before)
            if monotonic() >= tool_deadline:
                raise asyncio.TimeoutError
            seen.add(action)
            staged, versions, added, observed = _stage(result, passages, metadata)
            assessment = assess(goal, tuple(staged.values()), deepcopy(tuple(versions.values())))
            candidate = _validate(assessment, staged)
            _check_deadline(deadline)
            if result.incomplete:
                reason = 'incomplete'
            else:
                action, reason = _next(strategy, candidate, staged, seen, choose)
            evidence = [_evidence(staged[key]) for key in added]
            _check_deadline(deadline)
            step.update(added=added, evidence=evidence, metadata=observed, retrieval=result.retrieval, ok=True)
            passages, metadata, current = staged, versions, candidate
        except (TimeoutError, asyncio.TimeoutError):
            reason = 'timeout'
        except _BudgetExpired:
            reason = 'budget'
        except Exception:
            reason = 'failed'
        rewrites += int(rewrite and step['started'])
        step.update(ms=_milliseconds(before), result=reason or current.reason, claims=deepcopy(list(current.claims)))
        if record is not None:
            await record(seq, step)
        steps.append(step)

    # The final transaction may have used up the budget. Keep its committed step intact.
    evidence = [_evidence(p) for p in passages.values()]
    finished = monotonic()
    if finished >= deadline and reason not in ('failed', 'timeout'):
        reason = 'budget'
    return {'reason': reason, 'complete': reason == 'sufficient', 'claims': list(current.claims),
            'evidence': evidence, 'steps': steps,
            'cost': {'calls': sum(step['started'] for step in steps), 'rewrites': rewrites,
                     'ms': round((finished - start) * 1000, 3), 'generation_tokens': 0, 'fee': 0}}
