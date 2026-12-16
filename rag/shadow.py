'''Read-only M3C-14 diagnostics for an already selected, single-basis group.'''

from .answerability import (
    BASIS_COSINE,
    BASIS_NONE,
    BASIS_RERANK,
    REASON_NO_RESULTS,
    REASON_NO_SIGNAL,
    extract_signals,
)

POLICY_VERSION = 'shadow-v1'


def assess_shadow(scores: list[float], basis: str) -> dict:
    '''Pass []/cosine for an empty pool, []/none for hits without a signal.

    The caller takes the first 20 ranks before filtering cosine signals, or
    supplies all actual rerank scores. Context use is a separate observation.
    '''
    return assess_band(scores, basis, width_factor=1.0)


def assess_band(scores: list[float], basis: str, *, width_factor: float) -> dict:
    '''Same rule for offline width sweeps. Zero is the binary control.'''
    if type(width_factor) not in (int, float) or not 0 <= width_factor <= 2:
        raise ValueError('invalid gray width factor')

    result = {
        'policy_version': POLICY_VERSION,
        'basis': BASIS_NONE,
        'classification': 'uncertain',
        'reason': 'invalid_basis',
        'n_scored': 0,
        'metric': None,
        'value': None,
        'thresholds': {},
    }
    if basis == BASIS_COSINE:
        metric, center, half_width, minimum = 'gap_bg', 0.032, 0.005, 4
    elif basis == BASIS_RERANK:
        metric, center, half_width, minimum = 'top1', 0.79, 0.05, 1
    else:
        if basis == BASIS_NONE and not scores:
            result['reason'] = REASON_NO_SIGNAL
        return result

    lower = round(center - half_width * width_factor, 12)
    upper = round(center + half_width * width_factor, 12)
    result.update(basis=basis, metric=metric,
                  thresholds={'lower': lower, 'upper': upper, 'min_scores': minimum})
    if any(type(score) not in (int, float) or not 0 <= score <= 1 for score in scores):
        result['reason'] = 'invalid_scores'
        return result
    result['n_scored'] = len(scores)
    if not scores:
        result.update(classification='unanswerable', reason=REASON_NO_RESULTS)
        return result
    if len(scores) < minimum:
        result['reason'] = 'insufficient_scores'
        return result

    signals = extract_signals(scores, basis)
    # Keep decimal boundaries stable after subtraction (e.g. 0.827 - 0.800).
    value = round(signals.gap_bg, 12) if basis == BASIS_COSINE else signals.top1
    result['value'] = value
    if value < lower:
        result.update(classification='unanswerable', reason='below_threshold')
    elif value >= upper:
        result.update(classification='answerable', reason='above_threshold')
    else:
        result['reason'] = 'gray_zone'
    return result
