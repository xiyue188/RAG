import json

import pytest


@pytest.mark.parametrize('scores,basis,classification,reason', [
    ([], 'cosine', 'unanswerable', 'no_results'),
    ([], 'rerank', 'unanswerable', 'no_results'),
    ([], 'none', 'uncertain', 'no_signal'),
    ([0.99], 'cosine', 'uncertain', 'insufficient_scores'),
    ([0.99, 0.1, 0.1], 'cosine', 'uncertain', 'insufficient_scores'),
    ([0.0] * 4, 'cosine', 'unanswerable', 'below_threshold'),
    ([0.0], 'rerank', 'unanswerable', 'below_threshold'),
    ([0.0, 0.77], 'rerank', 'uncertain', 'gray_zone'),
    ([0.10] * 20 + [0.99], 'rerank', 'answerable', 'above_threshold'),
])
def test_selected_group_only(scores, basis, classification, reason):
    from rag.shadow import assess_shadow

    result = assess_shadow(scores, basis)
    assert result['classification'] == classification
    assert result['reason'] == reason
    assert result['n_scored'] == len(scores)
    assert result['basis'] == basis
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_uses_max_minus_median_of_rest_without_mutating_the_group_or_sharing_state():
    from rag.shadow import assess_shadow

    scores = [0.7, 0.832, 0.8, 0.82, 0.8]
    result = assess_shadow(scores, 'cosine')
    assert scores == [0.7, 0.832, 0.8, 0.82, 0.8]
    assert result == {
        'policy_version': 'shadow-v1', 'basis': 'cosine', 'n_scored': 5,
        'metric': 'gap_bg', 'value': pytest.approx(0.032),
        'thresholds': {'lower': 0.027, 'upper': 0.037, 'min_scores': 4},
        'classification': 'uncertain', 'reason': 'gray_zone',
    }
    result['thresholds'].clear()
    assert assess_shadow(scores[::-1], 'cosine')['thresholds']['lower'] == 0.027


@pytest.mark.parametrize('top,rerank,expected', [
    (0.82699, 0.73999, 'unanswerable'),
    (0.827, 0.74, 'uncertain'),
    (0.83699, 0.83999, 'uncertain'),
    (0.837, 0.84, 'answerable'),
])
def test_left_closed_right_open_gray_band_for_each_metric(top, rerank, expected):
    from rag.shadow import assess_shadow

    assert assess_shadow([0.80] * 3 + [top], 'cosine')['classification'] == expected
    by_max = assess_shadow([0.0, rerank], 'rerank')
    assert by_max['classification'] == expected
    assert by_max['metric'] == 'top1'
    assert by_max['value'] == rerank


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), -0.001, 1.01, True, None, 'private text'])
def test_invalid_score_does_not_silently_change_the_group_or_leak_input(bad):
    from rag.shadow import assess_shadow

    result = assess_shadow([0.99, bad], 'rerank')
    assert result['reason'] == 'invalid_scores'
    assert result['classification'] == 'uncertain'
    assert result['value'] is None
    assert 'private' not in json.dumps(result, allow_nan=False)


@pytest.mark.parametrize('basis', ['none', 'private text'])
def test_wrong_basis_cannot_fall_back_to_a_different_metric(basis):
    from rag.shadow import assess_shadow

    result = assess_shadow([0.9], basis)
    assert result['reason'] == 'invalid_basis'
    assert result['classification'] == 'uncertain'
    assert result['basis'] == 'none'
    assert 'private' not in json.dumps(result, allow_nan=False)
