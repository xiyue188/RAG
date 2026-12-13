"""Restoration must preserve the original, the collection and each evidence target."""
from hashlib import sha256

import pytest

from scripts.recovery_check import check_document


SOURCE = b'header and tail'
EXPECTED = dict(source_sha256=sha256(SOURCE).hexdigest(), collection='docs__tiny',
                chunks={'v1_0': 'header', 'v1_1': 'and tail'})


@pytest.mark.parametrize(('damage', 'expected'), [
    ({'source': None}, 'missing_source'),
    ({'source': b'header and fail'}, 'source_changed'),
    ({'collection': 'docs__other'}, 'wrong_collection'),
    ({'documents': ['header', 'and']}, 'chunk_changed'),
    ({'ids': ['v1_0', 'v1_0']}, 'wrong_ids'),
    ({'ids': ['v1_0', 'v2_1']}, 'wrong_ids'),
    ({'documents': ['header']}, 'incomplete_rows'),
    ({'seq': [1, 0]}, 'wrong_position'),
])
def test_same_count_does_not_prove_recovery(damage, expected):
    observed = dict(source=SOURCE, collection='docs__tiny', ids=['v1_0', 'v1_1'],
                    documents=['header', 'and tail'], seq=[0, 1])
    observed.update(damage)
    assert len(observed['ids']) == len(EXPECTED['chunks'])
    assert expected in check_document(EXPECTED, **observed)


def test_storage_order_is_not_evidence_order():
    assert not check_document(EXPECTED, source=SOURCE, collection='docs__tiny',
                              ids=['v1_1', 'v1_0'], documents=['and tail', 'header'], seq=[1, 0])
