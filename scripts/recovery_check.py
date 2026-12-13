"""Offline comparison of a frozen document and the rows restored for it.

The expected chunk mapping is in original sequence order, not storage order.
No database or filesystem defaults: callers must supply both snapshots.
"""
from hashlib import sha256


def check_document(expected, *, source, collection, ids, documents, seq) -> set[str]:
    problems = set()
    if source is None:
        problems.add('missing_source')
    elif sha256(source).hexdigest() != expected['source_sha256']:
        problems.add('source_changed')
    if collection != expected['collection']:
        problems.add('wrong_collection')

    chunks = expected['chunks']
    if not chunks or len(ids) != len(chunks) or set(ids) != set(chunks):
        problems.add('wrong_ids')
    if not len(ids) == len(documents) == len(seq):
        return problems | {'incomplete_rows'}
    positions = {key: i for i, key in enumerate(chunks)}
    for key, text, position in zip(ids, documents, seq):
        if key in chunks and text != chunks[key]:
            problems.add('chunk_changed')
        if type(position) is not int or position != positions.get(key):
            problems.add('wrong_position')
    return problems
