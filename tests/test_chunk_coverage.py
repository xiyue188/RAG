import random

import pytest

from rag.chunker import (chunk_text, chunk_text_semantic, chunk_with_metadata,
                         chunk_markdown_by_headers, chunk_text_by_paragraphs)


def assert_coverage(source, size, overlap):
    pieces = chunk_with_metadata(source, size, overlap)
    assert bool(pieces) == bool(source.strip())
    until = 0
    for part, meta in pieces:
        assert part.strip() and len(part) <= size
        start, end = meta['char_start'], meta['char_end']
        assert part == source[start:end]
        assert start >= max(0, until - overlap) and end > until
        assert not source[until:start].strip()
        until = end
    assert not source[until:].strip()
    assert chunk_text_semantic(source, size, overlap) == [p for p, _ in pieces]


@pytest.mark.parametrize('source', [
    'x' * 501, 'Hello.' + 'x' * 501, '文' * 501 + '。', '长' * 500,
    '# ' + 'x' * 850 + '\n## 字段\n' + '非' * 600, '   ', '',
    'preamble\r\n# H1\r\n## H2\r\n### H3\r\n\r\nText\r\n# Again',
])
def test_original_text_is_covered(source):
    assert_coverage(source, 500, 100)


def test_501_has_overlap_and_no_missing_suffix():
    source = 'A' * 500 + 'B'
    for fn in (chunk_text, chunk_text_by_paragraphs, chunk_markdown_by_headers):
        assert fn(source, 500, 100) == [source[:500], source[400:]]


def test_heading_path_is_local_and_not_duplicated_in_text():
    pieces = chunk_with_metadata('# Alpha\n## Page\n### Cost\n12\n# Beta\n30', 100, 2)
    assert [m['header'] for _, m in pieces] == ['Alpha', 'Page', 'Cost', 'Beta']
    assert pieces[2][1]['h2'] == 'Page' and pieces[3][1]['h2'] == ''
    assert pieces[2][0].strip() == '### Cost\n12'


@pytest.mark.parametrize(('size', 'overlap'), [(0, 0), (-1, 1), (4, 4), (1, 2), (5, -1)])
def test_rejects_non_progressing_windows(size, overlap):
    with pytest.raises(ValueError):
        chunk_with_metadata('short', size, overlap)


def test_seeded_short_windows():
    rng = random.Random(27)
    for size in range(1, 24):
        for overlap in (0, size // 2, size - 1):
            source = ''.join(rng.choices('中文 Aa##。!\t\n\n', k=180))
            assert_coverage(source, size, overlap)


def test_large_headings_do_not_multiply_into_metadata():
    source = '# ' + 'X' * 10000
    pieces = chunk_with_metadata(source, 500, 100)
    assert max(len(m['header']) for _, m in pieces) <= 256
    assert all(m['header'].endswith('...') for _, m in pieces)
    assert_coverage(source, 500, 100)


def test_semantic_boundary_still_overlaps():
    source = 'A' * 300 + '\n' + 'B' * 300
    assert [m['char_start'] for _, m in chunk_with_metadata(source, 500, 100)] == [0, 201]
