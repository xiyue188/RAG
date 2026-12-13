"""有界字符窗口。坐标指向提取文本，区间为 [char_start, char_end)。"""

import re

from config import CHUNK_SIZE, CHUNK_OVERLAP

_HEADING = re.compile(r'^(#{1,3})[ \t]+([^\r\n]+)', re.MULTILINE)


def _limits(size, overlap):
    size = CHUNK_SIZE if size is None else size
    overlap = CHUNK_OVERLAP if overlap is None else overlap
    if type(size) is not int or type(overlap) is not int or not 0 <= overlap < size:
        raise ValueError('要求整数窗口 0 <= overlap < size')
    return size, overlap


def _windows(text, start, stop, size, overlap, *, semantic=True):
    while start < stop:
        end = min(start + size, stop)
        if semantic and end < stop:
            # 仅在后半窗找自然断点；结束位置必须越过重叠区。
            lower = start + max(size // 2, overlap)
            for delimiter in ('\n\n', '\n', '。', '！', '？', '. '):
                pos = text.rfind(delimiter, lower, end)
                if pos >= 0:
                    end = pos + len(delimiter)
                    break
        yield start, end
        if end == stop:
            break
        start = end - overlap


def _sections(text):
    start = 0
    path = ['', '', '']
    for heading in _HEADING.finditer(text):
        if start < heading.start():
            yield start, heading.start(), path
        depth = len(heading[1])
        # 标题全文仍在原文中，避免超长标题随每个切片重复写入。
        title = heading[2].strip()
        if len(title) > 256:
            title = title[:253] + '...'
        path = path[:depth - 1] + [title] + [''] * (3 - depth)
        start = heading.start()
    yield start, len(text), path


def chunk_with_metadata(text: str, size=None, overlap=None) -> list[tuple[str, dict]]:
    """标题作为元数据继承；不向正文注入前缀，也不跨标题重叠。"""
    size, overlap = _limits(size, overlap)
    result = []
    for start, stop, (h1, h2, h3) in _sections(text):
        headers = {}
        if h1 or h2 or h3:
            headers = dict(h1=h1, h2=h2, h3=h3, header=h3 or h2 or h1)
        for left, right in _windows(text, start, stop, size, overlap):
            part = text[left:right]
            if part.strip():
                result.append((part, dict(headers, char_start=left, char_end=right)))
    return result


def chunk_text(text, size=None, overlap=None):
    """原始滑窗 API，保留空白。"""
    size, overlap = _limits(size, overlap)
    return [text[i:j] for i, j in _windows(text, 0, len(text), size, overlap, semantic=False)]


def chunk_text_by_paragraphs(text: str, size=None, overlap=None) -> list[str]:
    size, overlap = _limits(size, overlap)
    return [text[i:j] for i, j in _windows(text, 0, len(text), size, overlap)
            if text[i:j].strip()]


def chunk_text_semantic(text: str, size=None, overlap=None) -> list[str]:
    return [part for part, _ in chunk_with_metadata(text, size, overlap)]


def chunk_markdown_by_headers(text: str, size=None, overlap=None) -> list[str]:
    return chunk_text_semantic(text, size, overlap)
