"""Pure helpers for replayable chunk locations and answer sentence anchors."""

from __future__ import annotations

from numbers import Integral
from typing import Any

# Schema v1 limits are shared by the writer and the historical reader.
MAX_REPLAY_CANDIDATES = 256
MAX_REPLAY_OCCURRENCES = 2048
MAX_REPLAY_ANSWER_CHARS = 1_000_000


def _is_non_negative_int(value: Any) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool) and value >= 0


def _is_non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value)


def _utf16_length(text: str) -> int:
    return len(text.encode("utf-16-le", errors="surrogatepass")) // 2


def build_locator(doc: dict) -> dict | None:
    """Build a locator only from identity and offsets proven by one result."""
    if not isinstance(doc, dict):
        return None

    chunk_id = doc.get("id")
    text = doc.get("document")
    metadata = doc.get("metadata")
    if not _is_non_empty_string(chunk_id) or not isinstance(text, str):
        return None
    if not isinstance(metadata, dict):
        return None

    document_id = metadata.get("document_id")
    version_id = metadata.get("version_id")
    seq = metadata.get("seq")
    char_start = metadata.get("char_start")
    char_end = metadata.get("char_end")
    if (not _is_non_empty_string(document_id)
            or not _is_non_empty_string(version_id)
            or not _is_non_negative_int(seq)
            or not _is_non_negative_int(char_start)
            or not _is_non_negative_int(char_end)
            or char_start > char_end
            or char_end - char_start != len(text)):
        return None

    return {
        "document_id": document_id,
        "version_id": version_id,
        "chunk_id": chunk_id,
        "seq": int(seq),
        "char_start": int(char_start),
        "char_end": int(char_end),
    }


_SENTENCE_ENDS = frozenset("。！？!? .".replace(" ", ""))
_CLOSING_CHARS = frozenset("\"'”’」』）》】)]}")


def _marker_end(answer: str, start: int, number: int) -> int | None:
    marker = f"[{number}]"
    if answer.startswith(marker, start):
        return start + len(marker)
    return None


def _append_segment(segments: list[tuple[int, int]], answer: str,
                    start: int, end: int) -> None:
    while start < end and answer[start].isspace():
        start += 1
    while end > start and answer[end - 1].isspace():
        end -= 1
    if start < end:
        segments.append((start, end))


def _sentence_segments(answer: str) -> list[tuple[int, int]]:
    """Return code-point spans; citation offsets are mapped separately."""
    segments: list[tuple[int, int]] = []
    start = 0
    index = 0
    length = len(answer)
    while index < length:
        char = answer[index]
        if char in "\r\n":
            _append_segment(segments, answer, start, index)
            if char == "\r" and index + 1 < length and answer[index + 1] == "\n":
                index += 1
            index += 1
            start = index
            continue

        if char in _SENTENCE_ENDS:
            end = index + 1
            while end < length and answer[end] in _SENTENCE_ENDS:
                end += 1
            while end < length and answer[end] in _CLOSING_CHARS:
                end += 1

            # A postposed citation belongs to the sentence whose punctuation
            # it follows. Keep adjacent citation markers in the same span.
            while end < length and answer[end] == "[":
                close = answer.find("]", end + 1)
                if close < 0 or not answer[end + 1:close].isdigit():
                    break
                end = close + 1

            _append_segment(segments, answer, start, end)
            start = end
            index = end
            continue

        index += 1

    _append_segment(segments, answer, start, length)
    return segments


def _utf16_boundaries(text: str) -> list[int]:
    boundaries = [0]
    total = 0
    for char in text:
        total += 2 if ord(char) > 0xFFFF else 1
        boundaries.append(total)
    return boundaries


def attach_sentence_spans(answer: str, occurrences: list[dict]) -> list[dict]:
    """Attach replayable text spans to valid citation occurrences.

    ``sentence_idx`` describes visual sentence segmentation only. It is not a
    support, entailment, or semantic validation result.
    """
    if not isinstance(answer, str) or not isinstance(occurrences, list):
        return []

    boundaries = _utf16_boundaries(answer)
    offset_to_index = {offset: index for index, offset in enumerate(boundaries)}
    segments = _sentence_segments(answer)
    accepted: list[tuple[dict, int]] = []
    seen_offsets: set[int] = set()

    for item in occurrences:
        if not isinstance(item, dict):
            continue
        number = item.get("number")
        chunk_id = item.get("chunk_id")
        offset = item.get("answer_offset")
        if (not isinstance(number, Integral) or isinstance(number, bool) or number < 1
                or not _is_non_empty_string(chunk_id)
                or not _is_non_negative_int(offset)
                or offset in seen_offsets):
            continue

        start_index = offset_to_index.get(int(offset))
        marker_end_offset = int(offset) + _utf16_length(f"[{number}]")
        end_index = offset_to_index.get(marker_end_offset)
        if (start_index is None or end_index is None
                or _marker_end(answer, start_index, int(number)) != end_index):
            continue

        seen_offsets.add(int(offset))
        accepted.append((item, start_index))

    result: list[dict] = []
    for item, marker_index in accepted:
        sentence_index = None
        for index, (start, end) in enumerate(segments):
            if start <= marker_index < end:
                sentence_index = index
                break
        if sentence_index is None:
            continue
        start, end = segments[sentence_index]
        enriched = dict(item)
        enriched.update({
            "sentence_idx": sentence_index,
            "start_utf16": boundaries[start],
            "end_utf16": boundaries[end],
        })
        result.append(enriched)
    return result
