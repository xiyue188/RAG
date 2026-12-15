import copy

import pytest

from rag.evidence_location import attach_sentence_spans, build_locator


def utf16_length(text: str) -> int:
    return len(text.encode("utf-16-le", errors="surrogatepass")) // 2


def occurrence(answer: str, number: int, chunk_id: str, marker_index: int) -> dict:
    return {
        "number": number,
        "chunk_id": chunk_id,
        "answer_offset": utf16_length(answer[:marker_index]),
    }


def test_build_locator_returns_stable_identity_and_python_char_range():
    doc = {
        "id": "v2_chunk_4",
        "document": "第二段。",
        "metadata": {
            "document_id": "doc-7",
            "version_id": "v2",
            "seq": 4,
            "char_start": 11,
            "char_end": 15,
            "page": 3,
        },
    }

    assert build_locator(doc) == {
        "document_id": "doc-7",
        "version_id": "v2",
        "chunk_id": "v2_chunk_4",
        "seq": 4,
        "char_start": 11,
        "char_end": 15,
    }


@pytest.mark.parametrize(
    "changes",
    [
        {"id": ""},
        {"metadata": {"version_id": "v2"}},
        {"metadata": {"document_id": "doc-7"}},
        {"metadata": {"document_id": "doc-7", "version_id": "v2", "seq": 0}},
        {"metadata": {"document_id": "doc-7", "version_id": "v2", "seq": 0,
                       "char_start": 2, "char_end": 5}},
    ],
)
def test_build_locator_returns_none_without_proof(changes):
    doc = {
        "id": "v2_chunk_0",
        "document": "正文",
        "metadata": {
            "document_id": "doc-7",
            "version_id": "v2",
            "seq": 0,
            "char_start": 0,
            "char_end": 2,
            "doc_key": "v2",
        },
    }
    doc.update(changes)
    if "metadata" in changes:
        doc["metadata"] = {**doc["metadata"], **changes["metadata"]}

    assert build_locator(doc) is None


def test_build_locator_rejects_range_not_matching_retrieved_text_and_does_not_mutate():
    doc = {
        "id": "v2_chunk_0",
        "document": "😀正文",
        "metadata": {
            "document_id": "doc-7",
            "version_id": "v2",
            "seq": 0,
            "char_start": 5,
            "char_end": 9,
        },
    }
    before = copy.deepcopy(doc)

    assert build_locator(doc) is None
    assert doc == before


def test_attach_sentence_spans_handles_chinese_and_english_postposed_citations():
    answer = "这是中文句子。[1]This is English.[2]"
    occurrences = [
        occurrence(answer, 1, "cn", answer.index("[1]")),
        occurrence(answer, 2, "en", answer.index("[2]")),
    ]

    assert attach_sentence_spans(answer, occurrences) == [
        {
            **occurrences[0],
            "sentence_idx": 0,
            "start_utf16": 0,
            "end_utf16": utf16_length("这是中文句子。[1]"),
        },
        {
            **occurrences[1],
            "sentence_idx": 1,
            "start_utf16": utf16_length("这是中文句子。[1]"),
            "end_utf16": utf16_length(answer),
        },
    ]


def test_attach_sentence_spans_keeps_repeated_and_multi_source_markers():
    answer = "事实。[1][1][2]"
    occurrences = [
        occurrence(answer, 1, "first", answer.index("[1]")),
        occurrence(answer, 1, "first", answer.index("[1]", answer.index("[1]") + 1)),
        occurrence(answer, 2, "second", answer.index("[2]")),
    ]

    result = attach_sentence_spans(answer, occurrences)

    assert [item["chunk_id"] for item in result] == ["first", "first", "second"]
    assert [(item["sentence_idx"], item["start_utf16"], item["end_utf16"])
            for item in result] == [(0, 0, utf16_length(answer))] * 3


def test_attach_sentence_spans_uses_utf16_for_emoji_before_marker():
    answer = "😀事实。[7]"
    items = [occurrence(answer, 7, "emoji", answer.index("[7]"))]

    result = attach_sentence_spans(answer, items)

    assert items[0]["answer_offset"] == 5
    assert result == [
        {
            **items[0],
            "sentence_idx": 0,
            "start_utf16": 0,
            "end_utf16": utf16_length(answer),
        }
    ]


def test_attach_sentence_spans_treats_newline_as_boundary_and_skips_separator():
    answer = "第一行[1]\nSecond line[2]"
    occurrences = [
        occurrence(answer, 1, "one", answer.index("[1]")),
        occurrence(answer, 2, "two", answer.index("[2]")),
    ]

    result = attach_sentence_spans(answer, occurrences)

    first_end = utf16_length("第一行[1]")
    second_start = utf16_length("第一行[1]\n")
    assert [(item["sentence_idx"], item["start_utf16"], item["end_utf16"])
            for item in result] == [
                (0, 0, first_end),
                (1, second_start, utf16_length(answer)),
            ]


def test_attach_sentence_spans_drops_occurrences_that_do_not_match_answer():
    answer = "事实。[1]"
    valid = occurrence(answer, 1, "valid", answer.index("[1]"))
    invalid_number = {**valid, "number": 2}
    invalid_offset = {**valid, "answer_offset": valid["answer_offset"] + 1}
    duplicate_offset = {**valid, "chunk_id": "duplicate"}

    assert attach_sentence_spans(
        answer, [valid, invalid_number, invalid_offset, duplicate_offset]
    ) == [{
        **valid,
        "sentence_idx": 0,
        "start_utf16": 0,
        "end_utf16": utf16_length(answer),
    }]
