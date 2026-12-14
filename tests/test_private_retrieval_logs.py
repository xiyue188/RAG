"""Offline checks for private inputs crossing the RAG logging boundary."""

import json
import logging
import sys
import traceback
from unittest.mock import Mock, create_autospec

import pytest

from rag import Embedder, LLMClient, Retriever, VectorDB
from rag.citation import CitationManager


QUESTION = "private-question-73"
VARIANT = "expanded-query-38"
TEXT = "source-paragraph-65"
FILE = "personal-file-92.md"
CATEGORY = "private-folder-47"
DETAIL = "internal-detail-81"
PRIVATE_VALUES = (QUESTION, VARIANT, TEXT, FILE, CATEGORY, DETAIL)
DOC = {"id": "chunk", "document": TEXT, "metadata": {"file": FILE, "category": CATEGORY}}


@pytest.fixture(autouse=True)
def capture_debug(caplog):
    for name in ("rag.retriever", "rag.llm", "rag.citation"):
        caplog.set_level(logging.DEBUG, logger=name)


def _diagnostics(caplog):
    records = [record for record in caplog.records if record.name.startswith("rag.")]
    assert records
    # A structured handler can read arguments and exception objects before formatting.
    logged = caplog.text + repr([vars(record) for record in records])
    assert not [value for value in PRIVATE_VALUES if value in logged]
    assert all(record.exc_info is None and not record.exc_text for record in records)
    return [record.getMessage() for record in records]


@pytest.fixture
def retriever():
    db = create_autospec(VectorDB, instance=True)
    db.get.return_value = {"metadatas": [DOC["metadata"]]}
    db.query.return_value = {
        "ids": [["chunk"]], "documents": [[TEXT]],
        "metadatas": [[DOC["metadata"]]], "distances": [[0.1]],
    }
    encoder = create_autospec(Embedder, instance=True)
    encoder.encode_query.return_value = [1.0, 0.0]
    return Retriever(db, encoder, create_autospec(LLMClient, instance=True))


@pytest.mark.parametrize("mode, query, category", [
    ("keyword", QUESTION, None),
    ("keyword", QUESTION + " match", CATEGORY),
    ("metadata_only", QUESTION + " " + CATEGORY, CATEGORY),
    (DETAIL, QUESTION, None),
])
def test_classification_keeps_filters_private(retriever, monkeypatch, caplog, mode, query, category):
    monkeypatch.setattr("rag.retriever.CATEGORY_KEYWORDS", {CATEGORY: ["match"]})
    hits = retriever.retrieve_smart(query, mode=mode, enable_threshold=False)
    assert hits[0]["document"] == TEXT
    expected = {"category": category} if category else None
    assert retriever.vectordb.query.call_args.kwargs["where"] == expected
    _diagnostics(caplog)


def test_multi_query_logs_counts_without_queries_or_hits(retriever, monkeypatch, caplog):
    monkeypatch.setattr("rag.retriever.NUM_EXPANDED_QUERIES", 2)
    retriever.llm.generate.return_value = f"{VARIANT}\n{VARIANT}"
    result = retriever.retrieve_advanced(
        QUESTION, mode="universal", enable_multi_query=True, enable_hybrid=False,
        enable_rerank=False, enable_threshold=False,
    )
    assert result["expanded_queries"] == [QUESTION, VARIANT]
    assert [call.args[0] for call in retriever.embedder.encode_query.call_args_list] == [QUESTION, VARIANT]
    hit, = result["results"]
    assert (hit["document"], hit["metadata"]["file"]) == (TEXT, FILE)
    assert any("2" in message and "1" in message for message in _diagnostics(caplog))


def test_category_failure_keeps_metadata_private(retriever, caplog):
    retriever.vectordb.get.side_effect = OSError(f"{DETAIL}: {FILE} {CATEGORY}")
    assert retriever._extract_category_from_query(QUESTION) is None
    assert any("OSError" in message for message in _diagnostics(caplog))


def test_expansion_failure_returns_only_original_query(retriever, caplog):
    retriever.llm.generate.side_effect = OSError(f"{DETAIL}: {QUESTION} {VARIANT}")
    assert retriever._expand_queries(QUESTION) == [QUESTION]
    assert any("OSError" in message for message in _diagnostics(caplog))


@pytest.fixture
def hybrid_retriever(retriever, monkeypatch):
    # A term present in just one of three documents has a positive BM25 score.
    db = retriever.vectordb
    db.count.return_value = 3
    db.collection = Mock()
    db.collection.get.return_value = {
        "ids": ["chunk", "second", "third"], "documents": [TEXT, "second", "third"],
        "metadatas": [DOC["metadata"], {}, {}],
    }
    monkeypatch.setattr("jieba.cut_for_search", str.split)
    return retriever


def _hybrid(retriever, query=QUESTION):
    return retriever.retrieve_advanced(
        query, mode="universal", enable_multi_query=False, enable_hybrid=True,
        enable_rerank=False, enable_threshold=False,
    )


@pytest.mark.parametrize("stage", [
    "count", "read", "document_tokens", "index", "query_tokens", "scores", "dependency",
])
def test_bm25_failure_cannot_report_vector_hit_as_hybrid(hybrid_retriever, monkeypatch, caplog, stage):
    db = hybrid_retriever.vectordb
    failure = OSError(f"{DETAIL}: {QUESTION} {TEXT} {FILE} {CATEGORY}")
    if stage == "count":
        db.count.side_effect = failure
    elif stage == "read":
        db.collection.get.side_effect = failure
    elif stage in ("document_tokens", "query_tokens"):
        def tokenize(text):
            if text == (TEXT if stage == "document_tokens" else QUESTION):
                raise failure
            return [text]

        monkeypatch.setattr("jieba.cut_for_search", tokenize)
    elif stage == "dependency":
        monkeypatch.setitem(sys.modules, "rank_bm25", None)
    else:
        target = "rank_bm25.BM25Okapi" if stage == "index" else "rank_bm25.BM25Okapi.get_scores"
        monkeypatch.setattr(target, Mock(side_effect=failure))

    with pytest.raises(RuntimeError, match="BM25") as error:
        _hybrid(hybrid_retriever)
    assert error.value.__cause__ is None and error.value.__context__ is None
    rendered = "".join(traceback.format_exception(error.value))
    assert not [value for value in PRIVATE_VALUES if value in rendered]
    messages = _diagnostics(caplog)
    kind = "ModuleNotFoundError" if stage == "dependency" else "OSError"
    assert any("BM25" in message and kind in message for message in messages)
    assert not any("Hybrid(RRF" in message for message in messages)


def test_incomplete_bm25_read_is_not_cached_as_empty(hybrid_retriever, caplog):
    get = hybrid_retriever.vectordb.collection.get
    get.side_effect = [{"ids": [], "documents": [], "metadatas": []}, get.return_value]
    with pytest.raises(RuntimeError, match="BM25"):
        hybrid_retriever._bm25_search(TEXT)
    hit, = hybrid_retriever._bm25_search(TEXT)
    assert hit["id"] == "chunk" and hit["bm25_score"] > 0
    _diagnostics(caplog)


def test_hybrid_empty_library_is_not_a_bm25_failure(hybrid_retriever, caplog):
    db = hybrid_retriever.vectordb
    db.count.return_value = 0
    db.collection.get.return_value = {"ids": [], "documents": [], "metadatas": []}
    db.query.return_value = {key: [[]] for key in ("ids", "documents", "metadatas", "distances")}
    result = _hybrid(hybrid_retriever)
    assert result["results"] == [] and result["stats"]["retrieval_method"] == "hybrid"
    _diagnostics(caplog)


def test_hybrid_distinguishes_zero_keyword_hits_from_a_joint_hit(hybrid_retriever, caplog):
    miss = _hybrid(hybrid_retriever)
    assert miss["stats"]["retrieval_method"] == "hybrid"
    vector, = miss["results"]
    assert vector["retrieved_by"] == ["vector"] and vector["bm25_score"] is None
    match = _hybrid(hybrid_retriever, TEXT)
    assert match["stats"]["retrieval_method"] == "hybrid"
    joint, = match["results"]
    assert (joint["id"], joint["document"]) == ("chunk", TEXT)
    assert joint["retrieved_by"] == ["vector", "bm25"] and joint["bm25_score"] > 0
    _diagnostics(caplog)


def test_generation_retry_and_final_failure_hide_echoed_prompt(caplog):
    client = LLMClient.__new__(LLMClient)
    client.provider = "openai"
    client._RETRY_DELAY = 0
    failures = iter((TimeoutError, ValueError))

    def fail(prompt, system_prompt, temperature, max_tokens):
        kind = next(failures)
        raise kind(f"{kind.__name__} {DETAIL}: {prompt}")

    client._generate_openai = fail
    with pytest.raises(ValueError) as error:
        client.answer_with_citations(QUESTION, [DOC])
    assert all(value in str(error.value) for value in (QUESTION, TEXT, FILE))
    messages = _diagnostics(caplog)
    assert any("TimeoutError" in message and "1" in message for message in messages)
    assert any("ValueError" in message for message in messages)


def test_cited_answer_keeps_source_and_mode_out_of_logs(caplog):
    client = LLMClient.__new__(LLMClient)
    response = json.dumps({"segments": [{"text": TEXT, "source": "doc_1"}]})
    client.generate = Mock(return_value=response)
    result = client.answer_with_citations(QUESTION, [DOC], mode=DETAIL)
    assert result["answer"] == TEXT and result["citations"][0].source_file == FILE
    assert any("1" in message for message in _diagnostics(caplog))


@pytest.mark.parametrize("response, kind", [
    ("{" + TEXT + "}", "JSONDecodeError"),
    (json.dumps({"segments": [TEXT]}), "AttributeError"),
])
def test_invalid_citations_preserve_response_without_logging_it(caplog, response, kind):
    result = CitationManager().parse_citation_response(response, [DOC], mode="json")
    assert not result["parse_success"] and result["answer"] == response
    assert any(kind in message for message in _diagnostics(caplog))
