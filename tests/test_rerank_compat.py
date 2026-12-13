"""Offline CrossEncoder contracts at the online and evaluation entry points."""

import inspect
from unittest.mock import create_autospec

import numpy as np
import pytest
import torch

from rag.retriever import Retriever


class LegacyEncoder:
    def predict(self, sentences, *, activation_fct=None):
        self.activation = activation_fct
        return activation_fct(torch.tensor([-3., 0., 1., 2., -1., 3.])).numpy()


class ModernEncoder:
    def predict(self, inputs, *, activation_fn=None):
        self.activation = activation_fn
        return activation_fn(torch.tensor([-3., 0., 1., 2., -1., 3.])).numpy()


def _retriever(encoder, count=6):
    # Keep the real candidate selection, ranking, filtering and statistics.
    retriever = Retriever.__new__(Retriever)
    retriever._reranker = encoder
    hits = [{"id": i, "document": f"text {i}", "cosine_distance": 0.4} for i in range(count)]
    retriever.retrieve = lambda query, top_k, category_filter: hits[:top_k]
    return retriever


def _search(retriever, *, enabled=True):
    return retriever.retrieve_advanced(
        "query", top_k=3, mode="all", enable_multi_query=False,
        enable_hybrid=False, enable_threshold=False, enable_rerank=enabled,
    )


@pytest.mark.parametrize("encoder_type", [LegacyEncoder, ModernEncoder])
def test_predict_uses_identity_and_reorders_six_candidates(encoder_type):
    encoder = encoder_type()
    result = _search(_retriever(encoder))
    assert [item["id"] for item in result["results"]] == [5, 3, 2]
    assert isinstance(encoder.activation, torch.nn.Identity)
    assert [item["rerank_logit"] for item in result["results"]] == [3., 2., 1.]
    assert result["stats"]["top_relevance"] == pytest.approx(0.952574, abs=1e-6)
    assert result["stats"]["rerank_candidates"] == 6
    assert result["stats"]["rerank_executed"] is True


def test_installed_predict_signature_without_loading_weights():
    from sentence_transformers import CrossEncoder

    encoder = create_autospec(CrossEncoder, instance=True)
    encoder.predict.return_value = np.array([0.], dtype=np.float32)
    result = _search(_retriever(encoder, count=1))
    params = inspect.signature(CrossEncoder.predict).parameters
    key = "activation_fn" if "activation_fn" in params else "activation_fct"
    assert key in params
    encoder.predict.assert_called_once()
    assert encoder.predict.call_args.args == ([["query", "text 0"]],)
    assert isinstance(encoder.predict.call_args.kwargs[key], torch.nn.Identity)
    assert result["results"][0]["relevance"] == 0.5


@pytest.mark.parametrize("enabled,count", [(False, 2), (True, 0)])
def test_no_execution_when_disabled_or_empty(enabled, count):
    retriever = _retriever(None, count=count)
    retriever._load_reranker = lambda: pytest.fail("unnecessary model load")
    result = _search(retriever, enabled=enabled)
    assert len(result["results"]) == count
    assert result["stats"]["rerank_enabled"] is enabled
    assert result["stats"]["rerank_candidates"] == 0
    assert result["stats"]["rerank_executed"] is False


def test_unavailable_model_must_not_return_coarse_ranking():
    with pytest.raises(RuntimeError, match="重排"):
        _search(_retriever(None))


def test_unknown_signature_cannot_guarantee_raw_logits():
    class Unknown:
        def predict(self, pairs, **kwargs):
            pytest.fail("bare **kwargs does not guarantee Identity support")

    with pytest.raises(RuntimeError, match="重排"):
        _search(_retriever(Unknown()))


def test_prediction_type_error_is_not_retried_as_another_signature(caplog):
    class Broken:
        calls = 0

        def predict(self, pairs, activation_fn=None, **kwargs):
            self.calls += 1
            raise TypeError("internal-model-detail")

    encoder = Broken()
    with pytest.raises(RuntimeError, match="重排") as error:
        _search(_retriever(encoder))
    assert encoder.calls == 1
    assert "internal-model-detail" not in str(error.value) + caplog.text


@pytest.mark.parametrize("scores", [
    [], [1.], [1., 2., 3.], [1., None], [1., float("nan")], [1., float("inf")],
    [1., True], [1., "2"], np.array([[1.], [2.]]),
])
def test_invalid_batch_fails_without_partially_scoring_candidates(scores):
    class Invalid:
        def predict(self, pairs, activation_fn=None):
            return scores

    candidates = [{"document": "a"}, {"document": "b"}]
    with pytest.raises(RuntimeError, match="重排"):
        _retriever(Invalid())._rerank_results("query", candidates, top_k=1)
    assert candidates == [{"document": "a"}, {"document": "b"}]


def test_invalid_budget_with_candidates_cannot_skip_requested_rerank(monkeypatch):
    monkeypatch.setattr("rag.retriever.RERANK_TOP_K", 0)
    with pytest.raises(RuntimeError, match="重排"):
        _search(_retriever(None))
