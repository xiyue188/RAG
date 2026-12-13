"""Request-scoped retrieval against an isolated, explicitly embedded Chroma collection."""

import asyncio
from threading import get_ident

import pytest
from chromadb.segment import SegmentManager, VectorReader
from chromadb.telemetry.product.posthog import Posthog

from backend.services.retrieval_snapshot import retrieval_snapshot
from rag import Retriever, VectorDB

pytestmark = pytest.mark.asyncio


class _Embedder:
    model_name = "tiny_2d"

    def encode_query(self, query, *, to_list):
        assert to_list is True
        return [1.0, 0.0]


@pytest.fixture
def versions(monkeypatch):
    current = {"new": 3}

    async def active_versions():
        return current

    monkeypatch.setattr("backend.services.publication.active_versions", active_versions)
    return current


@pytest.fixture
def retriever(tmp_path, monkeypatch):
    # VectorDB disables anonymized telemetry; Chroma 0.4.22 still calls capture.
    monkeypatch.setattr(Posthog, "capture", lambda self, event: None)
    db = VectorDB(db_path=str(tmp_path / "chroma"), collection_name="tiny_2d__published")
    db.get_collection()
    for version, keyword, x in [("old", "retired", 0.9), ("new", "current", 0.8)]:
        db.add(
            ids=[f"{version}_chunk_{i}" for i in range(3)],
            embeddings=[[x, 0.6], [0.0, 1.0], [-1.0, 0.0]],
            documents=[keyword, "middle", "appendix"],
            metadatas=[dict(version_id=version, doc_key=version, seq=i, total_chunks=3,
                            category="main" if i == 0 else "extra") for i in range(3)],
        )
    # Colliding doc_key makes a neighbor lookup without a version filter observable.
    db.add(ids=["staging_chunk_0"], embeddings=[[1.0, 0.0]], documents=["staged"],
           metadatas=[dict(version_id="staging", doc_key="new", seq=0, category="main")])
    yield Retriever(db, _Embedder(), llm=object())
    # Stopping Chroma 0.4.22 alone leaves the HNSW files locked on Windows.
    system = db.client._system
    system.instance(SegmentManager).get_segment(db.collection.id, VectorReader).close_persistent_index()
    system.stop()


async def test_vector_filters_before_top_k_and_intersects_category(retriever, versions):
    assert retriever.retrieve("q", top_k=1)[0]["id"] == "staging_chunk_0"
    snapshot = await retrieval_snapshot(retriever)
    assert snapshot.retrieve("q", top_k=1)[0]["id"] == "new_chunk_0"
    assert snapshot.retrieve("q", top_k=1, category_filter="extra")[0]["id"] == "new_chunk_1"
    assert snapshot.retrieve("q", top_k=1, category_filter="absent") == []
    assert retriever.retrieve("q", top_k=1)[0]["id"] == "staging_chunk_0"


async def test_all_read_paths_share_scope_and_expose_no_writes(retriever, versions):
    db = (await retrieval_snapshot(retriever)).vectordb
    assert db.count() == db.get_collection().count() == 3
    rows = db.collection.get()
    assert rows["ids"] == ["new_chunk_0", "new_chunk_1", "new_chunk_2"]
    rows["documents"][0] = "changed"
    rows["metadatas"][0]["version_id"] = "old"
    assert db.get()["documents"][0] == "current"
    assert db.get()["metadatas"][0]["version_id"] == "new"
    assert db.get(ids=[])["ids"] == []
    assert db.get(ids=["old_chunk_0", "new_chunk_1"])["ids"] == ["new_chunk_1"]
    assert db.get(where={"version_id": "old"})["ids"] == []
    assert db.get(where={"category": "extra"}, limit=1)["ids"] == ["new_chunk_1"]
    assert [n["id"] for n in db.get_neighbors("new", 1)] == ["new_chunk_0", "new_chunk_2"]
    assert db.get_neighbors("old", 1) == []
    for view in (db, db.collection, db.get_collection()):
        for name in ("add", "update", "upsert", "delete", "delete_by_file", "client"):
            assert not hasattr(view, name)


async def test_interleaved_equal_size_replacement_keeps_bm25_and_vectors_together(retriever, versions):
    versions.clear()
    versions["old"] = 3
    old = await retrieval_snapshot(retriever)
    assert [r["id"] for r in old._bm25_search("retired")] == ["old_chunk_0"]
    versions.clear()
    versions["new"] = 3
    new = await retrieval_snapshot(retriever)
    versions.clear()

    for snapshot, term, other, version in [(new, "current", "retired", "new"),
                                           (old, "retired", "current", "old")]:
        assert snapshot._bm25_search(other) == []
        hits = snapshot.retrieve_advanced(term, top_k=3, enable_hybrid=True, mode="global",
                                          enable_rerank=False, enable_threshold=False)["results"]
        assert {r["metadata"]["version_id"] for r in hits} == {version}
        assert hits[0]["retrieved_by"] == ["vector", "bm25"]
        assert hits[0]["document"] == term


async def test_empty_catalog_never_reads_chroma(retriever, versions, monkeypatch):
    versions.clear()

    def unexpected(*args, **kwargs):
        pytest.fail("empty version scope reached Chroma")

    for method in ("query", "get", "count"):
        monkeypatch.setattr(type(retriever.vectordb.collection), method, unexpected)
    snapshot = await retrieval_snapshot(retriever)
    db = snapshot.vectordb
    assert snapshot.retrieve("q") == snapshot._bm25_search("staged") == []
    assert db.count() == 0
    assert db.get(ids=["old_chunk_0"])["ids"] == []
    assert db.get_neighbors("new", 1) == []
    result = db.query([[1.0, 0.0], [0.0, 1.0]])
    for key in ("ids", "documents", "metadatas", "distances"):
        assert result[key] == [[], []]


@pytest.mark.parametrize("expected", [
    {"missing": 1}, {"new": 2, "old": 4}, {"new": 4}, {"new": 3, "missing": 0},
])
async def test_incomplete_version_fails_before_retrieval(retriever, versions, expected):
    versions.clear()
    versions.update(expected)
    with pytest.raises(RuntimeError):
        await retrieval_snapshot(retriever)


@pytest.mark.parametrize("damage", ["seq", "id", "text", "doc_key", "total_chunks"])
async def test_matching_count_does_not_hide_corruption(retriever, versions, damage):
    collection = retriever.vectordb.collection
    if damage == "id":
        collection.update(ids=["new_chunk_0"], metadatas=[{"version_id": "hidden"}])
        collection.update(ids=["staging_chunk_0"], metadatas=[{"version_id": "new", "total_chunks": 3}])
    elif damage == "text":
        collection.update(ids=["new_chunk_1"], documents=[" "], embeddings=[[0.0, 1.0]])
    else:
        wrong = {"seq": 0, "doc_key": "old", "total_chunks": 4}
        collection.update(ids=["new_chunk_1"], metadatas=[{damage: wrong[damage]}])
    with pytest.raises(RuntimeError):
        await retrieval_snapshot(retriever)


async def test_multiple_versions_checked_off_event_loop(retriever, versions, monkeypatch):
    versions["old"] = 3
    collection = type(retriever.vectordb.collection)
    get = collection.get
    threads = []

    def track_get(self, *args, **kwargs):
        threads.append(get_ident())
        return get(self, *args, **kwargs)

    monkeypatch.setattr(collection, "get", track_get)
    snapshot = await retrieval_snapshot(retriever)
    assert threads and get_ident() not in threads
    assert snapshot.vectordb.count() == 6
    assert {r["metadata"]["version_id"] for r in snapshot.retrieve("q", top_k=10)} == {"old", "new"}


async def test_models_shared_and_reranker_loaded_lazily_once(retriever, versions, monkeypatch):
    import sentence_transformers

    loaded = []

    def load(model):
        loaded.append(model)
        return object()

    monkeypatch.setattr(sentence_transformers, "CrossEncoder", load)
    first, second = await asyncio.gather(retrieval_snapshot(retriever), retrieval_snapshot(retriever))
    assert first is not second and first is not retriever
    assert first.embedder is retriever.embedder and first.llm is retriever.llm
    assert not loaded
    a, b = await asyncio.gather(asyncio.to_thread(first._load_reranker),
                                asyncio.to_thread(second._load_reranker))
    assert a is b is retriever._load_reranker()
    assert len(loaded) == 1
