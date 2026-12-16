"""Bind all reads of one Retriever to one set of immutable published versions."""

import asyncio
from copy import deepcopy
from threading import Lock

from rag import Retriever, VectorDB


class PublishedCoverageError(RuntimeError):
    """Published chunks do not match the expected version manifest."""


class _PublishedView:
    """Only the read operations used by Retriever, including its direct collection reads."""

    def __init__(self, store: VectorDB, versions: dict[str, int], check=None):
        self.check = check
        self._source = store.collection
        self._versions = tuple(versions)
        self._rows = {"ids": [], "documents": [], "metadatas": []}
        if not versions:
            return
        if any(type(count) is not int or count <= 0 for count in versions.values()):
            raise PublishedCoverageError("Published version has an invalid chunk count")

        if self.check:
            self.check()
        rows = self._source.get(where=self._where(), include=["documents", "metadatas"])
        ids, texts, metadata = rows["ids"], rows["documents"], rows["metadatas"]
        expected = sum(versions.values())
        if not (len(set(ids)) == len(ids) == len(texts) == len(metadata) == expected):
            raise PublishedCoverageError("Published snapshot has missing or extra chunks")
        # Unique canonical IDs in each version's range exhaust all expected positions.
        for key, text, meta in zip(ids, texts, metadata):
            version = meta.get("version_id")
            seq = meta.get("seq")
            size = versions.get(version, 0)
            if (type(seq) is not int or not 0 <= seq < size or key != f"{version}_chunk_{seq}"
                    or meta.get("doc_key") != version or meta.get("total_chunks", size) != size
                    or not text or not text.strip()):
                raise PublishedCoverageError("Published snapshot has an invalid chunk")
        self._rows = rows

    def _where(self, where=None):
        scope = {"version_id": {"$in": list(self._versions)}}
        return {"$and": [scope, where]} if where else scope

    def get_collection(self):
        return self

    # VectorDB's neighbor logic uses only self.collection.get(), scoped below.
    collection = property(get_collection)
    get_neighbors = VectorDB.get_neighbors

    def count(self):
        return len(self._rows["ids"])

    def get(self, ids=None, where=None, limit=None, **kwargs):
        if self.check:
            self.check()
        if not self._versions or ids == []:
            return {"ids": [], "documents": [], "metadatas": []}
        if ids is None and where is None and limit is None and not kwargs:
            return deepcopy(self._rows)
        return self._source.get(ids=ids, where=self._where(where), limit=limit, **kwargs)

    def query(self, query_embeddings, n_results=3, where=None, where_document=None):
        if self.check:
            self.check()
        if not self._versions:
            return {field: [[] for _ in query_embeddings]
                    for field in ("ids", "documents", "metadatas", "distances")}
        return self._source.query(
            query_embeddings=query_embeddings, n_results=min(n_results, self.count()),
            where=self._where(where), where_document=where_document,
            include=["documents", "metadatas", "distances"],
        )


class _SnapshotRetriever(Retriever):
    # The original Retriever owns the lazy model, never the request's BM25 cache.
    _load_lock = Lock()

    def __init__(self, original: Retriever, view: _PublishedView):
        super().__init__(view, original.embedder, original.llm)
        self._check = view.check
        if self._check and hasattr(self.llm, 'with_attempt_check'):
            self.llm = self.llm.with_attempt_check(self._check)
        self._shared_loader = original._load_reranker

    def retrieve(self, *args, **kwargs):
        if self._check:
            self._check()
        return super().retrieve(*args, **kwargs)

    def _bm25_search(self, *args, **kwargs):
        if self._check:
            self._check()
        return super()._bm25_search(*args, **kwargs)

    def _rerank_results(self, *args, **kwargs):
        if self._check:
            self._check()
        return super()._rerank_results(*args, **kwargs)

    def _load_reranker(self):
        with self._load_lock:
            return self._shared_loader()


async def retrieval_snapshot(retriever: Retriever, *, versions: dict[str, int] | None = None, check=None) -> Retriever:
    """Pin the SQL catalog once; publishing or retiring another version cannot retarget this request."""
    from backend.services.publication import active_versions

    versions = dict(await active_versions() if versions is None else versions)
    view = await asyncio.to_thread(_PublishedView, retriever.vectordb, versions, check)
    return _SnapshotRetriever(retriever, view)
