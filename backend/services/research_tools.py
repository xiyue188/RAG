"""Read-only evidence tools for one authorized research run."""
import asyncio

from backend.services import chat_service, retrieval_facts
from backend.services.libraries import LibraryScope
from backend.services.retrieval_snapshot import PublishedCoverageError, retrieval_snapshot
from rag.llm import select_context_results
from rag.research.types import Action, Observation, Passage


class ResearchTools:
    def __init__(self, scope: LibraryScope):
        self._versions = scope.versions
        self._documents = {version: doc for doc, version, _ in scope.documents}
        self._seen: dict[str, Passage] = {}
        self._view = None

    async def __call__(self, action: Action) -> Observation:
        if type(action) is not Action or any(type(value) is not str for value in (
                action.tool, action.query, action.anchor)):
            raise ValueError('Invalid research action')
        if action.tool == 'search':
            if action.anchor or not action.query.strip() or len(action.query) > 2000 or '\x00' in action.query:
                raise ValueError('Invalid research query')
            if not self._versions:
                return Observation()
            result = await self._search(action.query)
        else:
            anchor = self._seen.get(action.anchor)
            if action.tool not in ('neighbors', 'metadata') or action.query or anchor is None:
                raise ValueError('Invalid research target')
            count = self._versions[anchor.version_id]
            if action.tool == 'metadata':
                return Observation(metadata=(dict(version_id=anchor.version_id, document_id=anchor.document_id,
                                                 filename=anchor.source, chunk_count=count),))
            result = await self._neighbors(anchor, count)

        # A cancelled worker must never grant access to an anchor it finished reading late.
        self._seen.update((p.id, p) for p in result.passages)
        return result

    async def _search(self, query: str) -> Observation:
        original = await asyncio.to_thread(lambda: chat_service.get_chat_service().retriever)
        try:
            scoped = await retrieval_snapshot(original, versions=self._versions)
        except PublishedCoverageError:
            return Observation(incomplete=True)

        result = await asyncio.to_thread(
            scoped.retrieve_advanced, query, enable_hybrid=True, enable_multi_query=False, enable_rerank=False,
        )
        hits = result['results']
        decision = select_context_results(hits)
        facts = retrieval_facts.capture(result, scoped.embedder)
        # Validate even filtered candidates against the original version ranges before exporting facts.
        snapshot = dict(retrieval=facts, source_policy='strict',
                        source='documents' if decision.answerable else 'insufficient',
                        top_relevance=decision.top_relevance, score_basis=decision.score_basis,
                        selection_reason=decision.reason,
                        context_chunk_ids=[row['id'] for row in decision.selected_documents])
        evidence = [dict(chunk_id=row['id'], relevance=row['relevance'], rank=i) for i, row in enumerate(hits)]
        if not retrieval_facts.valid_record(snapshot, evidence, versions=self._versions):
            raise ValueError('Invalid retrieval snapshot')
        passages = tuple(self._passage(row) for row in decision.selected_documents)
        self._view = scoped.vectordb
        return Observation(passages=passages, retrieval=facts)

    async def _neighbors(self, anchor: Passage, count: int) -> Observation:
        expected = {i for i in (anchor.index - 1, anchor.index + 1) if 0 <= i < count}
        if not expected:
            return Observation()
        rows = await asyncio.to_thread(self._view.get_neighbors, anchor.version_id, anchor.index, window=1)
        passages = tuple(self._passage(row) for row in rows)
        for p in passages:
            if p.version_id != anchor.version_id or p.source != anchor.source or p.index not in expected:
                raise ValueError('Invalid research neighbor')
            expected.remove(p.index)
        return Observation(passages=passages, incomplete=bool(expected))

    def _passage(self, row: dict) -> Passage:
        meta = row['metadata']
        version, seq = meta.get('version_id'), meta.get('seq')
        count = self._versions.get(version, 0)
        source, text = meta.get('file'), row.get('document')
        if (type(seq) is not int or not 0 <= seq < count or row['id'] != f'{version}_chunk_{seq}'
                or meta.get('doc_key') != version or meta.get('total_chunks', count) != count
                or meta.get('document_id') != self._documents[version]
                or not isinstance(source, str) or not source.strip() or not isinstance(text, str) or not text.strip()):
            raise ValueError('Invalid research passage')
        passage = Passage(row['id'], version, seq, text, source, self._documents[version])
        previous = self._seen.get(passage.id)
        if previous is not None and previous != passage:
            raise ValueError('Research passage changed within a version')
        return passage
