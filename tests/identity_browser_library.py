"""Imported only after the loopback process has isolated its configuration."""
from contextlib import contextmanager
from hashlib import sha256
from unittest.mock import patch
from uuid import UUID, uuid5

from chromadb.segment import SegmentManager, VectorReader
from chromadb.telemetry.product.posthog import Posthog
from sqlalchemy import select

import config
from backend.db.models import Document, DocumentVersion, Library, User
from backend.db.session import session_scope
from backend.services.retrieval_snapshot import retrieval_snapshot
from rag import Retriever, VectorDB
from test_retrieval_snapshot import _Embedder


SAMPLES = {
    '海洋碳汇.md': '海洋碳汇观测记录中，浮游植物通过光合作用固定碳，部分有机碳随颗粒下沉到深海。',
    '深海热泉.md': '深海热泉观测记录中，海水沿裂隙渗入海底，受热后携带溶解的矿物质重新喷出。',
}


@contextmanager
def ocean_retriever(path):
    # Chroma 0.4.22 still invokes capture with anonymized telemetry disabled.
    with patch.object(Posthog, 'capture', lambda self, event: None):
        store = VectorDB(db_path=str(path), collection_name=config.PUBLISHED_COLLECTION)
        system = store.client._system
        try:
            retriever = Retriever(store, _Embedder())
            retriever._reranker = None  # Never fetch a CrossEncoder for an optional rerank request.
            yield retriever
        finally:
            try:
                if store.collection is not None:
                    segment = system.instance(SegmentManager).get_segment(store.collection.id, VectorReader)
                    segment.close_persistent_index()
            finally:
                system.stop()


async def seed_library(retriever):
    async with session_scope() as sql:
        owner = (await sql.scalars(select(User.id).where(User.username == 'alice'))).one()
        library = uuid5(UUID(owner), 'ocean-science')
        kb_id = str(library)
        fresh = await sql.get(Library, kb_id) is None
        if fresh:
            sql.add(Library(id=kb_id, name='海洋科学', owner_id=owner))

        versions = {}
        for filename, text in SAMPLES.items():
            digest = sha256(text.encode('utf-8')).hexdigest()
            document = uuid5(library, filename)
            version = str(uuid5(document, digest))
            versions[version] = 1
            if not fresh:
                continue
            doc_id = str(document)
            sql.add(Document(id=doc_id, kb_id=kb_id, filename=filename))
            await sql.flush()
            sql.add(DocumentVersion(id=version, document_id=doc_id, active=True, chunk_count=1,
                                    collection_name=config.PUBLISHED_COLLECTION, source_sha256=digest))
            # Stable IDs let a retry finish interrupted seeding before the SQL catalog is committed.
            retriever.vectordb.collection.upsert(
                ids=[f'{version}_chunk_0'], embeddings=[[1.0, 0.0]], documents=[text],
                metadatas=[dict(document_id=doc_id, version_id=version, doc_key=version, file=filename,
                                total_chunks=1, seq=0, category='海洋科学')],
            )
        await retrieval_snapshot(retriever, versions=versions)
