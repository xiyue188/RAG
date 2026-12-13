"""SQL owns visibility; Chroma owns retained content for each immutable version."""
from threading import get_ident
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

import config
from backend.db.models import Document, DocumentVersion
from backend.services.document_service import DocumentService

pytestmark = pytest.mark.asyncio


class Collection:
    collection_name = config.PUBLISHED_COLLECTION

    def __init__(self):
        self.calls = []
        self.payload = dict(ids=['v_chunk_1', 'v_chunk_0'], documents=['second', 'first'],
                            metadatas=[dict(version_id='v', seq=i) for i in (1, 0)])

    def get_collection(self):
        return self

    def get(self, *, where, include):
        self.calls.append((get_ident(), where, include))
        return self.payload


@pytest_asyncio.fixture
async def service(db):
    async with db.session_scope() as session:
        for doc, kb in [('doc', 'local'), ('other', 'other-kb')]:
            session.add(Document(id=doc, filename='a.md', kb_id=kb))
        await session.flush()
        for ver, doc in [('v', 'doc'), ('old', 'doc'), ('outside', 'other')]:
            session.add(DocumentVersion(id=ver, document_id=doc, active=ver != 'old',
                                        source_sha256='1'*64, chunk_count=2,
                                        collection_name=config.PUBLISHED_COLLECTION))
    return DocumentService(Collection())


async def test_list_and_stats_only_use_catalog(service):
    assert await service.list_documents() == [dict(file='a.md', category='uploaded', chunks=None,
        document_id='doc', version_id='v', chunk_count=2)]
    assert await service.stats() == dict(total_chunks=2, vectordb_name=config.PUBLISHED_COLLECTION)
    assert await service.get_chunks('missing.md') == []
    assert not service._vectordb.calls


async def test_preview_in_sequence_off_event_loop(service):
    chunks = await service.get_chunks('a.md')
    assert chunks == [dict(id='v_chunk_0', content='first', index=0),
                      dict(id='v_chunk_1', content='second', index=1)]
    assert (await service.list_documents(include_chunks=True))[0]['chunks'] == chunks
    assert len(service._vectordb.calls) == 2
    for thread, where, include in service._vectordb.calls:
        assert thread != get_ident()
        assert where == {'version_id': 'v'}
        assert set(include) == {'documents', 'metadatas'}


@pytest.mark.parametrize('failure', ['missing', 'seq', 'key', 'blank', 'wrong_version'])
async def test_damaged_preview_is_not_a_success(service, failure):
    raw = service._vectordb.payload
    if failure == 'missing':
        for values in raw.values():
            values.pop()
    elif failure == 'seq':
        raw['metadatas'][0]['seq'] = 0
    elif failure == 'key':
        raw['ids'][0] = 'other_chunk_1'
    elif failure == 'blank':
        raw['documents'][0] = ' '
    else:
        raw['metadatas'][0]['version_id'] = 'old'
    with pytest.raises(RuntimeError):
        await service.get_chunks('a.md')


async def test_model_change_does_not_look_like_an_empty_library(service, monkeypatch):
    monkeypatch.setattr(config, 'PUBLISHED_COLLECTION', 'different')
    with pytest.raises(RuntimeError, match='模型'):
        await service.list_documents()


@pytest.mark.parametrize('failure', [None, RuntimeError('cache unavailable')])
async def test_retirement_survives_notification_failure_and_reopen(service, db, redis_disabled,
                                                                 monkeypatch, failure):
    bump = AsyncMock(side_effect=failure)
    monkeypatch.setattr(redis_disabled, 'bump_kb_version', bump)
    assert await service.delete_document('missing.md', 'v') == 0
    bump.assert_not_awaited()
    assert await service.delete_document('a.md', 'v') == 2
    bump.assert_awaited_once()
    await db.dispose_engine()
    assert not await service.list_documents()
    async with db.session_scope() as session:
        assert not (await session.get(DocumentVersion, 'v')).active
        assert (await session.get(DocumentVersion, 'outside')).active
    assert len(service._vectordb.payload['ids']) == 2
    assert not service._vectordb.calls


async def test_stale_preview_rejected_before_chroma(service, monkeypatch):
    from fastapi import HTTPException
    from backend.api import routes

    monkeypatch.setattr(routes, 'get_document_service', lambda: service)
    for name in ['a.md', 'deleted.md']:
        with pytest.raises(HTTPException) as failure:
            await routes.get_document_chunks(name, expected_version='old')
        assert failure.value.status_code == 409
    assert not service._vectordb.calls
    assert (await routes.get_document_chunks('a.md', expected_version='v'))[0].content == 'first'
