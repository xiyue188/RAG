"""Exercise publication at the shared workflow boundary, not the SQL helper alone."""
import asyncio
from types import SimpleNamespace

import pytest

import config
from backend.adapters.streaming_ingestion import StreamingIngestionAdapter
from backend.repositories.ingest import IngestTaskRepository
from backend.services.document_service import DocumentService
from rag.ingestion import DocumentIngestion


class Store:
    collection_name = config.PUBLISHED_COLLECTION
    name = collection_name
    fail = None

    def __init__(self):
        self.rows = {}

    def get_collection(self):
        return self

    def add(self, *, ids, documents, metadatas, embeddings):
        for key, text, meta, vector in zip(ids, documents, metadatas, embeddings, strict=True):
            if self.fail == 'write':
                raise RuntimeError('write')
            self.rows[key] = (text, meta, vector)
            if self.fail == 'partial':
                return

    def get(self, ids=None, where=None, include=None):
        keys = [k for k, (_, m, _) in self.rows.items() if
                (ids is None or k in ids) and (not where or all(m[a] == b for a,b in where.items()))]
        keys.reverse()
        return dict(ids=keys, documents=[self.rows[k][0] for k in keys],
                    metadatas=[self.rows[k][1] for k in keys], embeddings=[self.rows[k][2] for k in keys])

    def delete_by_file(self, name):
        self.rows.clear()

    def count(self):
        return len(self.rows)


@pytest.fixture
def library(tmp_path, redis_disabled):
    store = Store()
    encoder = SimpleNamespace(encode_documents=lambda texts, to_list: [[1., 0.] for _ in texts])
    ingestion = DocumentIngestion(store, encoder)
    adapter = StreamingIngestionAdapter(ingestion)
    async def upload(text, **options):
        path = tmp_path / (str(len(list(tmp_path.glob('*.md')))) + '.md')
        path.write_text(text, encoding='utf-8')
        events = [event async for event in adapter.ingest_file_stream(str(path), 'a.md', **options)]
        return events[-1]
    return store, upload


def target(data):
    return dict(document_id=data['document_id'], expected_version=data['version_id'])


@pytest.mark.asyncio
async def test_unspecified_duplicate_cannot_destroy_original(db, library):
    store, upload = library
    assert (await upload('old'))['type'] == 'upload_complete'
    store.fail = 'write'
    assert (await upload('bad'))['type'] == 'error'
    assert [r[0] for r in store.rows.values()] == ['old']


@pytest.mark.asyncio
@pytest.mark.parametrize('fault', ['write', 'partial', 'empty', 'duplicate'])
async def test_failed_replacement_is_invisible_after_reopen(db, library, fault):
    store, upload = library
    old = (await upload('old'))['data']
    store.fail = fault
    result = await upload(' ' if fault == 'empty' else 'N' * 701,
                          **({} if fault == 'duplicate' else target(old)))
    assert result['type'] == 'error'
    await db.dispose_engine()
    svc = DocumentService(store)
    assert [r['content'] for r in await svc.get_chunks('a.md')] == ['old']
    assert (await svc.list_documents())[0]['version_id'] == old['version_id']
    assert (config.ORIGINALS_DIR / old['version_id']).read_bytes() == b'old'


@pytest.mark.asyncio
async def test_only_one_concurrent_replacement_wins_and_stale_delete_fails(db, library):
    store, upload = library
    first = (await upload('old'))['data']
    answers = await asyncio.gather(upload('A' * 501, **target(first)), upload('B' * 501, **target(first)))
    assert sorted(a['type'] for a in answers) == ['error', 'upload_complete']
    svc = DocumentService(store)
    current, = await svc.list_documents()
    assert current['document_id'] == first['document_id'] and current['version_id'] != first['version_id']
    chunks = await svc.get_chunks('a.md')
    assert [len(c['content']) for c in chunks] == [500, 101]
    assert chunks[0]['content'][0] == chunks[1]['content'][0]
    with pytest.raises(ValueError):
        await svc.delete_document('a.md', expected_version=first['version_id'])
    assert await svc.delete_document('a.md', expected_version=current['version_id']) == 2
    assert await svc.list_documents() == []
    assert await svc.get_chunks('a.md') == []
    assert any(row[0] == 'old' for row in store.rows.values())


@pytest.mark.asyncio
async def test_late_worker_cannot_publish(db, library):
    store, upload = library
    async with db.session_scope() as s:
        repo = IngestTaskRepository(s)
        await repo.create(task_id='late', filename='a.md', size_bytes=1)
        await repo.mark_running('late')
        await repo.mark_error('late', error='timeout')
    assert (await upload('x', task_id='late'))['type'] == 'error'
    assert not await DocumentService(store).list_documents()


@pytest.mark.asyncio
async def test_original_and_chunks_share_one_snapshot(db, tmp_path):
    path = tmp_path / 'input.md'
    path.write_bytes(b'original')
    store = Store()
    def encode(texts, to_list):
        path.write_bytes(b'different')
        return [[0., 1.]]
    adapter = StreamingIngestionAdapter(DocumentIngestion(store, SimpleNamespace(encode_documents=encode)))
    events = [e async for e in adapter.ingest_file_stream(path, 'input.md')]
    version = events[-1]['data']['version_id']
    assert store.rows[f'{version}_chunk_0'][0] == 'original'
    assert (config.ORIGINALS_DIR / version).read_bytes() == b'original'


def test_cli_rejects_overwrite_before_mutating_existing_chunks(tmp_path):
    store = Store()
    encoder = SimpleNamespace(encode_documents=lambda texts, to_list: [[1., 0.] for _ in texts])
    cli = DocumentIngestion(store, encoder)
    path = tmp_path / 'file.md'
    path.write_bytes(b'old')
    assert cli.ingest_file(path) == 1
    path.write_bytes(b'new')
    with pytest.raises(ValueError, match='版本'):
        cli.ingest_file(path)
    assert [r[0] for r in store.rows.values()] == ['old']


@pytest.mark.asyncio
@pytest.mark.parametrize('vector', [None, [1.], [float('nan'), 0.], [0., 1.]])
async def test_metadata_without_matching_vector_is_not_publishable(db, library, vector, monkeypatch):
    store, upload = library
    first = (await upload('old'))['data']
    get = store.get
    def broken(**kwargs):
        reply = get(**kwargs)
        reply['embeddings'] = [vector]
        return reply
    monkeypatch.setattr(store, 'get', broken)
    assert (await upload('new', **target(first)))['type'] == 'error'
    assert (await DocumentService(store).list_documents())[0]['version_id'] == first['version_id']


@pytest.mark.asyncio
async def test_changing_models_cannot_publish_a_different_filename(db, library, monkeypatch, tmp_path):
    store, upload = library
    first = (await upload('old'))['data']
    path = tmp_path / 'b.md'
    path.write_bytes(b'new')
    with monkeypatch.context() as m:
        m.setattr(config, 'PUBLISHED_COLLECTION', 'another')
        m.setattr(store, 'collection_name', 'another')
        encoder = SimpleNamespace(encode_documents=lambda texts, to_list: [[1., 0.]])
        handler = StreamingIngestionAdapter(DocumentIngestion(store, encoder))
        events = [e async for e in handler.ingest_file_stream(path, 'b.md')]
        assert events[-1]['type'] == 'error'
    assert len(store.rows) == 1
    assert (await DocumentService(store).list_documents())[0]['version_id'] == first['version_id']


@pytest.mark.asyncio
@pytest.mark.parametrize('committed', [False, True])
async def test_commit_failure_or_lost_receipt(db, library, monkeypatch, committed):
    from sqlalchemy.ext.asyncio import AsyncSession
    from backend.db.models import DocumentVersion

    store, upload = library
    old = (await upload('old'))['data']
    commit = AsyncSession.commit
    async def disconnect(session):
        if any(isinstance(obj, DocumentVersion) for obj in session.new):
            if committed:
                await commit(session)
            raise OSError('connection closed')
        await commit(session)
    monkeypatch.setattr(AsyncSession, 'commit', disconnect)
    reply = await upload('new', **target(old))
    current, = await DocumentService(store).list_documents()
    if committed:
        assert reply['type'] == 'upload_complete'
        assert current['version_id'] == reply['data']['version_id'] != old['version_id']
    else:
        assert reply['type'] == 'error'
        assert current['version_id'] == old['version_id']
