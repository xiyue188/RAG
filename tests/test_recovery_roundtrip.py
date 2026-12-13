'''Offline recovery of synthetic originals, historical evidence and a Chroma index.'''

import json
import multiprocessing
import shutil
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from hashlib import sha256
from pathlib import Path

import pytest

from scripts.recovery_check import check_document


COLLECTION = 'recovery__tiny_3d_v1'


def _chroma_worker(path, batch):
    import chromadb
    from chromadb.config import Settings
    from chromadb.telemetry.product.posthog import Posthog

    # Chroma 0.4.22 still calls PostHog when disabled. Stop dispatch in this child only.
    Posthog.capture = lambda self, event: None
    client = chromadb.PersistentClient(
        path=str(path), settings=Settings(anonymized_telemetry=False),
    )
    if batch is not None:
        collection = client.create_collection(
            batch.pop('name'), embedding_function=None, metadata=batch.pop('settings'),
        )
        collection.add(**batch)
        return

    collection = client.get_collection(COLLECTION, embedding_function=None)
    fields = ['documents', 'metadatas', 'embeddings']
    result = collection.get(include=fields)
    return collection.name, collection.metadata, {key: result[key] for key in ['ids', *fields]}


def _chroma(root, batch=None):
    # A fresh process releases Windows file handles and bypasses Chroma's client cache.
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context('spawn')) as pool:
        return pool.submit(_chroma_worker, root / 'chroma', batch).result()


@pytest.mark.asyncio
async def test_reopened_evidence_resolves_to_original_chunks(tmp_path, db, monkeypatch):
    import config
    from backend.repositories import EvidenceRepository, RunRepository

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('USERPROFILE', str(tmp_path))
    monkeypatch.setenv('HOME', str(tmp_path))
    assert Path(db.get_engine().url.database) == tmp_path / 'test.db'
    backup = tmp_path / 'backup'
    restored = tmp_path / 'restored'

    # Fixed chunk boundaries: recovery must not depend on the current parser or encoder.
    east, west = 'policy_bfe877a3', 'policy_a818ccb6'
    fixtures = [
        ('east', east, ['# East\n\n' + 'A' * 501, '|Days|\n|---|\n|3|']),
        ('west', west, ['# West\n\n|Days|\n|---|\n|7|']),
    ]
    expected = {}
    chunks, metadata = {}, []
    for category, key, parts in fixtures:
        path = tmp_path / 'originals' / category / 'policy.md'
        path.parent.mkdir(parents=True)
        path.write_bytes('\n\n'.join(parts).encode())
        mapping = {f'{key}_chunk_{i}': text for i, text in enumerate(parts)}
        expected[key] = dict(source_sha256=sha256(path.read_bytes()).hexdigest(),
                             collection=COLLECTION, chunks=mapping)
        chunks.update(mapping)
        metadata.extend(dict(file=path.name, category=category, doc_key=key,
                             seq=i, total_chunks=len(parts)) for i in range(len(parts)))

    vectors = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
    settings = {'hnsw:space': 'cosine', 'model': 'tiny_3d_v1'}
    _chroma(tmp_path, dict(name=COLLECTION, settings=settings,
                           ids=list(chunks), documents=list(chunks.values()),
                           metadatas=metadata, embeddings=vectors))
    cited = f'{east}_chunk_1'
    async with db.session_scope() as session:
        runs, evidence = RunRepository(session), EvidenceRepository(session)
        run = await runs.create(query='How many days in the east?')
        await evidence.bulk_insert(run.id, [
            dict(chunk_id=f'{west}_chunk_0', file='policy.md'),
            dict(chunk_id=cited, file='policy.md'),
        ])
        await evidence.mark_used(run.id, [cited])
        await runs.finish(run.id)
    await db.dispose_engine()

    name, options, exported = _chroma(tmp_path)
    exported.update(name=name, settings=options)
    assert name == COLLECTION

    # Both writers are closed. Fingerprint only this test's synthetic source files.
    def source_hashes():
        files = [tmp_path / 'test.db']
        for folder in ('originals', 'chroma'):
            files.extend(p for p in (tmp_path / folder).rglob('*') if p.is_file())
        return {p: sha256(p.read_bytes()).hexdigest() for p in files}

    before = source_hashes()
    # Only originals are copied as files. Rebuild the index from its logical export.
    for src, dst in [(tmp_path, backup), (backup, restored)]:
        dst.mkdir()
        shutil.copytree(src / 'originals', dst / 'originals')
        uri = (src / 'test.db').as_uri() + '?mode=ro'
        with closing(sqlite3.connect(uri, uri=True)) as reader:
            with closing(sqlite3.connect(dst / 'test.db')) as writer:
                reader.backup(writer)

    snapshot = backup / 'chunks.json'
    snapshot.write_text(json.dumps(exported), encoding='utf-8')
    batch = json.loads(snapshot.read_text(encoding='utf-8'))
    _chroma(restored, batch)
    name, options, actual = _chroma(restored)
    assert options == settings

    restored_db = restored / 'test.db'
    monkeypatch.setattr(config, 'DATABASE_URL', f'sqlite+aiosqlite:///{restored_db.as_posix()}')
    assert Path(db.get_engine().url.database) == restored_db
    async with db.session_scope() as session:
        replay = await RunRepository(session).get_by_trace(run.trace_id)
    assert source_hashes() == before
    assert replay is not None and replay.status == 'ok'
    assert [(e.chunk_id, e.used_in_answer) for e in replay.evidence] == [
        (f'{west}_chunk_0', False), (cited, True),
    ]
    assert len(actual['ids']) == len(chunks)
    for row in replay.evidence:
        assert row.chunk_id in actual['ids'], f'Unresolved evidence: {row.chunk_id}'
        index = actual['ids'].index(row.chunk_id)
        assert actual['metadatas'][index]['file'] == row.file
        assert actual['documents'][index] == chunks[row.chunk_id]

    assert dict(zip(actual['ids'], actual['embeddings'], strict=True)) == dict(zip(chunks, vectors))
    assert dict(zip(actual['ids'], actual['metadatas'], strict=True)) == dict(zip(chunks, metadata))
    for category, key, _ in fixtures:
        indices = [i for i, meta in enumerate(actual['metadatas']) if meta['doc_key'] == key]
        problems = check_document(
            expected[key], source=(restored / 'originals' / category / 'policy.md').read_bytes(),
            collection=name, ids=[actual['ids'][i] for i in indices],
            documents=[actual['documents'][i] for i in indices],
            seq=[actual['metadatas'][i]['seq'] for i in indices],
        )
        assert problems == set(), (category, problems)
