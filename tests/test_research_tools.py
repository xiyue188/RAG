"""Run-scoped, read-only evidence tools."""
import asyncio
import json
from threading import Event, get_ident

import pytest

from backend.services import chat_service
from backend.services.libraries import LibraryScope
from backend.services.research_tools import ResearchTools
from identity_browser_library import ocean_retriever
from rag import Retriever
from rag.research.engine import run_research
from rag.research.types import Action, Observation, Passage

pytestmark = pytest.mark.asyncio
SCOPE = LibraryScope('kb', 'member', False, (('doc', 'v', 3),))
SEARCH = Action('search', 'subsidy')
HIT = Passage('v_chunk_1', 'v', 1, 'subsidy policy', 'policy.md', 'doc')


@pytest.fixture
def library(tmp_path, monkeypatch):
    with ocean_retriever(tmp_path / 'chroma') as retriever:
        monkeypatch.setattr(chat_service, '_chat_service_instance', chat_service.ChatService())
        chat_service.get_chat_service().retriever = retriever
        # A retired version has the same filename and a colliding neighbor doc_key.
        retriever.vectordb.add(
            ids=['v_chunk_0', 'v_chunk_1', 'v_chunk_2', 'old_chunk_0'],
            embeddings=[[-1., 0.], [1., 0.], [-.8, .6], [1., 0.]],
            documents=['eligibility', HIT.text, '100 per month', 'subsidy from old version'],
            metadatas=[dict(document_id='doc', version_id=version, file='policy.md', doc_key='v',
                            total_chunks=count, seq=i, private_note='do not export')
                       for version, count, i in [('v', 3, 0), ('v', 3, 1), ('v', 3, 2), ('old', 1, 0)]],
        )
        yield retriever


async def test_empty_selection_skips_storage_and_embedding(monkeypatch):
    def unexpected(self):
        pytest.fail('empty selection opened the library')

    monkeypatch.setattr(chat_service.ChatService, 'retriever', property(unexpected))
    for all_documents in (True, False):
        tools = ResearchTools(LibraryScope('kb', 'member', all_documents, ()))
        assert await tools(SEARCH) == Observation()


@pytest.mark.parametrize('action', [
    Action('web', 'subsidy'), Action('search', '  '), Action('search', 'a\x00b'),
    Action('search', 'x' * 2001), Action('search', 'subsidy', 'v_chunk_1'),
    Action('search', 123), Action('search', 'subsidy', None),
    Action('neighbors'), Action('metadata', anchor=[]), {'tool': 'search', 'query': 'subsidy'},
    Action('neighbors', anchor='v_chunk_1'), Action('metadata', anchor='v_chunk_1'),
])
async def test_closed_parameters_and_unseen_anchors(action):
    with pytest.raises(ValueError):
        await ResearchTools(SCOPE)(action)


async def test_scoped_hybrid_search_records_rejections_without_exporting_text(library, monkeypatch):
    thread = get_ident()
    queries = []
    encode = library.embedder.encode_query

    def load(self):
        assert get_ident() != thread
        return library

    def track(query, *, to_list):
        assert get_ident() != thread
        queries.append(query)
        return encode(query, to_list=to_list)

    class NoGeneration:
        def generate(self, *args, **kwargs):
            pytest.fail('research triggered a generation request')

    monkeypatch.setattr(chat_service.ChatService, 'retriever', property(load))
    monkeypatch.setattr(library.embedder, 'encode_query', track)
    monkeypatch.setattr(library, 'llm', NoGeneration())
    monkeypatch.setattr('rag.retriever.ENABLE_MULTI_QUERY', True)
    monkeypatch.setattr('rag.retriever.ENABLE_HYBRID', False)
    result = await ResearchTools(SCOPE)(SEARCH)
    assert queries == ['subsidy']
    assert result.passages == (HIT,) and not result.incomplete
    facts = result.retrieval
    assert facts['method'] == 'hybrid' and facts['shadow']['n_scored'] == 3
    assert [(row['chunk_id'], row['reason']) for row in facts['selection']['pool']] == [
        ('v_chunk_1', 'selected'), ('v_chunk_2', 'below_threshold'), ('v_chunk_0', 'below_threshold')]
    assert 'subsidy' not in json.dumps(facts, allow_nan=False)


async def test_low_signal_candidate_is_not_a_context_passage(library, monkeypatch):
    monkeypatch.setattr(library.embedder, 'encode_query', lambda query, *, to_list: [0., -1.])
    tools = ResearchTools(SCOPE)
    result = await tools(SEARCH)
    assert result.passages == () and not result.incomplete
    rows = result.retrieval['selection']['pool']
    assert any(row['chunk_id'] == HIT.id and row['reason'] == 'selected' for row in rows)
    with pytest.raises(ValueError):
        await tools(Action('metadata', anchor=HIT.id))


async def test_missing_published_chunk_is_incomplete(library):
    library.vectordb.collection.delete(ids=['v_chunk_2'])
    assert await ResearchTools(SCOPE)(SEARCH) == Observation(incomplete=True)


async def test_unavailable_store_is_a_failure(library, monkeypatch):
    def offline(self, **kwargs):
        raise RuntimeError('Chroma unavailable')

    monkeypatch.setattr(type(library.vectordb.collection), 'get', offline)
    with pytest.raises(RuntimeError, match='Chroma unavailable'):
        await ResearchTools(SCOPE)(SEARCH)


@pytest.mark.parametrize('damage', ['foreign_candidate', 'wrong_document', 'missing_filename'])
async def test_reject_inconsistent_snapshot_before_returning_any_anchor(library, monkeypatch, damage):
    advanced = Retriever.retrieve_advanced

    def damaged(self, *args, **kwargs):
        result = advanced(self, *args, **kwargs)
        if damage == 'foreign_candidate':
            result['selection']['pool'][-1]['chunk_id'] = 'old_chunk_0'
        elif damage == 'wrong_document':
            result['results'][0]['metadata']['document_id'] = 'another'
        else:
            result['results'][0]['metadata'].pop('file')
        return result

    monkeypatch.setattr(Retriever, 'retrieve_advanced', damaged)
    tools = ResearchTools(SCOPE)
    with pytest.raises(ValueError, match='[Ss]napshot|[Pp]assage'):
        await tools(SEARCH)
    with pytest.raises(ValueError):
        await tools(Action('neighbors', anchor=HIT.id))


async def test_only_passages_returned_by_this_run_can_be_anchors(library):
    tools = ResearchTools(SCOPE)
    await tools(SEARCH)
    for name in ('neighbors', 'metadata'):
        for bad in (Action(name, anchor='old_chunk_0'), Action(name, anchor='v_chunk_0'),
                    Action(name, query='extra', anchor=HIT.id), Action('other', anchor=HIT.id)):
            with pytest.raises(ValueError):
                await tools(bad)
        with pytest.raises(ValueError):
            await ResearchTools(SCOPE)(Action(name, anchor=HIT.id))
    result = await tools(Action('metadata', anchor=HIT.id))
    assert result == Observation(metadata=({'version_id': 'v', 'document_id': 'doc',
                                           'filename': 'policy.md', 'chunk_count': 3},))


async def test_neighbors_are_ordered_scoped_and_can_be_used_at_both_edges(library, monkeypatch):
    tools = ResearchTools(SCOPE)
    await tools(SEARCH)
    thread = get_ident()
    collection = type(library.vectordb.collection)
    get = collection.get

    def read(self, *args, **kwargs):
        assert get_ident() != thread
        return get(self, *args, **kwargs)

    monkeypatch.setattr(collection, 'get', read)
    result = await tools(Action('neighbors', anchor=HIT.id))
    assert result == Observation(passages=(
        Passage('v_chunk_0', 'v', 0, 'eligibility', 'policy.md', 'doc'),
        Passage('v_chunk_2', 'v', 2, '100 per month', 'policy.md', 'doc'),
    ))
    for edge in result.passages:
        assert await tools(Action('neighbors', anchor=edge.id)) == Observation(passages=(HIT,))
        assert (await tools(Action('metadata', anchor=edge.id))).metadata[0]['version_id'] == 'v'


async def test_neighbor_missing_after_search_marks_coverage_gap(library):
    tools = ResearchTools(SCOPE)
    await tools(SEARCH)
    library.vectordb.collection.delete(ids=['v_chunk_2'])
    result = await tools(Action('neighbors', anchor=HIT.id))
    assert result.incomplete
    assert [p.id for p in result.passages] == ['v_chunk_0']


async def test_neighbor_from_another_selected_version_cannot_be_exported(library):
    scope = LibraryScope('kb', 'member', True, (('doc', 'v', 3), ('other', 'v2', 1)))
    library.vectordb.add(ids=['v2_chunk_0'], documents=['unrelated'], embeddings=[[-1., 0.]],
                         metadatas=[dict(document_id='other', version_id='v2', doc_key='v2',
                                         file='other.md', seq=0, total_chunks=1)])
    tools = ResearchTools(scope)
    await tools(SEARCH)
    library.vectordb.collection.update(ids=['v2_chunk_0'], metadatas=[{'doc_key': 'v'}])
    with pytest.raises(ValueError, match='[Nn]eighbor|[Pp]assage'):
        await tools(Action('neighbors', anchor=HIT.id))
    with pytest.raises(ValueError):
        await tools(Action('metadata', anchor='v2_chunk_0'))


async def test_second_search_cannot_rebind_an_existing_anchor(library):
    tools = ResearchTools(SCOPE)
    await tools(SEARCH)
    library.vectordb.collection.update(ids=[HIT.id], metadatas=[{'file': 'changed.md'}])
    with pytest.raises(ValueError):
        await tools(Action('search', 'policy'))
    result = await tools(Action('metadata', anchor=HIT.id))
    assert result.metadata[0]['filename'] == 'policy.md'


async def test_cancelled_search_does_not_authorize_late_hits(library, monkeypatch):
    tools = ResearchTools(SCOPE)
    loop = asyncio.get_running_loop()
    ready, finished = asyncio.Event(), asyncio.Event()
    release = Event()
    advanced = Retriever.retrieve_advanced

    def delayed(self, *args, **kwargs):
        result = advanced(self, *args, **kwargs)
        loop.call_soon_threadsafe(ready.set)
        assert release.wait(timeout=10)
        loop.call_soon_threadsafe(finished.set)
        return result

    monkeypatch.setattr(Retriever, 'retrieve_advanced', delayed)
    task = asyncio.create_task(tools(SEARCH))
    try:
        await asyncio.wait_for(ready.wait(), timeout=10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()
    await asyncio.wait_for(finished.wait(), timeout=10)
    with pytest.raises(ValueError):
        await tools(Action('metadata', anchor=HIT.id))


async def test_adaptive_lookup_can_cite_the_heading_and_its_continuation(library):
    library.vectordb.collection.update(ids=[HIT.id, 'v_chunk_2'], documents=['网络补贴', '每月 100 元。'],
                                       embeddings=[[1., 0.], [-.8, .6]])
    report = await run_research('每月网络补贴是多少？', ResearchTools(SCOPE))
    assert report['complete']
    assert [step['action']['tool'] for step in report['steps']] == ['search', 'neighbors']
    assert report['claims'][0]['citations'] == [HIT.id, 'v_chunk_2']
    assert {item['source'] for item in report['evidence']} == {'policy.md'}
