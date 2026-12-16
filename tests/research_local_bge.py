"""Optional offline integration probe. Requires the same pinned local BGE snapshot as M3C."""
import asyncio
import os
import sys
import tempfile
from pathlib import Path


async def probe(folder):
    import torch
    from sentence_transformers import SentenceTransformer
    from scripts.eval_ablation import load_embedder, SNAPSHOT, REVISION
    from identity_browser_library import ocean_retriever
    from backend.services import chat_service
    from backend.services.libraries import LibraryScope
    from backend.services.research_tools import ResearchTools
    from rag.research.engine import run_research

    torch.set_num_threads(2)
    with ocean_retriever(folder) as retriever:
        retriever.embedder = load_embedder(SNAPSHOT, SentenceTransformer)
        chat_service.get_chat_service().retriever = retriever
        texts = ['网络补贴每月 100 元。', '北区网络补贴每月 100 元。', '南区网络补贴每月 150 元。']
        documents = [(f'd{i}', f'v{i}', 1) for i in range(len(texts))]
        retriever.vectordb.add(
            ids=[f'{v}_chunk_0' for _, v, _ in documents], documents=texts,
            embeddings=retriever.embedder.encode_documents(texts),
            metadatas=[dict(file=f'{doc}.txt', document_id=doc, version_id=v, doc_key=v, seq=0, total_chunks=1)
                       for doc, v, _ in documents],
        )
        print(retriever.embedder.model_name, REVISION)
        for prefix, selected, reason, ids in [('', documents[:1], 'sufficient', {0}),
                                              ('', documents[1:], 'clarify', {1, 2}),
                                              ('北区', documents[1:], 'sufficient', {1})]:
            scope = LibraryScope('probe', None, False, tuple(selected))
            report = await run_research(prefix + '每月网络补贴是多少？', ResearchTools(scope))
            tools = [step['action']['tool'] for step in report['steps']]
            cited = {ref for c in report['claims'] for ref in c['citations']}
            print(prefix or 'unspecified', report['reason'], tools, sorted(cited))
            assert report['reason'] == reason and cited == {f'v{i}_chunk_0' for i in ids}
            assert tools == (['search', 'metadata', 'metadata'] if not prefix and len(ids) == 2 else ['search'])


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
                      LOG_DIR='', LOG_LEVEL='ERROR', TOKENIZERS_PARALLELISM='false')
    with tempfile.TemporaryDirectory() as root:
        asyncio.run(probe(Path(root) / 'chroma'))
