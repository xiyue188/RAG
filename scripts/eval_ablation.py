'''Recompute M1 BM25 pairs and optionally run the frozen local BGE probes on CPU.'''

import argparse
import hashlib
import inspect
import json
import os
import platform
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
REVISION = '7999e1d3359715c523056ef9478215996d62a620'
SNAPSHOT = Path.home() / '.cache/huggingface/hub/models--BAAI--bge-small-zh-v1.5/snapshots' / REVISION


def load_embedder(snapshot, constructor):
    from config import needs_query_prefix
    from rag.embedder import Embedder
    from rag.eval.variants import BGE_ZH

    snapshot = snapshot.resolve(strict=True)
    for name in ('modules.json', 'config.json', 'model.safetensors', 'tokenizer.json',
                 'tokenizer_config.json', 'vocab.txt', '1_Pooling/config.json',
                 'config_sentence_transformers.json', 'sentence_bert_config.json', 'README.md'):
        if not (snapshot / name).is_file():
            raise FileNotFoundError(snapshot / name)
    # 2.3.1 accepts device but has no local_files_only. Both use the absolute directory.
    options = {'device': 'cpu'}
    if 'local_files_only' in inspect.signature(constructor).parameters:
        options['local_files_only'] = True
    # Retain Embedder's query prefix and document encoding without its Hub constructor.
    embedder = Embedder.__new__(Embedder)
    embedder.model_name = BGE_ZH
    embedder.use_query_prefix = needs_query_prefix(BGE_ZH)
    embedder.model = constructor(str(snapshot), **options)
    return embedder


def local_probes(questions, runs, corpus):
    import torch
    from sentence_transformers import SentenceTransformer
    from rag.eval.ablation import MemoryIndex, experiment, load_cases, pool
    from rag.eval.schema import read_docs

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cases = load_cases()
    docs = pool({c.qid for c in cases}, questions, runs, read_docs(corpus))
    start = perf_counter()
    embedder = load_embedder(SNAPSHOT, SentenceTransformer)
    loaded = perf_counter()
    vectors = embedder.encode_documents([d.text for d in docs], batch_size=8, to_list=False)
    index = MemoryIndex(docs, vectors)
    embedder.encode_query('预热')
    ready = perf_counter()
    metadata = dict(model=embedder.model_name, revision=REVISION, device=str(embedder.model.device),
                    torch_threads=torch.get_num_threads(), interop=torch.get_num_interop_threads(),
                    documents=len(docs), dimensions=vectors.shape[1], load_s=loaded - start,
                    index_and_warmup_s=ready - loaded,
                    pool_sha256=hashlib.sha256('\n'.join(d.doc_id for d in docs).encode()).hexdigest())
    return metadata, experiment(index, embedder, questions, cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local-bge', action='store_true', help='include local multi-turn and rewrite probes')
    parser.add_argument('--details', action='store_true', help='include paired qids, deltas and ranked IDs')
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    sys.path.insert(0, str(ROOT))
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
                      TOKENIZERS_PARALLELISM='false', LOG_DIR='', LOG_LEVEL='ERROR',
                      OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1',
                      NUM_EXPANDED_QUERIES='2')
    from rag.eval.ablation import CASES, HISTORY, history, report
    from rag.eval.artifacts import dependency_versions, read_results
    from rag.eval.schema import read_queries

    sources = {name: ROOT / f'docs/eval/runs/{name}.jsonl' for name in HISTORY}
    queries = ROOT / 'data/eval/t2ranking_queries.jsonl'
    corpus = ROOT / 'data/eval/t2ranking_corpus.jsonl'
    inputs = [queries, *sources.values()]
    if args.local_bge:
        inputs.extend([corpus, CASES])
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    questions = read_queries(queries)
    runs = {k: list(read_results(path, expected_variant=k)) for k, path in sources.items()}
    if any(r.schema_version != 1 for rows in runs.values() for r in rows):
        raise ValueError('A5 requires M1 history')
    output = dict(sha256=hashes, versions=dependency_versions(), python=platform.python_version())
    comparisons = {'bm25': history(questions, runs)}
    if args.local_bge:
        output['local'], probes = local_probes(questions, runs, corpus)
        comparisons.update(probes)
    output['comparisons'] = {k: report(rows, args.details) for k, rows in comparisons.items()}
    print(json.dumps(output, ensure_ascii=False, allow_nan=False))
    return int(any(row.failures for rows in comparisons.values() for row in rows))


if __name__ == '__main__':
    sys.exit(main())
