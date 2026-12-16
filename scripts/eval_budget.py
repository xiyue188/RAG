"""Collect and replay the offline M3C-13 reranker budget experiment."""

import argparse
import inspect
import json
import os
import platform
import sys
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def load_encoder(encoder_type, snapshot):
    # 2.3.1 only accepts a local path and device. Offline flags precede all HF imports.
    snapshot = snapshot.resolve(strict=True)
    if not snapshot.is_dir():
        raise NotADirectoryError(snapshot)
    options = {'device': 'cpu'}
    if 'local_files_only' in inspect.signature(encoder_type).parameters:
        options['local_files_only'] = True
    encoder = encoder_type(str(snapshot), **options)
    module = encoder if hasattr(encoder, 'parameters') else encoder.model
    devices = {str(p.device) for p in module.parameters()}
    if devices != {'cpu'}:
        raise RuntimeError('expected CPU model parameters')
    return encoder, devices.pop()


def collect(path, hashes, cases):
    import torch
    from sentence_transformers import CrossEncoder
    from rag.eval.budget import BUDGETS, MODEL, REVISION, measure
    from rag.retriever import Retriever

    if path.exists():
        raise FileExistsError(path)
    torch.set_num_threads(5)
    torch.set_num_interop_threads(1)
    cache = Path.home() / '.cache/huggingface/hub/models--BAAI--bge-reranker-base/snapshots'
    start = perf_counter()
    # Skip Retriever.__init__ so no embedding model or live vector database is opened.
    retriever = Retriever.__new__(Retriever)
    retriever._reranker, device = load_encoder(CrossEncoder, cache / REVISION)
    loaded = perf_counter()
    first = next(iter(cases.values()))
    retriever._rerank_results(first['query'], first['pool'][:1], top_k=1)
    warmed = perf_counter()
    params = inspect.signature(retriever._reranker.predict).parameters
    activation_arg = next(k for k in ('activation_fn', 'activation_fct') if k in params)
    packages = ('torch', 'sentence-transformers', 'transformers', 'tokenizers', 'huggingface-hub')
    meta = dict(schema='m3c-budget-v1', inputs=hashes, model=MODEL, revision=REVISION,
                device=device, threads=torch.get_num_threads(), torch_runtime=str(torch.__version__),
                interop=torch.get_num_interop_threads(), python=platform.python_version(),
                platform=platform.platform(), versions={p: version(p) for p in packages},
                activation='Identity', activation_arg=activation_arg,
                load_s=loaded - start, warmup_s=warmed - loaded,
                started=datetime.now().astimezone().isoformat())
    print(meta, flush=True)
    failures = 0
    with path.open('x', encoding='utf-8') as stream:
        print(json.dumps(meta, allow_nan=False), file=stream, flush=True)
        for index, (qid, case) in enumerate(cases.items()):
            offset = index % len(BUDGETS)
            for budget in BUDGETS[offset:] + BUDGETS[:offset]:
                row = measure(retriever, case['query'], case['pool'], budget)
                row.update(qid=qid, split=case['split'], pool_n=len(case['pool']))
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
                print(qid, case['split'], budget, row['ms'], row['error'], flush=True)
                failures += int(row['error'] is not None)
    return int(failures > 0)


def report(path, hashes, cases, details):
    from rag.eval.budget import ANSWERABLE_MIN, BUDGETS, CONTEXT_MIN, replay, summarize

    with path.open(encoding='utf-8') as stream:
        meta = json.loads(stream.readline())
        results = replay(meta, map(json.loads, stream), hashes, cases)
    print(json.dumps(meta))
    print('context thresholds', ANSWERABLE_MIN, CONTEXT_MIN)
    for split in ('dev', 'holdout', 'sample', 'probe'):
        group = [r for r in results if r['split'] == split or (split == 'sample' and r['split'] != 'probe')]
        for budget in BUDGETS:
            stats = summarize([r for r in group if r['budget'] == budget])
            print(split, budget, json.dumps(stats))
    for row in results:
        if details or row['error'] is not None:
            print(json.dumps(row))
    return int(any(r['error'] is not None for r in results))


def main():
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
                      TOKENIZERS_PARALLELISM='false')
    from rag.eval.budget import RUNS, history, load_cases

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--collect', action='store_true', help='run new CPU measurements in a new file')
    mode.add_argument('--history', action='store_true', help='check the 300 M1 rankings, no model calls')
    parser.add_argument('--details', action='store_true')
    parser.add_argument('--run', default='m3c_budget_cpu.jsonl')
    args = parser.parse_args()
    if args.history:
        print(json.dumps(history()))
        return 0
    if Path(args.run).name != args.run or not args.run.startswith('m3c_budget') or not args.run.endswith('.jsonl'):
        parser.error('expected m3c_budget*.jsonl filename')
    hashes, cases = load_cases()
    print('sample:', [(q, c['split'], len(c['pool'])) for q, c in cases.items()], flush=True)
    if args.collect:
        return collect(RUNS / args.run, hashes, cases)
    return report(RUNS / args.run, hashes, cases, args.details)


if __name__ == '__main__':
    sys.exit(main())
