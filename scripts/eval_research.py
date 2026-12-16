"""Run M4A-15 on frozen synthetic materials with no online models or external tools."""

import argparse
import asyncio
import hashlib
import json
import os
import platform
import sys
from dataclasses import asdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--details', action='store_true', help='include per-question claims, steps and costs')
    args = parser.parse_args(argv)

    from rag.eval.artifacts import dependency_versions
    from rag.eval.research import compare, load_cases, report
    from rag.research.engine import Budget, run_research

    files = [ROOT / 'rag' / name for name in ('research/engine.py', 'research/types.py', 'research/policy.py',
                                             'eval/research.py', 'selection.py', 'scoring.py', 'llm.py')]
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [*files, Path(__file__)]}
    rows = asyncio.run(compare(load_cases(), run_research))
    output = report(rows, args.details)
    output.update(source_sha256=hashes, python=platform.python_version(), dependencies=dependency_versions(),
                  model=None, repetitions=1, budget=asdict(Budget()), retrieval='synthetic cosine',
                  selection=dict(window=6, top_k=3, min_relevance=0.35, answerable_min=0.75))
    print(json.dumps(output, ensure_ascii=False, allow_nan=False))
    return int(not output['gate']['passed'] or bool(output['unexpected_failures']))


if __name__ == '__main__':
    sys.path.insert(0, str(ROOT))
    sys.stdout.reconfigure(encoding='utf-8')
    os.environ.update(LOG_DIR='', LOG_LEVEL='ERROR', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    sys.exit(main())
