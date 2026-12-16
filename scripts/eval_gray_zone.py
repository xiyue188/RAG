"""Recompute M3C-14 on the three local M1 T2Ranking rankings. No inference."""

import argparse
import json
import os
import platform
import sys
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'docs/eval/runs'


def run() -> dict:
    from rag.eval.artifacts import dependency_versions
    from rag.eval.gray_zone import build_probes, experiment
    from rag.eval.runner import read_results
    from rag.shadow import POLICY_VERSION

    inputs = {}
    records = []
    for variant in ('vector_bge', 'rrf', 'rrf_rerank'):
        path = RUNS / f'{variant}.jsonl'
        rows = list(read_results(path, expected_variant=variant))
        inputs[variant] = dict(sha256=sha256(path.read_bytes()).hexdigest(), n=len(rows),
                               schema=rows[0].schema_version, transform=rows[0].transform_version)
        records.append(rows)
    groups = build_probes(*records)
    results = [row for basis, cases in groups.items() for row in experiment(cases, basis)]
    return dict(policy=POLICY_VERSION, inputs=inputs, python=platform.python_version(),
                dependencies=dependency_versions(), verifier_calls=0, results=results)


def _cell(group: dict) -> str:
    def rate(key):
        return f'{group[key]:.1%}' if group['n'] else 'n/a'

    return (f"{group['rejected']}/{group['n']} ({rate('reject_rate')}) "
            f"gray={group['gray']} ({rate('gray_rate')}) "
            f"short={group['insufficient_scores']} none={group['no_signal']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', action='store_true', help='Include rejection and gray qids')
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')
    # rag.__init__ imports the application configuration eagerly.
    with patch('dotenv.load_dotenv', return_value=False):
        report = run()
    if args.json:
        print(json.dumps(report, allow_nan=False, sort_keys=True))
        return
    rows = report.pop('results')
    print(json.dumps(report, allow_nan=False, indent=2))
    for row in rows:
        print(row['basis'], row['split'], row['width_factor'], row['thresholds'],
              'misses', row['no_hits'], 'emptied', row['emptied'])
        for name in ('overall', 'paired', 'single_gold', 'single_hit'):
            group = row if name == 'overall' else row[name]
            print(f"  {name:11} original {_cell(group['original'])} | deleted {_cell(group['deleted'])}")


if __name__ == '__main__':
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding='utf-8')
    main()
