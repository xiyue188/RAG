"""
跑检索实验并输出对比报告

分两步是故意的：
  run   —— 跑检索，逐条落 JSONL（分钟级）
  score —— 从 JSONL 重算指标（秒级）
这样调整指标定义或增加 k 值时不必重跑检索。

用法：
  python scripts/run_eval.py run --runs-dir tmp/ranking-01
  python scripts/run_eval.py score --runs-dir tmp/ranking-01 --out tmp/ranking-01/report.md
  python scripts/run_eval.py score  # 只读复核已知 M1 文件
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List

if __name__ == '__main__':
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding='utf-8')

sys.path.insert(0, str(Path(__file__).parent.parent))

from rag.eval import variants as variants_mod
from rag.eval.artifacts import LEGACY_SCORES, comparison_key, write_report
from rag.eval.metrics import (
    aggregate,
    latency_percentiles,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)
from rag.eval.runner import read_results, run_variant
from rag.eval.schema import read_queries

ROOT = Path(__file__).parent.parent
QUERIES_PATH = ROOT / "data" / "eval" / "t2ranking_queries.jsonl"
RUNS_DIR = ROOT / "docs" / "eval" / "runs"

# 报告中呈现的指标。Recall@1 反映"第一条就对"的比例，
# Recall@5 是主指标，Recall@10 用于观察召回天花板。
METRIC_KEYS = [
    "recall@1", "recall@5", "recall@10",
    "mrr@10", "ndcg@10",
]


def score_one(result) -> Dict[str, float]:
    """算单条 query 的全部指标。"""
    gold = set(result.gold_doc_ids)
    retrieved = result.retrieved_ids
    return {
        "recall@1": recall_at_k(retrieved, gold, 1),
        "recall@5": recall_at_k(retrieved, gold, 5),
        "recall@10": recall_at_k(retrieved, gold, 10),
        "mrr@10": mrr_at_k(retrieved, gold, 10),
        "ndcg@10": ndcg_at_k(retrieved, gold, 10),
    }


def _empty_rerank(results) -> bool:
    return (variants_mod.get(results[0].variant).use_rerank
            and not any(row.retrieved_ids for row in results))


def score_variant(path: Path, *, legacy_scores=None, expected_variant=None) -> Dict:
    """从 JSONL 重算一个 variant 的汇总指标。"""
    results = list(read_results(path, legacy_scores=legacy_scores, expected_variant=expected_variant))
    first = results[0]

    # 失败的 query 不计入指标均值，但要报出条数 ——
    # 静默跳过会让"跑挂一半"看起来和"效果好"一样。
    ok = [item for item in results if not item.error]
    failed = len(results) - len(ok)

    per_query = [score_one(item) for item in ok]
    summary = aggregate(per_query, METRIC_KEYS)
    summary["latency"] = latency_percentiles([item.latency_ms for item in ok])
    summary["count"] = len(ok)
    summary["failed"] = failed
    summary['total'] = len(results)
    summary['empty_rerank'] = _empty_rerank(results)
    summary['comparison_key'] = comparison_key(results)
    summary['schema_version'] = first.schema_version
    summary['score_basis'] = first.score_basis
    summary['transform_version'] = first.transform_version
    summary['top_k'] = first.run['top_k'] if first.run else None
    for field in ('candidate_count', 'rerank_input_count', 'rerank_scored_count'):
        summary[field] = sum(getattr(row, field) for row in results) if first.run else None

    # 分阶段耗时均值，用于解释延迟差异来自哪一步
    stages: Dict[str, List[float]] = {}
    for item in ok:
        for stage, value in item.stage_ms.items():
            stages.setdefault(stage, []).append(value)
    summary["stage_mean_ms"] = {
        stage: sum(values) / len(values) for stage, values in stages.items()
    }
    return summary


def cmd_run(args) -> int:
    if not QUERIES_PATH.exists():
        print(f"[!!] 评测 query 不存在: {QUERIES_PATH}")
        print("     请先运行: python scripts/fetch_eval_data.py")
        return 1

    queries = read_queries(QUERIES_PATH)
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError('--limit 必须为正整数')
        queries = queries[: args.limit]

    ids = [args.variant] if args.variant else variants_mod.DEFAULT_ORDER
    print(f"评测 query: {len(queries)} 条\nvariant: {ids}\n")

    directory = args.runs_dir or ROOT / 'tmp' / datetime.now().strftime('ranking-%Y%m%d-%H%M%S-%f')
    for variant_id in ids:
        path = directory / f'{variant_id}.jsonl'
        if path.exists():
            raise FileExistsError(f'已存在 {path}，请换用新的 --runs-dir')
    failed = False
    for variant_id in ids:
        variant = variants_mod.get(variant_id)
        out_path = directory / f"{variant_id}.jsonl"
        try:
            results = run_variant(variant, queries, out_path, top_k=args.top_k)
            if _empty_rerank(results):
                print(f'[!!] {variant_id} 整轮未取得有效重排结果')
                failed = True
            if any(row.error for row in results):
                failed = True
            print(f"  -> {out_path}\n")
        except Exception as exc:  # noqa: BLE001
            # 某个 variant 整体失败（例如 collection 未建）不应中断其余 variant
            failed = True
            print(f"  [!!] {variant_id} 失败: {type(exc).__name__}\n")

    print(f'只读重算命令  python scripts/run_eval.py score --runs-dir "{directory}"')
    return int(failed)


def cmd_score(args) -> int:
    rows: Dict[str, Dict] = {}
    for variant_id in variants_mod.DEFAULT_ORDER:
        path = args.runs_dir / f"{variant_id}.jsonl"
        if not path.exists():
            continue
        summary = score_variant(path, legacy_scores=args.legacy_scores, expected_variant=variant_id)
        if rows and summary['comparison_key'] != next(iter(rows.values()))['comparison_key']:
            raise ValueError(f'{variant_id} 与其他方案的题集、版本、依赖或预算不一致')
        rows[variant_id] = summary

    if not rows:
        print(f"[!!] {args.runs_dir} 下没有可用的运行记录，请检查 --runs-dir")
        return 1

    header = (
        f"| {'variant':<14} | {'R@1':>6} | {'R@5':>6} | {'R@10':>6} "
        f"| {'MRR@10':>7} | {'nDCG@10':>7} | {'P50 ms':>8} | {'P95 ms':>8} | ok/total |"
        ' failed | candidates | rerank scored/input | schema | basis | transform |'
    )
    separator = "|" + "|".join(["-" * len(part) for part in header.split("|")[1:-1]]) + "|"

    lines = ['# 纯排序评测', '', '各路召回后合并，启用重排时处理完整并集，最后截断。'
             '指标和延迟仅计成功题，候选及重排总数含失败题。历史未记录项标为 N/A。', '',
             header, separator]
    for variant_id, summary in rows.items():
        available = summary['count'] > 0 and not summary['empty_rerank']
        metrics = [f'{summary[key]:.3f}' if available and (
            summary['top_k'] is None or summary['top_k'] >= int(key.split('@')[1]))
            else 'N/A' for key in METRIC_KEYS]
        latency = [f"{summary['latency'][p]:.1f}" if available else 'N/A' for p in ('p50', 'p95')]
        candidates = summary['candidate_count']
        rerank = (f"{summary['rerank_scored_count']}/{summary['rerank_input_count']}"
                  if candidates is not None else 'N/A')
        cells = [variant_id, *metrics, *latency, f"{summary['count']}/{summary['total']}",
                 str(summary['failed']), str(candidates) if candidates is not None else 'N/A',
                 rerank, str(summary['schema_version']), summary['score_basis'], summary['transform_version']]
        lines.append('| ' + ' | '.join(cells) + ' |')

    lines += ['', '分阶段平均耗时 (ms)', '']
    for variant_id, summary in rows.items():
        if summary['empty_rerank']:
            lines.append(f'- {variant_id} 整轮未取得有效重排结果，不能比较')
            continue
        stages = summary.get("stage_mean_ms", {})
        detail = "  ".join(f"{k}={v:.1f}" for k, v in sorted(stages.items()))
        lines.append(f"- {variant_id} {detail or 'N/A'}")

    print('\n'.join(lines))
    failures = {k: v["failed"] for k, v in rows.items() if v.get("failed")}
    if failures:
        print(f"\n[!!] 存在失败的 query: {failures}")

    if args.out:
        out_path = Path(args.out)
        write_report(out_path, lines)
        print(f"\n[写入] {out_path}")

    return int(bool(failures) or any(row['empty_rerank'] for row in rows.values()))


def main() -> int:
    parser = argparse.ArgumentParser(description="检索实验")
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run", help="跑检索并落 JSONL")
    run_parser.add_argument('--runs-dir', type=Path, help='新输出目录，默认 tmp/ranking-时间戳')
    run_parser.add_argument("--variant", choices=sorted(variants_mod.VARIANTS))
    run_parser.add_argument("--limit", type=int, help="只跑前 N 条 query")
    run_parser.add_argument("--top-k", type=int, default=20, help="每条召回多少候选")
    run_parser.set_defaults(func=cmd_run)

    score_parser = sub.add_parser("score", help="从 JSONL 重算指标")
    score_parser.add_argument('--runs-dir', type=Path, default=RUNS_DIR, help='默认只读 docs/eval/runs')
    score_parser.add_argument('--legacy-scores', choices=LEGACY_SCORES,
                              help='仅限核实过来源的无版本 M1 文件，声明其重排分数版本')
    score_parser.add_argument("--out", help="把对比表写入文件")
    score_parser.set_defaults(func=cmd_score)

    args = parser.parse_args()
    try:
        return args.func(args)
    except (ValueError, OSError) as exc:
        print(f'[!!] {exc}', file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
