"""可答性规则评测（M3 A1）

在 M1 的运行记录上比较多条判定规则，不重跑检索。方法见
`rag/eval/answerability.py` 模块说明。

用法：
  python scripts/eval_answerability.py
  python scripts/eval_answerability.py --runs-dir tmp/ranking-01 --out tmp/ranking-01/a1.md
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Sequence

if __name__ == '__main__':
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding='utf-8')

sys.path.insert(0, str(Path(__file__).parent.parent))

import config
from rag.answerability import BASIS_COSINE, BASIS_NONE, BASIS_RERANK, AnswerabilityPolicy, extract_signals
from rag.eval.answerability import (
    RULES,
    UNANSWERABLE,
    Sample,
    bootstrap,
    build_samples,
    cross_validate,
    predict,
    rates,
    select_policy,
    undo_double_sigmoid,
)
from rag.eval.artifacts import (
    DOUBLE_SIGMOID, LEGACY_SCORES, SIGMOID, QueryResult, comparison_key, read_results, write_report,
)

RUNS = Path(__file__).parent.parent / "docs" / "eval" / "runs"
VARIANTS = [("rrf", BASIS_COSINE), ("vector_bge", BASIS_COSINE), ("rrf_rerank", BASIS_RERANK)]
VISIBILITY = [3, 20]
MAX_FRR = 0.10
BASELINE = "R0 top1"


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def ci(pair) -> str:
    return f"[{100 * pair[0]:.1f}, {100 * pair[1]:.1f}]"


def signed_ci(pair) -> str:
    return f"[{100 * pair[0]:+.1f}, {100 * pair[1]:+.1f}]"


def fmt_policy(p: AnswerabilityPolicy) -> str:
    parts = [f"{k.replace('min_', '')}≥{v:.3f}" for k, v in vars(p).items() if v is not None]
    return ", ".join(parts) or "—"


def stratified(samples: Sequence[Sample], preds: Sequence[bool]) -> Dict[str, tuple]:
    buckets = {"gold=1": lambda n: n == 1, "gold 2-4": lambda n: 2 <= n <= 4, "gold≥5": lambda n: n >= 5}
    out = {}
    for name, cond in buckets.items():
        idx = [i for i, s in enumerate(samples) if cond(s.n_gold)]
        sub = [samples[i] for i in idx]
        n_q = len({s.qid for s in sub})
        out[name] = (n_q, *rates(sub, [preds[i] for i in idx]))
    return out


def fold_range(policies: Sequence[AnswerabilityPolicy]) -> str:
    """各折选出的阈值范围。范围窄说明阈值稳定，宽说明对样本敏感。"""
    parts = []
    for field in vars(policies[0]):
        values = [getattr(p, field) for p in policies if getattr(p, field) is not None]
        if values:
            parts.append(f"{field.replace('min_', '')} {min(values):.3f}–{max(values):.3f}")
    return ", ".join(parts) or "—"


# (variant, k, rule) -> {(qid, label): 留出预测}，供跨方案配对比较
CV_PREDS: Dict[tuple, Dict[tuple, bool]] = {}


def load_variant(directory: Path, variant: str, basis: str, *, legacy_scores=None) -> list[QueryResult]:
    rows = list(read_results(directory / f'{variant}.jsonl', legacy_scores=legacy_scores,
                             expected_variant=variant))
    if rows[0].score_basis != basis or basis not in (BASIS_COSINE, BASIS_RERANK):
        raise ValueError(f'{variant} 分数口径与可答性规则不一致')
    if rows[0].transform_version != DOUBLE_SIGMOID:
        return rows
    # M1 已舍入四位。0.7311 的逆变换略大于 1，只在已验证的历史区间内限制上界。
    return [replace(row, source_transform=DOUBLE_SIGMOID, transform_version=SIGMOID,
                    relevances=[min(p, 1.) for p in row.relevances])
            for row in undo_double_sigmoid(rows)]


def ranking_samples(results: list[QueryResult], k: int, basis: str) -> list[Sample]:
    '''保留 A1 配对和截断规则，v2 余弦用原始距离是否存在区分真实零分。'''
    samples = build_samples(results, k=k, basis=basis)
    if basis != BASIS_COSINE or results[0].schema_version == 1:
        return samples
    by_id = {row.qid: row for row in results}
    for index, sample in enumerate(samples):
        row = by_id[sample.qid]
        removed = set(row.gold_doc_ids) if sample.label == UNANSWERABLE else set()
        ranked = [(score, raw) for doc_id, score, raw in zip(
            row.retrieved_ids, row.relevances, row.raw_scores, strict=True) if doc_id not in removed]
        scores = [score for score, raw in ranked[:k] if raw is not None]
        signals = extract_signals(scores, BASIS_COSINE if scores else BASIS_NONE)
        samples[index] = replace(sample, signals=signals)
    return samples


def evaluate(variant: str, basis: str, k: int, lines: List[str], results: list[QueryResult]) -> None:
    samples = ranking_samples(results, k, basis)
    n_ans = sum(1 for s in samples if s.label != UNANSWERABLE)
    n_unans = len(samples) - n_ans
    if not n_ans or not n_unans:
        raise ValueError(f'{variant} 样本不足，无法对比可答性')

    fixed = predict(samples, AnswerabilityPolicy(min_top1=config.ANSWERABLE_MIN_RELEVANCE))
    f_rec, f_frr = rates(samples, fixed)
    f_ci = bootstrap(samples, fixed)

    cv = {rule: cross_validate(samples, rule, max_frr=MAX_FRR) for rule in RULES}
    base = cv[BASELINE].preds

    lines += [
        f"### {variant} · 可见 top-{k}",
        "",
        f"样本：有答案 {n_ans}、无答案 {n_unans}。"
        f"生产固定阈值 `top1 ≥ {config.ANSWERABLE_MIN_RELEVANCE}`："
        f"识别率 {pct(f_rec)} {ci(f_ci['recall'])}，误拒率 {pct(f_frr)} {ci(f_ci['frr'])}。",
        "",
        "| 规则 | 识别率（CV） | 95% CI | 误拒率（CV） | 95% CI | 识别率 vs R0 | 配对差 95% CI | 样本内识别率 | 全量选参 | 各折选参范围 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for rule, res in cv.items():
        rec, frr = rates(samples, res.preds)
        b = bootstrap(samples, res.preds, baseline=None if rule == BASELINE else base)
        full = select_policy(samples, rule, max_frr=MAX_FRR)
        in_rec, _ = rates(samples, predict(samples, full))
        base_rec = rates(samples, base)[0]
        delta = "—" if rule == BASELINE else f"{100 * (rec - base_rec):+.1f}"
        delta_ci = "—" if rule == BASELINE else signed_ci(b["d_recall"])
        lines.append(
            f"| {rule} | {pct(rec)} | {ci(b['recall'])} | {pct(frr)} | {ci(b['frr'])} "
            f"| {delta} | {delta_ci} | {pct(in_rec)} | {fmt_policy(full)} | {fold_range(res.policies)} |"
        )
        CV_PREDS[(variant, k, rule)] = {(s.qid, s.label): p for s, p in zip(samples, res.preds)}

    best = max(cv, key=lambda r: rates(samples, cv[r].preds)[0])
    lines += ["", f"按记录中 gold 数分层（{BASELINE} vs CV 识别率最高的 {best}）：", "",
              "| 分层 | query 数 | R0 识别率 | R0 误拒率 | 最优 识别率 | 最优 误拒率 |",
              "|---|---|---|---|---|---|"]
    s0, s1 = stratified(samples, base), stratified(samples, cv[best].preds)
    for name in s0:
        n_q, r0, e0 = s0[name]
        _, r1, e1 = s1[name]
        lines.append(f"| {name} | {n_q} | {pct(r0)} | {pct(e0)} | {pct(r1)} | {pct(e1)} |")
    lines.append("")

    print(f"[{variant} top-{k}] " + "  ".join(
        f"{r}={pct(rates(samples, c.preds)[0])}/{pct(rates(samples, c.preds)[1])}" for r, c in cv.items()
    ))


def cross_variant(a: tuple, b: tuple) -> List[str]:
    """两个方案的同一批 query 配对比较（按 qid+标签对齐，只取两边都有的样本）。"""
    pa, pb = CV_PREDS[a], CV_PREDS[b]
    keys = sorted(set(pa) & set(pb))
    samples = [Sample(q, label, None, 0) for q, label in keys]  # bootstrap 只用 qid 与标签
    preds_a, preds_b = [pa[key] for key in keys], [pb[key] for key in keys]
    ra, fa = rates(samples, preds_a)
    rb, fb = rates(samples, preds_b)
    d = bootstrap(samples, preds_a, baseline=preds_b)
    name = lambda t: f"{t[0]} top-{t[1]} {t[2]}"
    return [
        "### 跨方案配对比较",
        "",
        f"同一批 {len({q for q, _ in keys})} 条 query，按 qid 配对 bootstrap：",
        "",
        "| | 识别率 | 误拒率 |",
        "|---|---|---|",
        f"| {name(a)} | {pct(ra)} | {pct(fa)} |",
        f"| {name(b)} | {pct(rb)} | {pct(fb)} |",
        f"| 差（前 − 后） 95% CI | {signed_ci(d['d_recall'])} | {signed_ci(d['d_frr'])} |",
        "",
    ]


def report(args) -> int:
    lines: List[str] = [
        "# 可答性规则评测 · 数据表",
        "",
        '> 纯排序记录的删证据探针。先截可见条数，再排除无信号项。',
        "",
    ]
    datasets = {}
    key = None
    for variant, basis in VARIANTS:
        rows = load_variant(args.runs_dir, variant, basis, legacy_scores=args.legacy_scores)
        current = comparison_key(rows)
        if key is not None and current != key:
            raise ValueError(f'{variant} 与其他方案的题集、版本、依赖或预算不一致')
        key = current
        failed = sum(row.error is not None for row in rows)
        if failed:
            raise ValueError(f'{variant} 失败 {failed}/{len(rows)}，停止配对比较')
        first = rows[0]
        if first.run and first.run['top_k'] < max(VISIBILITY):
            raise ValueError(f'{variant} 召回上限不足 top-{max(VISIBILITY)}')
        datasets[variant] = rows
        transform = first.transform_version
        if first.source_transform:
            transform = f'{first.source_transform} -> {transform}（原值已舍入四位，近似反解）'
        lines.append(f'- {variant}  schema={first.schema_version}  {basis}  '
                     f'{transform}  失败 {failed}/{len(rows)}')
    lines.append('')
    CV_PREDS.clear()
    for variant, basis in VARIANTS:
        for k in VISIBILITY:
            evaluate(variant, basis, k, lines, datasets[variant])

    lines += cross_variant(("rrf", 20, "R2 gap_bg"), ("rrf_rerank", 20, BASELINE))

    if args.out:
        write_report(args.out, lines)
        print(f"[写入] {args.out}")
    else:
        print("\n".join(lines))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description='可答性规则评测')
    parser.add_argument('--runs-dir', type=Path, default=RUNS, help='默认只读 docs/eval/runs')
    parser.add_argument('--legacy-scores', choices=LEGACY_SCORES,
                        help='仅限核实过来源的无版本 M1 文件，声明其重排分数版本')
    parser.add_argument('--out', type=Path, help='写入新的 Markdown 文件')
    args = parser.parse_args()
    try:
        if args.out and args.out.exists():
            raise FileExistsError(f'文件已存在 {args.out}')
        return report(args)
    except (ValueError, OSError) as exc:
        print(f'[!!] {exc}', file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
