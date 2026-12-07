"""Build a cumulative staged retrieval comparison report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def extract(payload: dict) -> dict:
    if "summary" in payload and "cases" in payload:
        return payload
    for key in ("current", "baseline"):
        value = payload.get(key)
        if isinstance(value, dict) and "summary" in value:
            return value
    raise ValueError("Unrecognised stage result format")


def metric(summary: dict, k: int, name: str) -> float:
    value = summary.get("metrics", {}).get(str(k), {})
    return float(value.get(name, 0.0) or 0.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    baseline = extract(load(args.baseline))
    current = extract(load(args.current))
    baseline_cases = {case["id"]: case for case in baseline["cases"]}
    current_cases = {case["id"]: case for case in current["cases"]}
    cutoffs = sorted(
        int(k) for k in current.get("summary", {}).get("metrics", {})
    )
    max_k = max(cutoffs) if cutoffs else 5

    improved = []
    degraded = []
    for case_id, current_case in current_cases.items():
        baseline_case = baseline_cases.get(case_id)
        if baseline_case is None:
            continue
        current_hit = current_case["metrics"][str(max_k)]["hit"]
        baseline_hit = baseline_case["metrics"][str(max_k)]["hit"]
        if current_hit > baseline_hit:
            improved.append(case_id)
        elif current_hit < baseline_hit:
            degraded.append(case_id)

    delta = {
        str(k): {
            name: metric(current["summary"], k, name)
            - metric(baseline["summary"], k, name)
            for name in ("hit", "mrr", "recall", "ndcg")
        }
        for k in cutoffs
    }
    report = {
        "name": args.name,
        "baseline": {
            "summary": baseline["summary"],
            "cases": baseline["cases"],
        },
        "current": {
            "summary": current["summary"],
            "cases": current["cases"],
        },
        "delta": delta,
        "improved": improved,
        "degraded": degraded,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        f"# {args.name}",
        "",
        f"- Baseline: `{args.name.split('_vs_')[1].split('_')[0]}`",
        f"- Current: `{args.name.split('_vs_')[0]}`",
        "",
        "| k | Hit | MRR | Recall | nDCG |",
        "|---:|---:|---:|---:|---:|",
    ]
    for k in cutoffs:
        b = baseline["summary"]["metrics"][str(k)]
        c = current["summary"]["metrics"][str(k)]
        lines.append(
            f"| {k} | {b['hit']:.4f} → {c['hit']:.4f} "
            f"({c['hit'] - b['hit']:+.4f}) | "
            f"{b['mrr']:.4f} → {c['mrr']:.4f} "
            f"({c['mrr'] - b['mrr']:+.4f}) | "
            f"{b['recall']:.4f} → {c['recall']:.4f} "
            f"({c['recall'] - b['recall']:+.4f}) | "
            f"{b['ndcg']:.4f} → {c['ndcg']:.4f} "
            f"({c['ndcg'] - b['ndcg']:+.4f}) |"
        )
    lines.extend(
        [
            "",
            f"- Route accuracy: "
            f"{baseline['summary'].get('route_accuracy')} → "
            f"{current['summary'].get('route_accuracy')}",
            f"- Improved: {', '.join(improved) or 'none'}",
            f"- Degraded: {', '.join(degraded) or 'none'}",
            f"- Baseline cases: {len(baseline['cases'])}",
            f"- Current cases: {len(current['cases'])}",
            "",
        ]
    )
    args.output.with_suffix(".md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )
    print(f"wrote {args.output} and {args.output.with_suffix('.md')}")


if __name__ == "__main__":
    main()
