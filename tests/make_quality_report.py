"""Build a final-answer quality comparison report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DIMENSIONS = (
    "correctness",
    "faithfulness",
    "completeness",
    "citation_accuracy",
    "refusal_correct",
    "language_consistency",
    "conciseness",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    current = json.loads(args.current.read_text(encoding="utf-8"))
    base_summary = baseline["summary"]
    cur_summary = current["summary"]
    base_cases = {case["id"]: case for case in baseline["cases"]}
    cur_cases = {case["id"]: case for case in current["cases"]}

    def score(case: dict) -> float:
        judge = case.get("judge") or {}
        return sum(float(judge.get(name, 0)) for name in DIMENSIONS) / len(
            DIMENSIONS
        )

    improved = []
    degraded = []
    for case_id, case in cur_cases.items():
        if case_id not in base_cases:
            continue
        delta = score(case) - score(base_cases[case_id])
        if delta > 0:
            improved.append(case_id)
        elif delta < 0:
            degraded.append(case_id)

    report = {
        "name": args.name,
        "baseline": base_summary,
        "current": cur_summary,
        "delta": {
            name: cur_summary["judge"].get(name, 0.0)
            - base_summary["judge"].get(name, 0.0)
            for name in DIMENSIONS
        },
        "improved": improved,
        "degraded": degraded,
        "baseline_cases": len(baseline["cases"]),
        "current_cases": len(current["cases"]),
        "cases": {
            "baseline": baseline["cases"],
            "current": current["cases"],
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        f"# {args.name}",
        "",
        "| dimension | baseline | current | delta |",
        "|---|---:|---:|---:|",
    ]
    for name in DIMENSIONS:
        b = base_summary["judge"].get(name, 0.0)
        c = cur_summary["judge"].get(name, 0.0)
        lines.append(f"| {name} | {b:.4f} | {c:.4f} | {c-b:+.4f} |")
    lines.extend(
        [
            "",
            f"- Baseline cases: {len(baseline['cases'])}",
            f"- Current cases: {len(current['cases'])}",
            f"- Improved: {', '.join(improved) or 'none'}",
            f"- Degraded: {', '.join(degraded) or 'none'}",
            f"- Baseline revision rate: "
            f"{base_summary.get('critic', {}).get('revision_rate')}",
            f"- Current revision rate: "
            f"{cur_summary.get('critic', {}).get('revision_rate')}",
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
