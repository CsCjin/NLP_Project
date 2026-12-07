"""Build a cumulative final-answer quality summary from staged reports."""

from __future__ import annotations

import argparse
import json
import re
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

RULE_METRICS = (
    "citation_present",
    "citation_valid",
    "language_ok",
    "refusal_detected",
)

SETTINGS = {
    "v4": "one-pass generation (use_critic=False)",
    "v5.1": "critic on, trigger=always, max_rounds=1, no selector, no retry",
    "v5.2": "critic + draft/revised selector, no retry",
    "v5.3": "critic + selector + evidence-aware retrieval retry",
}


def version_key(label: str) -> tuple[int, int, str]:
    match = re.match(r"v(\d+)(?:\.(\d+))?", label)
    if not match:
        return (999, 0, label)
    return (
        int(match.group(1)),
        int(match.group(2) or 0),
        label,
    )


def composite(summary: dict) -> float:
    scores = summary.get("judge", {})
    return sum(float(scores.get(name, 0.0) or 0.0) for name in DIMENSIONS) / len(
        DIMENSIONS
    )


def retry_rate(cases: list[dict]) -> float:
    if not cases:
        return 0.0
    return sum(1 for case in cases if case.get("retrieval_retry_used")) / len(
        cases
    )


def parse_report_arg(value: str) -> Path:
    if "=" in value:
        return Path(value.split("=", 1)[1])
    return Path(value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--report",
        action="append",
        required=True,
        help="path or label=path to a staged *_quality.json report",
    )
    parser.add_argument("--name", default="v5_quality_summary")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    runs: dict[str, dict] = {}
    stages: list[dict] = []
    for raw_path in args.report:
        path = parse_report_arg(raw_path)
        report = json.loads(path.read_text(encoding="utf-8"))
        name = str(report.get("name") or path.stem)
        if "_vs_" not in name:
            raise ValueError(f"unexpected report name: {name}")
        current_label, rest = name.split("_vs_", 1)
        baseline_label = (
            rest[: -len("_quality")] if rest.endswith("_quality") else rest
        )
        baseline_cases = (report.get("cases") or {}).get("baseline") or []
        current_cases = (report.get("cases") or {}).get("current") or []
        runs.setdefault(
            baseline_label,
            {
                "summary": report["baseline"],
                "retry_rate": retry_rate(baseline_cases),
            },
        )
        runs[current_label] = {
            "summary": report["current"],
            "retry_rate": retry_rate(current_cases),
        }
        stages.append(
            {
                "name": name,
                "baseline": baseline_label,
                "current": current_label,
                "improved": list(report.get("improved") or []),
                "degraded": list(report.get("degraded") or []),
                "baseline_cases": len(baseline_cases),
                "current_cases": len(current_cases),
            }
        )

    ordered = {label: runs[label] for label in sorted(runs, key=version_key)}

    versions: dict[str, dict] = {}
    for label, run in ordered.items():
        summary = run["summary"]
        versions[label] = {
            "composite": composite(summary),
            "judge": {
                name: float(summary.get("judge", {}).get(name, 0.0) or 0.0)
                for name in DIMENSIONS
            },
            "rule_metrics": {
                name: float(summary.get("rule_metrics", {}).get(name, 0.0) or 0.0)
                for name in RULE_METRICS
            },
            "must_keep_coverage": float(
                summary.get("must_keep_coverage", 0.0) or 0.0
            ),
            "critic": {
                name: float(summary.get("critic", {}).get(name, 0.0) or 0.0)
                for name in (
                    "revision_rate",
                    "accepted_rate",
                    "fallback_rate",
                )
            },
            "retrieval_retry_rate": run["retry_rate"],
            "settings": SETTINGS.get(label, ""),
        }

    delta = {}
    labels = list(ordered)
    for previous, current in zip(labels, labels[1:]):
        delta[f"{current}_vs_{previous}"] = {
            "composite": versions[current]["composite"]
            - versions[previous]["composite"],
            **{
                name: versions[current]["judge"][name]
                - versions[previous]["judge"][name]
                for name in DIMENSIONS
            },
        }

    payload = {
        "name": args.name,
        "versions": versions,
        "stages": stages,
        "delta": delta,
        "notes": [
            "Composite is the unweighted mean of the seven judge dimensions.",
            "Per-case judge scores are 0/1; a one-case change is 0.0085 on 118 cases.",
            "v5.3 improves correctness/completeness/refusal but trades citation accuracy and conciseness.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        f"# {args.name}",
        "",
        "## Overall",
        "",
        "| version | correctness | faithfulness | completeness | citation | refusal | language | conciseness | composite |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, version in versions.items():
        judge = version["judge"]
        lines.append(
            f"| {label} | {judge['correctness']:.4f} | "
            f"{judge['faithfulness']:.4f} | "
            f"{judge['completeness']:.4f} | "
            f"{judge['citation_accuracy']:.4f} | "
            f"{judge['refusal_correct']:.4f} | "
            f"{judge['language_consistency']:.4f} | "
            f"{judge['conciseness']:.4f} | "
            f"**{version['composite']:.4f}** |"
        )

    lines.extend(
        [
            "",
            "## Stage deltas",
            "",
            "| stage | composite | correctness | completeness | citation | refusal |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for stage, values in delta.items():
        lines.append(
            f"| {stage} | {values['composite']:+.4f} | "
            f"{values['correctness']:+.4f} | "
            f"{values['completeness']:+.4f} | "
            f"{values['citation_accuracy']:+.4f} | "
            f"{values['refusal_correct']:+.4f} |"
        )

    lines.extend(
        [
            "",
            "## Rule metrics",
            "",
            "| version | citation_present | citation_valid | language_ok | refusal_detected | must_keep | retry_rate |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for label, version in versions.items():
        rules = version["rule_metrics"]
        lines.append(
            f"| {label} | {rules['citation_present']:.4f} | "
            f"{rules['citation_valid']:.4f} | "
            f"{rules['language_ok']:.4f} | "
            f"{rules['refusal_detected']:.4f} | "
            f"{version['must_keep_coverage']:.4f} | "
            f"{version['retrieval_retry_rate']:.4f} |"
        )

    lines.extend(["", "## Stage details", ""])
    for stage in stages:
        lines.extend(
            [
                f"### {stage['current']} vs {stage['baseline']}",
                "",
                f"- Improved: {', '.join(stage['improved']) or 'none'}",
                f"- Degraded: {', '.join(stage['degraded']) or 'none'}",
                f"- Cases: {stage['baseline_cases']} → {stage['current_cases']}",
                "",
            ]
        )

    lines.extend(["## Settings", ""])
    for label, version in versions.items():
        if version["settings"]:
            lines.append(f"- `{label}`: {version['settings']}")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- v5.1 adds the bounded critic loop and is effectively neutral on the",
            "  primary dimensions; it is the infrastructure stage.",
            "- v5.2 adds draft/revised selection and improves correctness and",
            "  completeness by about 2.5 points each.",
            "- v5.3 adds evidence-aware retrieval retry and improves correctness,",
            "  completeness and refusal by about 9.3 points each. Citation accuracy",
            "  and conciseness decline, so this is an accuracy-oriented trade-off.",
            "- The composite score improves at every stage; no stage is reverted.",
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
