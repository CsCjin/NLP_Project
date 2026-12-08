"""Paired judge for citation repair: final answer vs pre-repair answer."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_AnswerQualityEval import build_judge, judge_answer, load_cases

DIMENSIONS = (
    "correctness",
    "faithfulness",
    "completeness",
    "citation_accuracy",
    "refusal_correct",
    "language_consistency",
    "conciseness",
)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    payload = json.loads(args.report.read_text(encoding="utf-8"))
    records = payload.get("cases")
    if not isinstance(records, list):
        raise ValueError("expected a quality report with cases list")
    if args.limit:
        records = records[: args.limit]
    dataset = {
        case["id"]: case
        for case in load_cases(Path(payload["summary"]["dataset"]))
    }
    judge = build_judge(args.timeout)

    pending = []
    for record in records:
        repair = record.get("citation_repair") or {}
        original = repair.get("original_answer")
        if original and original != record.get("answer"):
            pending.append((record, original))
        else:
            record["judge_original"] = record.get("judge")

    if pending:
        print(f"Judging {len(pending)} pre-repair answers...", flush=True)
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
            futures = {
                executor.submit(
                    judge_answer,
                    judge,
                    dataset[record["id"]],
                    original,
                    record.get("context") or "",
                ): record
                for record, original in pending
            }
            for future in as_completed(futures):
                record = futures[future]
                try:
                    record["judge_original"] = future.result()
                except Exception as exc:
                    record["judge_original_error"] = str(exc)
                print(f"judged-original {record['id']}", flush=True)

    paired = [
        record
        for record in records
        if record.get("judge") and record.get("judge_original")
    ]
    summary = {
        "cases": len(records),
        "paired_cases": len(paired),
        "changed_cases": sum(
            1
            for record in records
            if (record.get("citation_repair") or {}).get("original_answer")
            and (record.get("citation_repair") or {}).get("original_answer")
            != record.get("answer")
        ),
        "final": {
            name: mean([record["judge"][name] for record in paired])
            for name in DIMENSIONS
        },
        "original": {
            name: mean(
                [record["judge_original"][name] for record in paired]
            )
            for name in DIMENSIONS
        },
    }
    summary["delta"] = {
        name: summary["final"][name] - summary["original"][name]
        for name in DIMENSIONS
    }
    summary["per_dimension"] = {}
    for name in DIMENSIONS:
        wins = sum(
            1
            for record in paired
            if record["judge"][name] > record["judge_original"][name]
        )
        losses = sum(
            1
            for record in paired
            if record["judge"][name] < record["judge_original"][name]
        )
        summary["per_dimension"][name] = {
            "wins": wins,
            "losses": losses,
            "ties": len(paired) - wins - losses,
        }

    output = {
        "name": args.report.stem + "_paired",
        "summary": summary,
        "cases": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        f"# {output['name']}",
        "",
        f"- Cases: {summary['cases']}",
        f"- Paired cases: {summary['paired_cases']}",
        f"- Cases changed by repair: {summary['changed_cases']}",
        "",
        "| dimension | pre-repair | final | delta | wins | losses | ties |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in DIMENSIONS:
        stats = summary["per_dimension"][name]
        lines.append(
            f"| {name} | {summary['original'][name]:.4f} | "
            f"{summary['final'][name]:.4f} | "
            f"{summary['delta'][name]:+.4f} | "
            f"{stats['wins']} | {stats['losses']} | {stats['ties']} |"
        )
    lines.append("")
    args.output.with_suffix(".md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )
    print(f"wrote {args.output} and {args.output.with_suffix('.md')}")


if __name__ == "__main__":
    main()
