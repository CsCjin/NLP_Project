"""Replay citation repair on recorded answers and re-judge changed cases."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit_citations import documents_from_context
from test_AnswerQualityEval import (
    build_judge,
    judge_answer,
    load_cases,
    rule_metrics,
)
from my_rag.core.citation_repair import CitationRepairer

JUDGE_DIMENSIONS = (
    "correctness",
    "faithfulness",
    "completeness",
    "citation_accuracy",
    "refusal_correct",
    "language_consistency",
    "conciseness",
)


def summarize(
    records: list[dict[str, Any]],
    template: dict[str, Any],
) -> dict[str, Any]:
    judged = [record for record in records if record.get("judge")]
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in judged:
        by_type[str(record.get("question_type") or "unknown")].append(record)
    return {
        "mode": template.get("mode"),
        "dataset": template.get("dataset"),
        "cases": len(records),
        "judged": len(judged),
        "judge_errors": sum(
            1 for record in records if record.get("judge_error")
        ),
        "settings": template.get("settings", {}),
        "rule_metrics": {
            name: sum(
                1
                for record in records
                if record.get("rules", {}).get(name)
            )
            / len(records)
            if records
            else 0.0
            for name in (
                "citation_present",
                "citation_valid",
                "language_ok",
                "refusal_detected",
            )
        },
        "must_keep_coverage": (
            sum(
                record.get("rules", {}).get("must_keep_coverage", 0.0)
                for record in records
            )
            / len(records)
            if records
            else 0.0
        ),
        "judge": {
            name: sum(record["judge"][name] for record in judged)
            / len(judged)
            if judged
            else 0.0
            for name in JUDGE_DIMENSIONS
        },
        "by_question_type": {
            name: {
                "cases": len(items),
                **{
                    dimension: sum(
                        item["judge"][dimension] for item in items
                    )
                    / len(items)
                    for dimension in JUDGE_DIMENSIONS
                },
            }
            for name, items in sorted(by_type.items())
        },
        "critic": {
            "revision_rate": sum(
                1 for record in records if record.get("revision_rounds")
            )
            / len(records)
            if records
            else 0.0,
            "accepted_rate": sum(
                1
                for record in records
                if record.get("critic_accepted") is True
            )
            / len(records)
            if records
            else 0.0,
            "fallback_rate": sum(
                1 for record in records if record.get("critic_fallback")
            )
            / len(records)
            if records
            else 0.0,
        },
        "retrieval": {
            "used_rate": sum(
                1
                for record in records
                if record.get("retrieval_retry_used")
            )
            / len(records)
            if records
            else 0.0,
        },
    }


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
    repairer = CitationRepairer()
    changed: list[dict[str, Any]] = []

    for record in records:
        documents = documents_from_context(record.get("context") or "")
        repair = record.get("citation_repair") or {}
        original = repair.get("original_answer") or record.get("answer") or ""
        result = repairer.repair(
            question=record.get("question") or "",
            documents=documents,
            answer=original,
        )
        record["answer"] = result.answer
        record["citation_repair"] = result.to_dict()
        if result.answer != (repair.get("answer") or ""):
            record["judge"] = None
            record["judge_error"] = None
            changed.append(record)
        record["rules"] = rule_metrics(
            dataset[record["id"]],
            record["answer"],
            record.get("context") or "",
        )

    if changed:
        judge = build_judge(args.timeout)
        print(f"Re-judging {len(changed)} changed answers...", flush=True)
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
            futures = {
                executor.submit(
                    judge_answer,
                    judge,
                    dataset[record["id"]],
                    record["answer"],
                    record.get("context") or "",
                ): record
                for record in changed
            }
            for future in as_completed(futures):
                record = futures[future]
                try:
                    record["judge"] = future.result()
                except Exception as exc:
                    record["judge_error"] = str(exc)
                print(f"re-judged {record['id']}", flush=True)

    summary = summarize(records, payload["summary"])
    output = {"summary": summary, "cases": records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"changed cases: {', '.join(record['id'] for record in changed) or 'none'}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
