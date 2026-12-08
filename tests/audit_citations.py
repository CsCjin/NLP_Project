"""Audit claim-level citation support in a final-answer quality report."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from my_rag.core.citation_repair import CitationRepairer

CITATION_HEADER = re.compile(r"^\[S(\d+)\]\s*标题:\s*([^\n]*)")


def documents_from_context(context: str) -> list[Document]:
    documents: list[tuple[int, Document]] = []
    for part in re.split(r"\n\n(?=\[S\d+\])", context or ""):
        header = CITATION_HEADER.search(part)
        if not header:
            continue
        index = int(header.group(1))
        title = header.group(2).strip()
        url_match = re.search(r"^URL:\s*(.*)$", part, re.MULTILINE)
        content_match = re.search(r"内容:\s*(.*)$", part, re.DOTALL)
        content = content_match.group(1).strip() if content_match else part
        url = url_match.group(1).strip() if url_match else None
        platform = None
        if url:
            if "/javascript/" in url:
                platform = "JavaScript"
            elif "/python/" in url:
                platform = "Python"
        documents.append(
            (
                index,
                Document(
                    page_content=content,
                    metadata={
                        "title": title,
                        "url": url,
                        "platform": platform,
                    },
                ),
            )
        )
    documents.sort(key=lambda item: item[0])
    return [document for _, document in documents]


def micro_metrics(audits: list[dict[str, Any]]) -> dict[str, Any]:
    claims = sum(int(audit.get("claims", 0)) for audit in audits)
    citations = sum(int(audit.get("citations", 0)) for audit in audits)
    supported = sum(
        int(audit.get("supported_citations", 0)) for audit in audits
    )
    unsupported = sum(
        int(audit.get("unsupported_citations", 0)) for audit in audits
    )
    invalid = sum(int(audit.get("invalid_citations", 0)) for audit in audits)
    claims_with_supported = sum(
        int(audit.get("claims_with_supported_citation", 0))
        for audit in audits
    )
    claims_missing = sum(
        int(audit.get("claims_missing_citation", 0)) for audit in audits
    )
    claims_without_support = sum(
        int(audit.get("claims_without_any_support", 0)) for audit in audits
    )
    precision = supported / citations if citations else 0.0
    recall = claims_with_supported / claims if claims else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "claims": claims,
        "citations": citations,
        "supported_citations": supported,
        "unsupported_citations": unsupported,
        "invalid_citations": invalid,
        "claims_with_supported_citation": claims_with_supported,
        "claims_missing_citation": claims_missing,
        "claims_without_any_support": claims_without_support,
        "citation_precision": precision,
        "citation_recall": recall,
        "citation_f1": f1,
        "invalid_citation_rate": invalid / citations if citations else 0.0,
        "missing_citation_rate": claims_missing / claims if claims else 0.0,
        "unsupported_claim_rate": (
            claims_without_support / claims if claims else 0.0
        ),
    }


def load_cases(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    cases = payload.get("cases")
    if not isinstance(cases, list):
        raise ValueError(f"expected a quality report with cases list: {path}")
    return cases


def audit_cases(
    cases: list[dict[str, Any]],
    repairer: CitationRepairer,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    pre_audits: list[dict[str, Any]] = []
    post_audits: list[dict[str, Any]] = []
    per_case: list[dict[str, Any]] = []
    for case in cases:
        documents = documents_from_context(case.get("context") or "")
        answer = case.get("answer") or ""
        repair = case.get("citation_repair") or {}
        original = repair.get("original_answer") or answer
        pre = repairer.audit(case.get("question") or "", documents, original)
        post = repairer.audit(case.get("question") or "", documents, answer)
        pre_audits.append(pre.totals)
        post_audits.append(post.totals)
        per_case.append(
            {
                "id": case.get("id"),
                "question_type": case.get("question_type"),
                "pre": pre.totals,
                "post": post.totals,
                "repair": {
                    "enabled": bool(case.get("citation_repair")),
                    "repaired": bool(repair.get("repaired")),
                    "fallback": bool(repair.get("fallback")),
                    "edit_count": len(repair.get("edits") or []),
                },
            }
        )
    pre_summary = micro_metrics(pre_audits)
    post_summary = micro_metrics(post_audits)
    return pre_summary, post_summary, per_case


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--baseline-report", type=Path, default=None)
    parser.add_argument("--name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    cases = load_cases(args.report)
    if args.limit:
        cases = cases[: args.limit]
    repairer = CitationRepairer()
    pre_summary, post_summary, per_case = audit_cases(cases, repairer)
    current = {
        "summary": post_summary,
        "pre_summary": pre_summary,
        "repair": {
            "cases": len(cases),
            "enabled_cases": sum(
                1 for case in per_case if case["repair"]["enabled"]
            ),
            "repaired_cases": sum(
                1 for case in per_case if case["repair"]["repaired"]
            ),
            "fallback_cases": sum(
                1 for case in per_case if case["repair"]["fallback"]
            ),
            "edit_count": sum(
                case["repair"]["edit_count"] for case in per_case
            ),
            "success_cases": sum(
                1
                for case in per_case
                if case["post"]["citation_f1"]
                > case["pre"]["citation_f1"] + 1e-9
            ),
            "regression_cases": sum(
                1
                for case in per_case
                if case["post"]["citation_f1"]
                < case["pre"]["citation_f1"] - 1e-9
            ),
            "unchanged_cases": sum(
                1
                for case in per_case
                if abs(
                    case["post"]["citation_f1"]
                    - case["pre"]["citation_f1"]
                )
                <= 1e-9
            ),
        },
        "cases": per_case,
    }

    baseline = None
    improved: list[str] = []
    degraded: list[str] = []
    delta: dict[str, float] = {}
    if args.baseline_report is not None:
        baseline_cases = load_cases(args.baseline_report)
        if args.limit:
            baseline_cases = baseline_cases[: args.limit]
        baseline_pre, baseline_post, baseline_per_case = audit_cases(
            baseline_cases, repairer
        )
        baseline = {
            "summary": baseline_post,
            "pre_summary": baseline_pre,
            "cases": baseline_per_case,
        }
        for name in (
            "citation_precision",
            "citation_recall",
            "citation_f1",
            "invalid_citation_rate",
            "missing_citation_rate",
            "unsupported_claim_rate",
        ):
            delta[name] = post_summary[name] - baseline_post[name]
        current_by_id = {
            str(case["id"]): case for case in per_case
        }
        for case in baseline_per_case:
            case_id = str(case["id"])
            if case_id not in current_by_id:
                continue
            before = case["post"]["citation_f1"]
            after = current_by_id[case_id]["post"]["citation_f1"]
            if after > before + 1e-9:
                improved.append(case_id)
            elif after < before - 1e-9:
                degraded.append(case_id)

    payload = {
        "name": args.name,
        "current": current,
        "baseline": baseline,
        "delta": delta,
        "improved": improved,
        "degraded": degraded,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        f"# {args.name}",
        "",
        "## Citation metrics",
        "",
        "| metric | pre-repair | post-repair |",
        "|---|---:|---:|",
    ]
    for name in (
        "citation_precision",
        "citation_recall",
        "citation_f1",
        "invalid_citation_rate",
        "missing_citation_rate",
        "unsupported_claim_rate",
    ):
        lines.append(
            f"| {name} | {pre_summary[name]:.4f} | "
            f"{post_summary[name]:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Counts",
            "",
            f"- Claims: {post_summary['claims']}",
            f"- Citations: {post_summary['citations']}",
            f"- Supported citations: {post_summary['supported_citations']}",
            f"- Unsupported citations: {post_summary['unsupported_citations']}",
            f"- Invalid citations: {post_summary['invalid_citations']}",
            f"- Missing-citation claims: {post_summary['claims_missing_citation']}",
            f"- Claims without any support: "
            f"{post_summary['claims_without_any_support']}",
            f"- Repair enabled cases: {current['repair']['enabled_cases']}",
            f"- Repaired cases: {current['repair']['repaired_cases']}",
            f"- Fallback cases: {current['repair']['fallback_cases']}",
            f"- Edits: {current['repair']['edit_count']}",
            f"- Success cases: {current['repair']['success_cases']}",
            f"- Regression cases: {current['repair']['regression_cases']}",
        ]
    )
    if baseline is not None:
        lines.extend(
            [
                "",
                "## Baseline vs current",
                "",
                "| metric | baseline | current | delta |",
                "|---|---:|---:|---:|",
            ]
        )
        for name in (
            "citation_precision",
            "citation_recall",
            "citation_f1",
            "invalid_citation_rate",
            "missing_citation_rate",
            "unsupported_claim_rate",
        ):
            base_value = baseline["summary"][name]
            current_value = post_summary[name]
            lines.append(
                f"| {name} | {base_value:.4f} | {current_value:.4f} | "
                f"{current_value - base_value:+.4f} |"
            )
        lines.extend(
            [
                "",
                f"- Improved: {', '.join(improved) or 'none'}",
                f"- Degraded: {', '.join(degraded) or 'none'}",
            ]
        )
    lines.append("")
    args.output.with_suffix(".md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )
    print(f"wrote {args.output} and {args.output.with_suffix('.md')}")


if __name__ == "__main__":
    main()
