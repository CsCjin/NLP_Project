"""Generic final-answer quality evaluation for the RAG chain.

It evaluates the final answer, not just retrieval:
- rule metrics: citation, language, refusal, must-keep coverage;
- LLM judge: correctness, faithfulness, completeness, citation accuracy,
  refusal correctness, language consistency and conciseness;
- optional Draft-Critic loop fields.

Examples:
    python tests/test_AnswerQualityEval.py --mode baseline --limit 10
    python tests/test_AnswerQualityEval.py --mode current --limit 10
    python tests/test_AnswerQualityEval.py --mode current --workers 4

The result JSON is written under data/staged/ by default. Use
tests/make_quality_report.py to build a comparison report.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from langchain_deepseek import ChatDeepSeek

from my_rag.config import PROJECT_ROOT
from my_rag.core.rag_chain import (
    build_rag_chain,
    detect_answer_language,
    format_documents,
    language_matches,
)

DEFAULT_DATASET = PROJECT_ROOT / "tests" / "qa_set_v2.jsonl"
DEFAULT_REPORT = PROJECT_ROOT / "data" / "staged" / "quality.json"
CHECKPOINT_DIR = PROJECT_ROOT / "data" / "staged"

JUDGE_SYSTEM = """你是严格的 RAG 最终回答评审。
只依据问题、参考答案、context 和候选回答做判断，不使用外部知识。
只输出 JSON，不要 Markdown 代码块，不要解释。
JSON schema：
{
  "correctness": 0,
  "faithfulness": 0,
  "completeness": 0,
  "citation_accuracy": 0,
  "refusal_correct": 0,
  "language_consistency": 0,
  "conciseness": 0,
  "reason": "简短原因"
}

评分规则：
- correctness：事实、API、参数、版本、条件是否与参考答案一致。
- faithfulness：是否只使用 context 中的信息，没有编造。
- completeness：参考答案中的关键步骤、参数、限制是否覆盖。
- citation_accuracy：引用 [S#] 是否存在并支持对应结论；不可回答题正确拒答可给 1。
- refusal_correct：不可回答题应拒答；可回答题不应拒答。
- language_consistency：回答语言是否与问题语言一致。
- conciseness：是否有重复、无关内容或过度展开。
每项只能是 0 或 1。"""

JUDGE_USER = """问题：
{question}

参考答案：
{reference}

Context：
{context}

候选回答：
{answer}

请输出 JSON。"""

REFUSAL_PATTERN = re.compile(
    r"无法从(?:给定|提供)?(?:的)?文档|"
    r"没有(?:相关|足够)的?(?:信息|文档)|"
    r"文档中(?:没有|未)|"
    r"无法回答|"
    r"cannot (?:find|answer)|"
    r"not (?:found|enough)|"
    r"no (?:relevant )?information|"
    r"unable to answer",
    re.IGNORECASE,
)
CITATION_PATTERN = re.compile(r"\[S(\d+)\]")


def load_cases(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def parse_judge(text: str) -> dict[str, Any]:
    value = (text or "").strip()
    value = re.sub(r"^```(?:json)?\s*|\s*```$", "", value, flags=re.I)
    start = value.find("{")
    end = value.rfind("}")
    if start >= 0 and end > start:
        value = value[start : end + 1]
    payload = json.loads(value)
    if not isinstance(payload, dict):
        raise ValueError("judge output is not an object")
    dimensions = (
        "correctness",
        "faithfulness",
        "completeness",
        "citation_accuracy",
        "refusal_correct",
        "language_consistency",
        "conciseness",
    )
    return {
        **{name: int(bool(payload.get(name, 0))) for name in dimensions},
        "reason": str(payload.get("reason") or ""),
    }


def rule_metrics(
    case: dict[str, Any],
    answer: str,
    context: str,
) -> dict[str, Any]:
    answer_text = answer or ""
    valid_ids = {int(value) for value in CITATION_PATTERN.findall(context)}
    cited_ids = {int(value) for value in CITATION_PATTERN.findall(answer_text)}
    citation_present = bool(cited_ids)
    citation_valid = bool(cited_ids) and cited_ids <= valid_ids
    expected_language = "中文" if case.get("language") == "zh" else "英文"
    language_ok = language_matches(answer_text, expected_language)
    refusal = bool(REFUSAL_PATTERN.search(answer_text))
    terms = [str(term) for term in (case.get("must_keep_terms") or [])]
    covered = sum(
        1 for term in terms if term.lower() in answer_text.lower()
    )
    return {
        "citation_present": citation_present,
        "citation_valid": citation_valid,
        "language_ok": language_ok,
        "refusal_detected": refusal,
        "answer_chars": len(answer_text),
        "must_keep_terms": len(terms),
        "must_keep_covered": covered,
        "must_keep_coverage": covered / len(terms) if terms else 1.0,
    }


def build_judge(timeout: int) -> ChatDeepSeek:
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY is not set")
    return ChatDeepSeek(
        model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
        api_key=api_key,
        temperature=0,
        timeout=timeout,
    )


def judge_answer(
    judge: ChatDeepSeek,
    case: dict[str, Any],
    answer: str,
    context: str,
) -> dict[str, Any]:
    context = context[:16000]
    response = judge.invoke(
        [
            ("system", JUDGE_SYSTEM),
            (
                "human",
                JUDGE_USER.format(
                    question=case.get("standalone_question")
                    or case["question"],
                    reference=case.get("reference_answer", ""),
                    context=context,
                    answer=answer,
                ),
            ),
        ]
    )
    content = getattr(response, "content", response)
    if not isinstance(content, str):
        content = str(content)
    return parse_judge(content)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Final-answer quality evaluation for RAG"
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument(
        "--mode",
        choices=("baseline", "current"),
        default="current",
        help="baseline=one-pass; current=critic loop (if enabled)",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument(
        "--restart",
        action="store_true",
        help="clear the checkpoint before running",
    )
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument(
        "--no-judge",
        action="store_true",
        help="only rule metrics; useful for a quick smoke test",
    )
    parser.add_argument(
        "--use-structural-graph",
        action="store_true",
        help="enable document_graph context expansion (slow)",
    )
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--coarse-k", type=int, default=8)
    parser.add_argument("--critic-max-rounds", type=int, default=1)
    parser.add_argument(
        "--critic-selector",
        action="store_true",
        help="select draft vs revised instead of always using revised",
    )
    parser.add_argument(
        "--retrieval-retry",
        action="store_true",
        help="re-retrieve once using critic missing_evidence",
    )
    parser.add_argument(
        "--citation-repair",
        action="store_true",
        help="audit and deterministically repair [S#] citations",
    )
    parser.add_argument("--citation-max-edits", type=int, default=8)
    parser.add_argument(
        "--citation-retry",
        action="store_true",
        help="re-retrieve once when citation repair finds unsupported claims",
    )
    parser.add_argument(
        "--critic-trigger",
        choices=("always", "auto", "never"),
        default="always",
    )
    args = parser.parse_args()

    cases = load_cases(args.dataset)
    if args.limit:
        cases = cases[: args.limit]
    report_path = args.report or (
        DEFAULT_REPORT.with_name(f"quality_{args.mode}.json")
    )
    checkpoint_path = CHECKPOINT_DIR / f"quality_{args.mode}.jsonl"
    if args.restart and checkpoint_path.exists():
        checkpoint_path.unlink()

    checkpoint: dict[str, dict[str, Any]] = {}
    if checkpoint_path.exists():
        for line in checkpoint_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            checkpoint[record["id"]] = record

    print("Loading RAG chain...", flush=True)
    chain = build_rag_chain(
        use_graphrag=True,
        use_critic=args.mode == "current",
        critic_max_rounds=args.critic_max_rounds,
        critic_trigger=args.critic_trigger,
        critic_selector=args.critic_selector,
        use_retrieval_retry=args.retrieval_retry,
        use_citation_repair=args.citation_repair,
        citation_repair_max_edits=args.citation_max_edits,
        use_citation_retry=args.citation_retry,
        candidate_k=args.candidate_k,
        coarse_k=args.coarse_k,
        use_graph=args.use_structural_graph,
    )
    judge = None if args.no_judge else build_judge(args.timeout)

    generated: list[dict[str, Any]] = []
    for index, case in enumerate(cases, start=1):
        existing = checkpoint.get(case["id"])
        if existing:
            generated.append(existing)
            continue
        question = case.get("standalone_question") or case["question"]
        try:
            response = chain.ask(question)
            context = format_documents(response.sources)
            record = {
                "id": case["id"],
                "question": case["question"],
                "evaluation_question": question,
                "question_type": case.get("question_type")
                or case.get("type"),
                "doc_area": case.get("doc_area"),
                "language": case.get("language"),
                "answerable": case.get("answerable", True),
                "expected_router": case.get("expected_router"),
                "route": response.route,
                "answer": response.answer,
                "draft_answer": response.draft_answer,
                "critique": response.critique,
                "revision_rounds": response.revision_rounds,
                "critic_accepted": response.critic_accepted,
                "critic_fallback": response.critic_fallback,
                "retrieval_retry_used": response.retrieval_retry_used,
                "retrieval_retry_query": response.retrieval_retry_query,
                "citation_repair": response.citation_repair,
                "citation_retry_used": response.citation_retry_used,
                "citation_retry_selected": response.citation_retry_selected,
                "citation_retry_query": response.citation_retry_query,
                "retrieved_urls": [
                    document.metadata.get("url")
                    for document in (response.retrieval_sources or [])
                    if document.metadata.get("url")
                ],
                "context_urls": [
                    document.metadata.get("url")
                    for document in response.sources
                    if document.metadata.get("url")
                ],
                "context": context,
                "rules": rule_metrics(case, response.answer, context),
                "judge": None,
                "judge_error": None,
            }
        except Exception as exc:
            record = {
                "id": case["id"],
                "question": case["question"],
                "evaluation_question": question,
                "question_type": case.get("question_type")
                or case.get("type"),
                "doc_area": case.get("doc_area"),
                "language": case.get("language"),
                "answerable": case.get("answerable", True),
                "expected_router": case.get("expected_router"),
                "route": None,
                "answer": "",
                "draft_answer": None,
                "critique": None,
                "revision_rounds": 0,
                "critic_accepted": None,
                "critic_fallback": None,
                "retrieval_retry_used": False,
                "retrieval_retry_query": None,
                "citation_repair": None,
                "citation_retry_used": False,
                "citation_retry_selected": False,
                "citation_retry_query": None,
                "retrieved_urls": [],
                "context_urls": [],
                "context": "",
                "rules": {},
                "judge": None,
                "judge_error": str(exc),
            }
        generated.append(record)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        with checkpoint_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(
            f"[{index}/{len(cases)}] {case['id']} route={record['route']}",
            flush=True,
        )

    if judge is not None:
        pending = [
            record
            for record in generated
            if record.get("judge") is None and record.get("judge_error") is None
        ]
        if pending:
            print(
                f"Judging {len(pending)} answers with {args.workers} workers...",
                flush=True,
            )
            with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
                futures = {
                    executor.submit(
                        judge_answer,
                        judge,
                        next(case for case in cases if case["id"] == record["id"]),
                        record["answer"],
                        record["context"],
                    ): record
                    for record in pending
                }
                for future in as_completed(futures):
                    record = futures[future]
                    try:
                        record["judge"] = future.result()
                    except Exception as exc:
                        record["judge_error"] = str(exc)
                    print(
                        f"judged {record['id']}",
                        flush=True,
                    )

    # Merge with previously checkpointed records not in this limited run.
    for case in cases:
        checkpoint[case["id"]] = next(
            record for record in generated if record["id"] == case["id"]
        )
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.write_text(
        "\n".join(
            json.dumps(record, ensure_ascii=False)
            for record in checkpoint.values()
        )
        + "\n",
        encoding="utf-8",
    )

    judge_dimensions = (
        "correctness",
        "faithfulness",
        "completeness",
        "citation_accuracy",
        "refusal_correct",
        "language_consistency",
        "conciseness",
    )
    judged = [record for record in generated if record.get("judge")]
    summary: dict[str, Any] = {
        "mode": args.mode,
        "dataset": str(args.dataset),
        "cases": len(generated),
        "judged": len(judged),
        "judge_errors": sum(
            1 for record in generated if record.get("judge_error")
        ),
        "settings": {
            "critic_max_rounds": args.critic_max_rounds,
            "critic_trigger": args.critic_trigger,
            "critic_selector": args.critic_selector,
            "retrieval_retry": args.retrieval_retry,
            "citation_repair": args.citation_repair,
            "citation_max_edits": args.citation_max_edits,
            "citation_retry": args.citation_retry,
            "use_critic": args.mode == "current",
            "candidate_k": args.candidate_k,
            "coarse_k": args.coarse_k,
            "use_structural_graph": args.use_structural_graph,
            "no_judge": args.no_judge,
        },
        "rule_metrics": {
            name: sum(
                1
                for record in generated
                if record.get("rules", {}).get(name)
            )
            / len(generated)
            if generated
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
                for record in generated
            )
            / len(generated)
            if generated
            else 0.0
        ),
        "judge": {
            name: sum(record["judge"][name] for record in judged)
            / len(judged)
            if judged
            else 0.0
            for name in judge_dimensions
        },
        "by_question_type": {},
        "critic": {
            "revision_rate": sum(
                1 for record in generated if record.get("revision_rounds")
            )
            / len(generated)
            if generated
            else 0.0,
            "accepted_rate": sum(
                1
                for record in generated
                if record.get("critic_accepted") is True
            )
            / len(generated)
            if generated
            else 0.0,
            "fallback_rate": sum(
                1 for record in generated if record.get("critic_fallback")
            )
            / len(generated)
            if generated
            else 0.0,
        },
        "retrieval": {
            "used_rate": sum(
                1 for record in generated if record.get("retrieval_retry_used"))
            / len(generated)
            if generated
            else 0.0,
        },
        "citation_retry": {
            "used_rate": sum(
                1
                for record in generated
                if record.get("citation_retry_used")
            )
            / len(generated)
            if generated
            else 0.0,
            "selected_rate": sum(
                1
                for record in generated
                if record.get("citation_retry_selected")
            )
            / len(generated)
            if generated
            else 0.0,
        },
    }
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in judged:
        by_type[str(record.get("question_type") or "unknown")].append(record)
    summary["by_question_type"] = {
        name: {
            "cases": len(items),
            **{
                dimension: sum(item["judge"][dimension] for item in items)
                / len(items)
                for dimension in judge_dimensions
            },
        }
        for name, items in sorted(by_type.items())
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(
            {"summary": summary, "cases": generated},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    lines = [
        f"# Answer Quality Evaluation ({args.mode})",
        "",
        f"- Dataset: `{args.dataset}`",
        f"- Cases: {summary['cases']} (judged: {summary['judged']})",
        f"- Judge errors: {summary['judge_errors']}",
        "",
        "## Judge dimensions",
        "",
        "| dimension | score |",
        "|---|---:|",
    ]
    for name in judge_dimensions:
        lines.append(f"| {name} | {summary['judge'][name]:.4f} |")
    lines.extend(
        [
            "",
            "## Rule metrics",
            "",
            f"- must_keep_coverage: {summary['must_keep_coverage']:.4f}",
        ]
    )
    for name, value in summary["rule_metrics"].items():
        lines.append(f"- {name}: {value:.4f}")
    lines.extend(
        [
            "",
            "## Critic",
            "",
            f"- revision_rate: {summary['critic']['revision_rate']:.4f}",
            f"- accepted_rate: {summary['critic']['accepted_rate']:.4f}",
            f"- fallback_rate: {summary['critic']['fallback_rate']:.4f}",
            "",
            "## Retrieval retry",
            "",
            f"- used_rate: {summary['retrieval']['used_rate']:.4f}",
            "",
            "## Citation retry",
            "",
            f"- used_rate: {summary['citation_retry']['used_rate']:.4f}",
            f"- selected_rate: "
            f"{summary['citation_retry']['selected_rate']:.4f}",
            "",
        ]
    )
    report_path.with_suffix(".md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )
    print(f"report: {report_path}", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
