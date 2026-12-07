"""One-click retrieval regression for the RAG pipeline.

This is intentionally a *retrieval-only* script:
- no answer generation, no LLM-as-judge;
- reuses the production router, self-query, hybrid retrieval, reranker and
  GraphRAG graph-boost path;
- evaluates page-level Hit@k / MRR@k / Recall@k / nDCG@k.

Examples:
    python tests/test_RetrievalEval.py
    python tests/test_RetrievalEval.py --mode both
    python tests/test_RetrievalEval.py --mode baseline --limit 20
    python tests/test_RetrievalEval.py --dataset tests/qa_set_v2.jsonl

Modes:
    current   router + self-query + hybrid + GraphRAG (when available)
    baseline  router + self-query + hybrid, no GraphRAG
    both      run both and print the comparison
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from my_rag.config import PROJECT_ROOT, VECTOR_STORE_DIR
from my_rag.core.chunk_catalog import ChunkCatalog, build_chunk_catalog
from my_rag.core.hybrid import retrieve_hybrid_with_rerank
from my_rag.core.retriever import (
    build_self_query_retriever,
    construct_structured_query,
)
from my_rag.core.router import route_query
from my_rag.core.vector_store import load_vector_store
from my_rag.graphrag.service import (
    build_graph_retriever,
    graphrag_available,
)
from my_rag.model.embedding import get_embedding_model
from my_rag.model.llm import get_llm
from my_rag.model.reranker import DEFAULT_DOC_TYPE_PENALTIES

DEFAULT_DATASET = PROJECT_ROOT / "tests" / "qa_set_v2.jsonl"
DEFAULT_REPORT = (
    PROJECT_ROOT
    / "tests"
    / "evaluation"
    / "staged"
    / "oneclick_retrieval.json"
)


def load_cases(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def parse_ks(value: str) -> list[int]:
    ks = sorted({int(part.strip()) for part in value.split(",") if part.strip()})
    if not ks or any(k <= 0 for k in ks):
        raise argparse.ArgumentTypeError("--k must be a positive comma list")
    return ks


def dedupe_urls(documents: list[Any]) -> list[str]:
    urls: list[str] = []
    seen: set[str] = set()
    for document in documents:
        url = document.metadata.get("url")
        if url and url not in seen:
            seen.add(url)
            urls.append(url)
    return urls


def case_metrics(
    retrieved_urls: list[str],
    relevant_urls: list[str],
    cutoffs: list[int],
) -> dict[str, dict[str, float | int | None]]:
    relevant = set(relevant_urls)
    metrics: dict[str, dict[str, float | int | None]] = {}
    for k in cutoffs:
        top = retrieved_urls[:k]
        ranks = [
            index
            for index, url in enumerate(top, start=1)
            if url in relevant
        ]
        recall = (
            len({url for url in top if url in relevant}) / len(relevant)
            if relevant
            else 0.0
        )
        dcg = sum(1.0 / math.log2(rank + 1) for rank in ranks)
        ideal_count = min(len(relevant), k)
        idcg = sum(
            1.0 / math.log2(index + 1)
            for index in range(1, ideal_count + 1)
        )
        metrics[str(k)] = {
            "hit": 1.0 if ranks else 0.0,
            "mrr": 1.0 / ranks[0] if ranks else 0.0,
            "recall": recall,
            "ndcg": dcg / idcg if idcg else 0.0,
            "rank": ranks[0] if ranks else None,
        }
    return metrics


def mean_metrics(
    records: list[dict[str, Any]],
    k: int,
) -> dict[str, float]:
    values = [
        record["metrics"][str(k)]
        for record in records
        if record.get("relevant_urls")
    ]
    if not values:
        return {"hit": 0.0, "mrr": 0.0, "recall": 0.0, "ndcg": 0.0}
    return {
        "hit": sum(value["hit"] for value in values) / len(values),
        "mrr": sum(value["mrr"] for value in values) / len(values),
        "recall": sum(value["recall"] for value in values) / len(values),
        "ndcg": sum(value["ndcg"] for value in values) / len(values),
    }


class RetrievalEvaluator:
    def __init__(
        self,
        dataset: Path,
        mode: str,
        cutoffs: list[int],
        candidate_k: int,
        coarse_k: int,
        graph_candidate_k: int,
        graph_boost_k: int,
        graph_boost_weight: float,
        limit: int = 0,
    ) -> None:
        self.dataset = dataset
        self.mode = mode
        self.cutoffs = cutoffs
        self.candidate_k = candidate_k
        self.coarse_k = coarse_k
        self.final_k = max(cutoffs)
        self.graph_candidate_k = graph_candidate_k
        self.graph_boost_k = graph_boost_k
        self.graph_boost_weight = graph_boost_weight
        self.cases = load_cases(dataset)
        if limit > 0:
            self.cases = self.cases[:limit]

        self.catalog: ChunkCatalog = build_chunk_catalog()
        self.embeddings = get_embedding_model()
        self.vector_store = load_vector_store(
            VECTOR_STORE_DIR,
            self.embeddings,
        )
        self.llm = get_llm()
        self.graph_retriever = None
        if mode in {"current", "both"}:
            if graphrag_available():
                self.graph_retriever = build_graph_retriever(
                    self.catalog,
                    embeddings=self.embeddings,
                    llm=self.llm,
                )
            else:
                print(
                    "GraphRAG artifacts not found; current mode will behave "
                    "like baseline.",
                    flush=True,
                )
        self.self_query_retrievers: dict[tuple[str, ...], Any] = {}

    def _get_self_query_retriever(self, allowed_fields: tuple[str, ...]) -> Any:
        if allowed_fields not in self.self_query_retrievers:
            self.self_query_retrievers[allowed_fields] = (
                build_self_query_retriever(
                    self.vector_store,
                    self.llm,
                    k=self.candidate_k,
                    allowed_fields=allowed_fields,
                )
            )
        return self.self_query_retrievers[allowed_fields]

    def _retrieve(
        self,
        question: str,
        enable_graph: bool,
    ) -> dict[str, Any]:
        decision = route_query(question, enable_graph=enable_graph)
        route = decision.route
        search_query = question
        metadata_filter = None

        if route == "self_query":
            retriever = self._get_self_query_retriever(
                tuple(decision.allowed_fields)
            )
            structured = construct_structured_query(retriever, question)
            search_query, search_kwargs = (
                retriever.structured_query_translator.visit_structured_query(
                    structured
                )
            )
            search_query = search_query.strip() or question
            metadata_filter = search_kwargs.get("filter")

        graph_result = None
        if route == "graphrag" and self.graph_retriever is not None:
            graph_result = self.graph_retriever.retrieve(
                search_query,
                k=self.graph_candidate_k,
                metadata_filter=metadata_filter,
            )

        graph_documents = (
            list(getattr(graph_result, "documents", []) or [])
            if graph_result is not None
            else None
        )
        documents = retrieve_hybrid_with_rerank(
            self.vector_store,
            self.catalog,
            search_query,
            candidate_k=self.candidate_k,
            coarse_k=self.coarse_k,
            final_k=self.final_k,
            metadata_filter=metadata_filter,
            doc_type_penalties=DEFAULT_DOC_TYPE_PENALTIES,
            expand_siblings=True,
            sibling_window=2,
            max_chars=3000,
            graphrag_documents=graph_documents,
            graph_booster=(
                self.graph_retriever
                if route == "graphrag" and self.graph_retriever is not None
                else None
            ),
        )

        fallback_used = False
        if not documents and metadata_filter is not None:
            fallback_used = True
            documents = retrieve_hybrid_with_rerank(
                self.vector_store,
                self.catalog,
                question,
                candidate_k=self.candidate_k,
                coarse_k=self.coarse_k,
                final_k=self.final_k,
                metadata_filter=None,
                doc_type_penalties=DEFAULT_DOC_TYPE_PENALTIES,
                expand_siblings=True,
                sibling_window=2,
                max_chars=3000,
            )
            search_query = question
            metadata_filter = None

        return {
            "route": route,
            "route_reason": decision.reason,
            "search_query": search_query,
            "metadata_filter": metadata_filter,
            "fallback_used": fallback_used,
            "documents": documents,
        }

    def run(self) -> dict[str, Any]:
        started = time.time()
        records: list[dict[str, Any]] = []
        for index, case in enumerate(self.cases, start=1):
            question = (
                case.get("standalone_question") or case["question"]
            )
            relevant_urls = list(case.get("relevant_urls") or [])
            record: dict[str, Any] = {
                "id": case["id"],
                "question": case["question"],
                "evaluation_question": question,
                "question_type": case.get("question_type")
                or case.get("type"),
                "doc_area": case.get("doc_area"),
                "language": case.get("language"),
                "answerable": case.get("answerable", True),
                "relevant_urls": relevant_urls,
                "expected_router": case.get("expected_router"),
                "route": None,
                "route_reason": None,
                "search_query": None,
                "metadata_filter": None,
                "fallback_used": False,
                "retrieved_urls": [],
                "metrics": {},
                "error": None,
            }
            try:
                enabled_graph = (
                    self.mode in {"current", "both"}
                    and self.graph_retriever is not None
                )
                result = self._retrieve(question, enabled_graph)
                record.update(
                    {
                        "route": result["route"],
                        "route_reason": result["route_reason"],
                        "search_query": result["search_query"],
                        "metadata_filter": result["metadata_filter"],
                        "fallback_used": result["fallback_used"],
                        "retrieved_urls": dedupe_urls(
                            result["documents"]
                        ),
                    }
                )
                record["metrics"] = case_metrics(
                    record["retrieved_urls"],
                    relevant_urls,
                    self.cutoffs,
                )
            except Exception as exc:
                record["error"] = str(exc)
                record["metrics"] = {
                    str(k): {
                        "hit": 0.0,
                        "mrr": 0.0,
                        "recall": 0.0,
                        "ndcg": 0.0,
                        "rank": None,
                    }
                    for k in self.cutoffs
                }
            records.append(record)
            metrics = record["metrics"][str(max(self.cutoffs))]
            print(
                f"[{index}/{len(self.cases)}] {record['id']} "
                f"route={record['route']} "
                f"hit@{max(self.cutoffs)}={metrics['hit']:.0f} "
                f"urls={record['retrieved_urls'][:2]}",
                flush=True,
            )

        retrieval_records = [
            record for record in records if record["relevant_urls"]
        ]
        summary: dict[str, Any] = {
            "mode": self.mode,
            "dataset": str(self.dataset),
            "cases": len(records),
            "retrieval_cases": len(retrieval_records),
            "elapsed_seconds": round(time.time() - started, 1),
            "settings": {
                "candidate_k": self.candidate_k,
                "coarse_k": self.coarse_k,
                "final_k": self.final_k,
                "graph_candidate_k": self.graph_candidate_k,
                "graph_boost_k": self.graph_boost_k,
                "graph_boost_weight": self.graph_boost_weight,
                "cutoffs": self.cutoffs,
            },
            "route_counts": dict(Counter(record["route"] for record in records)),
            "route_accuracy": (
                sum(
                    1
                    for record in records
                    if record["route"] == record["expected_router"]
                )
                / len(records)
                if records
                else 0.0
            ),
            "metrics": {
                str(k): mean_metrics(retrieval_records, k)
                for k in self.cutoffs
            },
            "by_question_type": {},
            "by_doc_area": {},
            "errors": [
                {"id": record["id"], "error": record["error"]}
                for record in records
                if record["error"]
            ],
        }

        max_k = max(self.cutoffs)
        for key in ("question_type", "doc_area"):
            grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for record in retrieval_records:
                grouped[str(record.get(key) or "unknown")].append(record)
            summary[f"by_{key}"] = {
                name: {
                    "cases": len(items),
                    **mean_metrics(items, max_k),
                }
                for name, items in sorted(grouped.items())
            }

        return {"summary": summary, "cases": records}


def format_markdown(
    results: dict[str, dict[str, Any]],
    cutoffs: list[int],
) -> str:
    lines = ["# One-click Retrieval Regression", ""]
    first = next(iter(results.values()))
    summary = first["summary"]
    lines.extend(
        [
            f"- Dataset: `{summary['dataset']}`",
            f"- Cases: {summary['cases']} "
            f"(retrieval cases: {summary['retrieval_cases']})",
            f"- Settings: `{summary['settings']}`",
            "",
        ]
    )
    for mode, result in results.items():
        summary = result["summary"]
        lines.extend(
            [
                f"## {mode}",
                "",
                f"- Route accuracy: {summary['route_accuracy']:.4f}",
                f"- Route counts: `{summary['route_counts']}`",
                "",
                "| k | Hit@k | MRR@k | Recall@k | nDCG@k |",
                "|---:|---:|---:|---:|---:|",
            ]
        )
        for k in cutoffs:
            metric = summary["metrics"][str(k)]
            lines.append(
                f"| {k} | {metric['hit']:.4f} | {metric['mrr']:.4f} | "
                f"{metric['recall']:.4f} | {metric['ndcg']:.4f} |"
            )
        lines.extend(["", "### By question type", ""])
        lines.append("| type | n | Hit | MRR | Recall | nDCG |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for name, metric in summary["by_question_type"].items():
            lines.append(
                f"| {name} | {metric['cases']} | {metric['hit']:.4f} | "
                f"{metric['mrr']:.4f} | {metric['recall']:.4f} | "
                f"{metric['ndcg']:.4f} |"
            )
        lines.append("")

    if len(results) == 2:
        lines.extend(
            [
                "> Baseline route accuracy is computed against the same",
                "> `expected_router` labels, so it is lower for questions that",
                "> are intentionally routed to `graphrag` in the current version.",
                "",
            ]
        )
        baseline, current = results["baseline"], results["current"]
        lines.extend(
            [
                "## Delta (current - baseline)",
                "",
                "| k | Hit | MRR | Recall | nDCG |",
                "|---:|---:|---:|---:|---:|",
            ]
        )
        for k in cutoffs:
            b = baseline["summary"]["metrics"][str(k)]
            c = current["summary"]["metrics"][str(k)]
            lines.append(
                f"| {k} | {c['hit'] - b['hit']:+.4f} | "
                f"{c['mrr'] - b['mrr']:+.4f} | "
                f"{c['recall'] - b['recall']:+.4f} | "
                f"{c['ndcg'] - b['ndcg']:+.4f} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="One-click page-level retrieval regression"
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument(
        "--mode",
        choices=("current", "baseline", "both"),
        default="current",
        help="current=GraphRAG-aware; baseline=no GraphRAG; both=compare",
    )
    parser.add_argument(
        "--k",
        type=parse_ks,
        default=parse_ks("1,3,5"),
        help="comma-separated cutoffs, default 1,3,5",
    )
    parser.add_argument("--candidate-k", type=int, default=50)
    parser.add_argument("--coarse-k", type=int, default=20)
    parser.add_argument("--graph-candidate-k", type=int, default=4)
    parser.add_argument("--graph-boost-k", type=int, default=10)
    parser.add_argument("--graph-boost-weight", type=float, default=0.35)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--no-report", action="store_true")
    args = parser.parse_args()

    modes = (
        ["baseline", "current"]
        if args.mode == "both"
        else [args.mode]
    )
    results: dict[str, Any] = {}
    # Build once, then run each mode with the same catalog/vector store/
    # graph retriever. Reloading the embedding model for both modes is slow.
    evaluator = RetrievalEvaluator(
        dataset=args.dataset,
        mode=args.mode,
        cutoffs=args.k,
        candidate_k=args.candidate_k,
        coarse_k=args.coarse_k,
        graph_candidate_k=args.graph_candidate_k,
        graph_boost_k=args.graph_boost_k,
        graph_boost_weight=args.graph_boost_weight,
        limit=args.limit,
    )
    for mode in modes:
        print(f"\n=== Retrieval mode: {mode} ===", flush=True)
        evaluator.mode = mode
        results[mode] = evaluator.run()

    if not args.no_report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(results, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        args.report.with_suffix(".md").write_text(
            format_markdown(results, args.k),
            encoding="utf-8",
        )
        print(f"\nreport: {args.report}", flush=True)

    print("\n=== Summary ===", flush=True)
    for mode, result in results.items():
        summary = result["summary"]
        print(
            f"{mode}: route_acc={summary['route_accuracy']:.4f} "
            f"cases={summary['retrieval_cases']}",
            flush=True,
        )
        for k in args.k:
            metric = summary["metrics"][str(k)]
            print(
                f"  @{k}: hit={metric['hit']:.4f} mrr={metric['mrr']:.4f} "
                f"recall={metric['recall']:.4f} ndcg={metric['ndcg']:.4f}",
                flush=True,
            )
    if len(results) == 2:
        print("\nDelta (current - baseline):", flush=True)
        for k in args.k:
            b = results["baseline"]["summary"]["metrics"][str(k)]
            c = results["current"]["summary"]["metrics"][str(k)]
            print(
                f"  @{k}: hit={c['hit']-b['hit']:+.4f} "
                f"mrr={c['mrr']-b['mrr']:+.4f} "
                f"recall={c['recall']-b['recall']:+.4f} "
                f"ndcg={c['ndcg']-b['ndcg']:+.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
