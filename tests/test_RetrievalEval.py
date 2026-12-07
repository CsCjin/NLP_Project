"""Stage v2 retrieval evaluation: BM25 + dense hybrid."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from my_rag.config import PROJECT_ROOT, VECTOR_STORE_DIR
from my_rag.core.chunk_catalog import build_chunk_catalog
from my_rag.core.hybrid import retrieve_hybrid_with_rerank
from my_rag.core.vector_store import load_vector_store
from my_rag.model.embedding import get_embedding_model
from my_rag.model.reranker import DEFAULT_DOC_TYPE_PENALTIES

DEFAULT_DATASET = PROJECT_ROOT / "tests" / "qa_set_v2.jsonl"
DEFAULT_REPORT = PROJECT_ROOT / "data" / "staged" / "v2_retrieval.json"


def load_cases(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def parse_ks(value: str) -> list[int]:
    return sorted({int(part) for part in value.split(",") if part.strip()})


def dedupe_urls(documents: list[Any]) -> list[str]:
    urls: list[str] = []
    seen: set[str] = set()
    for document in documents:
        url = document.metadata.get("url")
        if url and url not in seen:
            seen.add(url)
            urls.append(url)
    return urls


def metrics(retrieved: list[str], relevant: list[str], cutoffs: list[int]) -> dict[str, dict]:
    relevant_set = set(relevant)
    result: dict[str, dict] = {}
    for k in cutoffs:
        top = retrieved[:k]
        ranks = [i for i, url in enumerate(top, 1) if url in relevant_set]
        recall = len({u for u in top if u in relevant_set}) / len(relevant_set) if relevant_set else 0.0
        dcg = sum(1.0 / math.log2(rank + 1) for rank in ranks)
        ideal = min(len(relevant_set), k)
        idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal + 1))
        result[str(k)] = {
            "hit": 1.0 if ranks else 0.0,
            "mrr": 1.0 / ranks[0] if ranks else 0.0,
            "recall": recall,
            "ndcg": dcg / idcg if idcg else 0.0,
            "rank": ranks[0] if ranks else None,
        }
    return result


def mean_metrics(records: list[dict], k: int) -> dict[str, float]:
    values = [r["metrics"][str(k)] for r in records if r["relevant_urls"]]
    if not values:
        return {"hit": 0.0, "mrr": 0.0, "recall": 0.0, "ndcg": 0.0}
    return {
        key: sum(v[key] for v in values) / len(values)
        for key in ("hit", "mrr", "recall", "ndcg")
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="v2 hybrid retrieval evaluation")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--k", type=parse_ks, default=parse_ks("1,3,5"))
    parser.add_argument("--candidate-k", type=int, default=50)
    parser.add_argument("--coarse-k", type=int, default=20)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    cases = load_cases(args.dataset)
    if args.limit:
        cases = cases[: args.limit]

    catalog = build_chunk_catalog()
    if not hasattr(catalog, "bm25"):
        print("Rebuilding catalog with BM25 for v2", flush=True)
        catalog = build_chunk_catalog(force_rebuild=True)
    embeddings = get_embedding_model()
    vector_store = load_vector_store(VECTOR_STORE_DIR, embeddings)
    final_k = max(args.k)
    records: list[dict] = []
    started = time.time()

    for index, case in enumerate(cases, start=1):
        question = case.get("standalone_question") or case["question"]
        relevant = list(case.get("relevant_urls") or [])
        try:
            docs = retrieve_hybrid_with_rerank(
                vector_store,
                catalog,
                question,
                candidate_k=args.candidate_k,
                coarse_k=args.coarse_k,
                final_k=final_k,
                doc_type_penalties=DEFAULT_DOC_TYPE_PENALTIES,
                expand_siblings=True,
                sibling_window=2,
                max_chars=3000,
            )
            retrieved = dedupe_urls(docs)
            record_metrics = metrics(retrieved, relevant, args.k)
        except Exception as exc:
            retrieved = []
            record_metrics = {
                str(k): {"hit": 0.0, "mrr": 0.0, "recall": 0.0, "ndcg": 0.0, "rank": None}
                for k in args.k
            }
            print(f"ERROR {case['id']}: {exc}", flush=True)
        records.append(
            {
                "id": case["id"],
                "question": case["question"],
                "evaluation_question": question,
                "question_type": case.get("question_type") or case.get("type"),
                "doc_area": case.get("doc_area"),
                "relevant_urls": relevant,
                "retrieved_urls": retrieved,
                "metrics": record_metrics,
            }
        )
        print(
            f"[{index}/{len(cases)}] {case['id']} "
            f"hit@{final_k}={record_metrics[str(final_k)]['hit']:.0f}",
            flush=True,
        )

    retrieval_records = [r for r in records if r["relevant_urls"]]
    by_type: dict[str, list[dict]] = defaultdict(list)
    for record in retrieval_records:
        by_type[str(record["question_type"] or "unknown")].append(record)

    summary = {
        "stage": "v2",
        "mode": "hybrid",
        "dataset": str(args.dataset),
        "cases": len(records),
        "retrieval_cases": len(retrieval_records),
        "elapsed_seconds": round(time.time() - started, 1),
        "settings": {
            "candidate_k": args.candidate_k,
            "coarse_k": args.coarse_k,
            "final_k": final_k,
            "cutoffs": args.k,
        },
        "route_accuracy": None,
        "route_counts": {"hybrid": len(records)},
        "metrics": {str(k): mean_metrics(retrieval_records, k) for k in args.k},
        "by_question_type": {
            name: {"cases": len(items), **mean_metrics(items, final_k)}
            for name, items in sorted(by_type.items())
        },
    }
    payload = {"summary": summary, "cases": records}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"report: {args.report}")


if __name__ == "__main__":
    main()
