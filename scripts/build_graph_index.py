"""Build the lightweight GraphRAG entity graph and local vector index.

Examples:
    # No-LLM bootstrap (fast, no API cost)
    python scripts/build_graph_index.py --mode heuristic

    # LLM extraction on a small pilot
    python scripts/build_graph_index.py --mode llm --limit-sections 20 --workers 4

    # Full LLM extraction (resumable)
    python scripts/build_graph_index.py --mode llm --workers 4
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

from my_rag.config import GRAPHRAG_DIR, PROJECT_ROOT
from my_rag.core.chunk_catalog import (
    _source_fingerprint,
    build_chunk_catalog,
)
from my_rag.graphrag.entity_vector_store import (
    build_entity_vector_store,
)
from my_rag.graphrag.extractor import make_extractor
from my_rag.graphrag.graph_store import (
    ENTITY_VECTOR_DIR,
    MANIFEST_FILENAME,
    build_semantic_graph,
)
from my_rag.graphrag.resolver import EntityResolver
from my_rag.graphrag.sections import SectionIndex, build_section_units


def sample_units(units: list[Any], limit: int, seed: int) -> list[Any]:
    if limit <= 0 or limit >= len(units):
        return units
    indices = list(range(len(units)))
    random.Random(seed).shuffle(indices)
    selected = sorted(indices[:limit])
    return [units[index] for index in selected]


def update_manifest(
    output_dir: Path,
    updates: dict[str, Any],
) -> None:
    path = output_dir / MANIFEST_FILENAME
    manifest: dict[str, Any] = {}
    if path.exists():
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            manifest = {}
    manifest.update(updates)
    path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def estimate_llm_cost(units: list[Any]) -> dict[str, Any]:
    total_chars = sum(len(unit.text) for unit in units)
    # Rough English token estimate: ~4 chars/token; add prompt overhead.
    input_tokens = int(total_chars / 4) + 700 * len(units)
    output_tokens = 350 * len(units)
    return {
        "sections": len(units),
        "chars": total_chars,
        "estimated_input_tokens": input_tokens,
        "estimated_output_tokens": output_tokens,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the lightweight GraphRAG entity graph"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=GRAPHRAG_DIR,
    )
    parser.add_argument(
        "--mode",
        choices=("heuristic", "llm"),
        default="heuristic",
        help=(
            "heuristic: no API cost, headings/code identifiers only; "
            "llm: DeepSeek entity/relation extraction"
        ),
    )
    parser.add_argument(
        "--limit-sections",
        type=int,
        default=0,
        help="Sample N sections; 0 means all",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--no-vector",
        action="store_true",
        help="Skip building the local entity Chroma index",
    )
    parser.add_argument(
        "--max-vector-entities",
        type=int,
        default=20_000,
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print section/cost estimates without extraction",
    )
    args = parser.parse_args()

    started = time.time()
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading chunk catalog...", flush=True)
    catalog = build_chunk_catalog()
    print(f"Catalog chunks: {len(catalog.documents)}", flush=True)

    print("Building section units...", flush=True)
    units = build_section_units(catalog.documents)
    section_index = SectionIndex(units=units)
    selected = sample_units(units, args.limit_sections, args.seed)
    stats = section_index.stats()
    print(
        "Section units: "
        f"{stats['units']} unique / {stats['physical_sections']} physical "
        f"({stats['deduplicated_sections']} duplicates); "
        f"selected={len(selected)}",
        flush=True,
    )
    section_index.save(output_dir / "sections.jsonl")

    estimate = estimate_llm_cost(selected)
    print(
        "Estimated LLM size: "
        f"{estimate['estimated_input_tokens']:,} input tokens, "
        f"{estimate['estimated_output_tokens']:,} output tokens",
        flush=True,
    )
    if args.dry_run:
        print(
            f"Dry run complete in {time.time() - started:.1f}s; "
            f"no extraction performed.",
            flush=True,
        )
        return

    extraction_path = output_dir / f"extractions_{args.mode}.jsonl"
    llm = None
    if args.mode == "llm":
        from my_rag.model.llm import get_llm

        llm = get_llm()
        if args.limit_sections <= 0:
            print(
                "WARNING: full LLM extraction can be expensive. "
                "The run is resumable via extractions_llm.jsonl.",
                flush=True,
            )
    extractor = make_extractor(
        mode=args.mode,
        extraction_path=extraction_path,
        llm=llm,
        workers=args.workers,
        resume=args.resume,
    )
    extraction = extractor.extract(selected)

    print("Resolving entities and relations...", flush=True)
    resolution = EntityResolver().resolve(
        extraction.entities,
        extraction.relations,
        section_index=section_index,
    )
    print(
        f"Entities: {resolution.stats.entities} "
        f"(merged {resolution.stats.merged_entities}); "
        f"relations: {resolution.stats.relations} "
        f"(unresolved {resolution.stats.unresolved_relations})",
        flush=True,
    )

    print("Building semantic graph...", flush=True)
    graph = build_semantic_graph(
        resolution.entities,
        resolution.relations,
        section_index,
    )
    manifest = graph.save(
        output_dir,
        extra_manifest={
            "extraction_mode": args.mode,
            "section_limit": args.limit_sections or None,
            "partial_graph": bool(args.limit_sections),
            "source_fingerprint": _source_fingerprint(),
            "extraction_stats": extraction.stats.to_dict(),
            "resolution_stats": resolution.stats.to_dict(),
            "section_stats": stats,
            "estimated_llm": estimate,
            "build_elapsed_seconds": round(time.time() - started, 2),
        },
    )
    print(
        f"Graph saved: {output_dir} "
        f"(nodes={manifest['nodes']}, edges={manifest['edges']})",
        flush=True,
    )

    if not args.no_vector:
        print("Building local entity vector store...", flush=True)
        try:
            from my_rag.model.embedding import get_embedding_model

            embeddings = get_embedding_model()
            store = build_entity_vector_store(
                resolution.entities,
                embeddings,
                output_dir / ENTITY_VECTOR_DIR,
                max_entities=args.max_vector_entities,
            )
            count = int(store._collection.count())
            update_manifest(
                output_dir,
                {
                    "entity_vector_count": count,
                    "entity_vector_store": str(
                        output_dir / ENTITY_VECTOR_DIR
                    ),
                    "embedding_model": "IEITYuan/Yuan-embedding-2.0-en",
                },
            )
            print(
                f"Entity vector store saved: {count} entities",
                flush=True,
            )
            del store
        except Exception as exc:
            print(
                f"WARNING: entity vector store was not built: {exc}",
                flush=True,
            )
            update_manifest(
                output_dir,
                {
                    "entity_vector_count": 0,
                    "entity_vector_error": str(exc),
                },
            )

    print(
        f"Done in {time.time() - started:.1f}s. "
        f"Artifacts: {output_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
