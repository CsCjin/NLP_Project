"""Graph local search: entity seeds -> graph neighbourhood -> sections."""

from __future__ import annotations

import math
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from langchain_core.documents import Document

from my_rag.core.chunk_catalog import ChunkCatalog
from my_rag.graphrag.graph_store import SemanticGraph
from my_rag.graphrag.linker import EntityLinker, EntitySeed, has_chinese
from my_rag.graphrag.schema import (
    RELATION_WEIGHTS,
    content_hash,
    normalize_name,
)
from my_rag.graphrag.sections import SectionIndex


@dataclass
class GraphRetrievalStats:
    seeds: int = 0
    visited_entities: int = 0
    candidate_sections: int = 0
    selected_sections: int = 0
    elapsed_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "seeds": self.seeds,
            "visited_entities": self.visited_entities,
            "candidate_sections": self.candidate_sections,
            "selected_sections": self.selected_sections,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
        }


@dataclass
class GraphRetrievalResult:
    documents: list[Document] = field(default_factory=list)
    seeds: list[EntitySeed] = field(default_factory=list)
    expanded_query: str = ""
    stats: GraphRetrievalStats = field(default_factory=GraphRetrievalStats)


class GraphLocalRetriever:
    """Retrieve section candidates by expanding query-linked entities."""

    def __init__(
        self,
        graph: SemanticGraph,
        catalog: ChunkCatalog,
        linker: EntityLinker | None = None,
        max_hops: int = 2,
        max_sections: int = 12,
        max_chars: int = 3000,
        decay: float = 0.65,
        max_neighbors: int = 30,
    ) -> None:
        self.graph = graph
        self.catalog = catalog
        self.section_index: SectionIndex = graph.section_index
        self.linker = linker or EntityLinker(graph)
        self.max_hops = max(0, max_hops)
        self.max_sections = max(1, max_sections)
        self.max_chars = max(200, max_chars)
        self.decay = min(max(decay, 0.1), 0.95)
        self.max_neighbors = max(1, max_neighbors)

    def _metadata_matches(
        self,
        metadata: dict[str, Any],
        metadata_filter: dict[str, Any] | None,
    ) -> bool:
        return ChunkCatalog._matches(metadata, metadata_filter)

    @staticmethod
    def _document_section_id(document: Document) -> str:
        metadata = document.metadata
        if metadata.get("section_id"):
            return str(metadata["section_id"])
        doc_id = str(
            metadata.get("doc_id")
            or metadata.get("url")
            or metadata.get("source")
            or ""
        )
        parent_id = str(metadata.get("parent_id") or doc_id)
        section_index = int(metadata.get("section_index", 0) or 0)
        return f"{doc_id}::{parent_id}::{section_index}"

    def _entity_weights(self, query: str) -> dict[str, float]:
        seeds = self.linker.link(query)
        weights: dict[str, float] = {}
        for seed in seeds:
            weights[seed.entity_id] = max(
                weights.get(seed.entity_id, 0.0), seed.score
            )
            degree = max(self.graph.entity_degree(seed.entity_id), 1)
            hub_penalty = 1.0 / (1.0 + math.log1p(degree))
            for neighbor_id, relation_type, relation_weight in (
                self.graph.entity_adjacency.get(seed.entity_id, [])[
                    : self.max_neighbors
                ]
            ):
                relation_strength = RELATION_WEIGHTS.get(
                    relation_type, 0.35
                )
                neighbor_score = (
                    seed.score
                    * 0.55
                    * relation_strength
                    * hub_penalty
                    * min(1.0, 0.5 + relation_weight / 10.0)
                )
                weights[neighbor_id] = max(
                    weights.get(neighbor_id, 0.0), neighbor_score
                )
        return weights

    def annotate_documents(
        self,
        documents: list[Document],
        query: str,
    ) -> list[Document]:
        """Attach a normalised graph entity-support score to documents."""
        if not documents:
            return []
        weights = self._entity_weights(query)
        if not weights:
            return documents
        seeds = self.linker.link(query)
        explicit_javascript = bool(
            re.search(r"javascript|typescript|\bjs\b", query, re.IGNORECASE)
        )
        prefer_python = has_chinese(query) and not explicit_javascript
        scored: list[tuple[Document, float, int]] = []
        for document in documents:
            section_id = self._document_section_id(document)
            entities = self.graph.section_entities.get(section_id, ())
            support = sum(weights.get(entity_id, 0.0) for entity_id in entities)

            # A page title is a strong signal for cross-page questions.
            # Strip the shared "Docs by LangChain" suffix to avoid matching
            # every page.
            title = str(document.metadata.get("title") or "")
            title = re.sub(
                r"\s*-\s*Docs by LangChain\s*$",
                "",
                title,
                flags=re.IGNORECASE,
            )
            title_key = normalize_name(title)
            if title_key:
                for seed in seeds:
                    entity_key = normalize_name(seed.name)
                    if len(entity_key) < 3:
                        continue
                    if re.search(
                        rf"(?<![\w]){re.escape(entity_key)}(?![\w])",
                        title_key,
                    ):
                        support += seed.score * min(
                            1.0, 0.5 + len(entity_key) / 20.0
                        )

            platform = str(document.metadata.get("platform") or "")
            if prefer_python:
                if platform == "python":
                    support += 0.12
                elif platform == "javascript":
                    support -= 0.08

            scored.append((document, support, len(entities)))
        maximum = max((item[1] for item in scored), default=0.0)
        if maximum <= 0:
            return documents
        annotated: list[Document] = []
        for document, support, entity_count in scored:
            metadata = {
                **document.metadata,
                "graph_boost": round(support / maximum, 6),
                "graph_support_entities": entity_count,
            }
            annotated.append(
                Document(
                    page_content=document.page_content,
                    metadata=metadata,
                )
            )
        return annotated

    def select_documents(
        self,
        documents: list[Document],
        query: str,
        k: int = 20,
    ) -> list[Document]:
        """Select hybrid candidates that are strongly supported by the graph."""
        annotated = self.annotate_documents(documents, query)
        ranked = sorted(
            enumerate(annotated),
            key=lambda item: (
                float(item[1].metadata.get("graph_boost", 0.0) or 0.0),
                -item[0],
            ),
            reverse=True,
        )
        selected: list[Document] = []
        for _, document in ranked:
            if float(document.metadata.get("graph_boost", 0.0) or 0.0) <= 0:
                continue
            metadata = {
                **document.metadata,
                "graph_selected": True,
            }
            selected.append(
                Document(
                    page_content=document.page_content,
                    metadata=metadata,
                )
            )
            if len(selected) >= k:
                break
        return selected

    def retrieve(
        self,
        query: str,
        k: int | None = None,
        metadata_filter: dict[str, Any] | None = None,
    ) -> GraphRetrievalResult:
        started = time.time()
        seeds = self.linker.link(query)
        result = GraphRetrievalResult(
            seeds=seeds,
            expanded_query=self.linker.expand_query(query, seeds),
            stats=GraphRetrievalStats(seeds=len(seeds)),
        )
        if not seeds:
            result.stats.elapsed_seconds = time.time() - started
            return result

        # Best path score per entity. BFS is deliberately bounded: relation
        # hubs such as LangChain should not drag the whole graph into context.
        best: dict[str, float] = {}
        queue: list[tuple[str, float, int]] = []
        for seed in seeds:
            best[seed.entity_id] = max(
                best.get(seed.entity_id, 0.0), seed.score
            )
            queue.append((seed.entity_id, seed.score, 0))

        visited_sections: dict[str, float] = defaultdict(float)
        support: dict[str, int] = defaultdict(int)
        visited_count = 0
        max_visited = 2000

        while queue and visited_count < max_visited:
            entity_id, score, hop = queue.pop(0)
            visited_count += 1
            if score < best.get(entity_id, 0.0) - 1e-9:
                continue
            sections = self.graph.entity_sections.get(entity_id, ())
            # A hub entity such as LangChain is mentioned in thousands of
            # sections. Down-weight its sections so specific seed entities
            # (create_agent, checkpointer, ...) determine the ranking.
            specificity = 1.0 / (1.0 + math.log1p(len(sections)))
            for section_id, mention_weight in sections:
                metadata = self.section_index.section_metadata(section_id)
                if not self._metadata_matches(metadata, metadata_filter):
                    continue
                visited_sections[section_id] += (
                    score * mention_weight * specificity
                )
                support[section_id] += 1

            if hop >= self.max_hops:
                continue
            degree = max(self.graph.entity_degree(entity_id), 1)
            hub_penalty = 1.0 / (1.0 + math.log1p(degree))
            neighbors = self.graph.entity_adjacency.get(entity_id, [])
            for neighbor_id, relation_type, relation_weight in neighbors[
                : self.max_neighbors
            ]:
                relation_strength = RELATION_WEIGHTS.get(
                    relation_type, 0.35
                )
                next_score = (
                    score
                    * self.decay
                    * relation_strength
                    * hub_penalty
                    * min(1.0, 0.5 + relation_weight / 10.0)
                )
                if next_score <= best.get(neighbor_id, 0.0) + 1e-9:
                    continue
                best[neighbor_id] = next_score
                queue.append((neighbor_id, next_score, hop + 1))

        if not visited_sections:
            result.stats.visited_entities = visited_count
            result.stats.elapsed_seconds = time.time() - started
            return result

        limit = min(k or self.max_sections, self.max_sections)
        ordered = sorted(
            visited_sections.items(),
            key=lambda item: item[1],
            reverse=True,
        )

        documents: list[Document] = []
        seen_units: set[str] = set()
        for section_id, score in ordered:
            unit = self.section_index.unit_for_section(section_id)
            if unit is None or unit.unit_id in seen_units:
                continue
            metadata = dict(
                self.section_index.section_metadata(section_id)
            )
            if not self._metadata_matches(metadata, metadata_filter):
                continue
            seen_units.add(unit.unit_id)
            seed_names = ", ".join(seed.name for seed in seeds[:5])
            metadata.update(
                {
                    "doc_id": metadata.get("doc_id")
                    or unit.metadata.get("doc_id"),
                    "parent_id": metadata.get("parent_id")
                    or unit.metadata.get("parent_id"),
                    "section_index": metadata.get("section_index"),
                    "content_hash": content_hash(unit.text),
                    "graph_section": True,
                    "graph_candidate": True,
                    "graph_score": round(score, 6),
                    "graph_seeds": seed_names,
                    "graph_support": support[section_id],
                }
            )
            documents.append(
                Document(
                    page_content=unit.text[: self.max_chars],
                    metadata=metadata,
                )
            )
            if len(documents) >= limit:
                break

        result.documents = documents
        result.stats.visited_entities = visited_count
        result.stats.candidate_sections = len(visited_sections)
        result.stats.selected_sections = len(documents)
        result.stats.elapsed_seconds = time.time() - started
        return result
