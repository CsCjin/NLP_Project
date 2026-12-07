"""Query-time entity linking for GraphRAG local search."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from langchain_core.documents import Document
from langchain_core.language_models import BaseLanguageModel

from my_rag.core.chunk_catalog import BM25Index
from my_rag.graphrag.entity_vector_store import (
    EntityVectorIndex,
    entity_text,
)
from my_rag.graphrag.extractor import parse_json_object
from my_rag.graphrag.prompts import (
    QUERY_ANALYSIS_SYSTEM_PROMPT,
    QUERY_ANALYSIS_USER_TEMPLATE,
)
from my_rag.graphrag.schema import (
    EntityRecord,
    is_noise_entity_name,
    normalize_name,
)
from my_rag.graphrag.graph_store import SemanticGraph

CHINESE_PATTERN = re.compile(r"[\u4e00-\u9fff]")


def has_chinese(text: str) -> bool:
    return bool(CHINESE_PATTERN.search(text or ""))


def _response_text(response: Any) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            item if isinstance(item, str) else str(item.get("text") or "")
            for item in content
        )
    return str(content)


def _normalise_scores(scores: list[float]) -> list[float]:
    if not scores:
        return []
    low = min(scores)
    high = max(scores)
    if high - low < 1e-12:
        return [1.0] * len(scores)
    return [(score - low) / (high - low) for score in scores]


@dataclass
class QueryAnalysis:
    original: str
    english_query: str
    entity_names: list[str]
    used_llm: bool = False


@dataclass
class EntitySeed:
    entity_id: str
    name: str
    score: float
    platforms: list[str]


class QueryAnalyzer:
    """Translate Chinese questions and extract explicit entity names.

    English questions skip the LLM call and go straight to exact/BM25/vector
    matching. This keeps the common path cheap.
    """

    def __init__(
        self,
        llm: BaseLanguageModel | None = None,
        enabled: bool = True,
    ) -> None:
        self.llm = llm
        self.enabled = enabled
        self.cache: dict[str, QueryAnalysis] = {}

    def _get_llm(self) -> BaseLanguageModel | None:
        if not self.enabled:
            return None
        if self.llm is None:
            try:
                from my_rag.model.llm import get_llm

                self.llm = get_llm()
            except Exception:
                self.enabled = False
                return None
        return self.llm

    def analyze(self, question: str) -> QueryAnalysis:
        cached = self.cache.get(question)
        if cached is not None:
            return cached
        if not has_chinese(question):
            analysis = QueryAnalysis(
                original=question,
                english_query=question,
                entity_names=[],
                used_llm=False,
            )
            self.cache[question] = analysis
            return analysis

        llm = self._get_llm()
        if llm is None:
            analysis = QueryAnalysis(
                original=question,
                english_query=question,
                entity_names=[],
                used_llm=False,
            )
            self.cache[question] = analysis
            return analysis

        prompt = QUERY_ANALYSIS_USER_TEMPLATE.format(question=question)
        try:
            response = llm.invoke(
                [
                    ("system", QUERY_ANALYSIS_SYSTEM_PROMPT),
                    ("human", prompt),
                ]
            )
            payload = parse_json_object(_response_text(response))
            english_query = str(
                payload.get("english_query") or question
            ).strip()
            entity_names = [
                str(value).strip()
                for value in (payload.get("entities") or [])
                if str(value).strip()
            ][:8]
            analysis = QueryAnalysis(
                original=question,
                english_query=english_query or question,
                entity_names=entity_names,
                used_llm=True,
            )
        except Exception:
            analysis = QueryAnalysis(
                original=question,
                english_query=question,
                entity_names=[],
                used_llm=False,
            )
        self.cache[question] = analysis
        return analysis


class EntityLinker:
    """Link a natural-language query to canonical graph entities."""

    def __init__(
        self,
        graph: SemanticGraph,
        vector_index: EntityVectorIndex | None = None,
        llm: BaseLanguageModel | None = None,
        max_seeds: int = 5,
        use_llm_analysis: bool = True,
    ) -> None:
        self.graph = graph
        self.vector_index = vector_index
        self.max_seeds = max(1, max_seeds)
        self.analyzer = QueryAnalyzer(
            llm=llm,
            enabled=use_llm_analysis,
        )
        self.entity_docs = [
            Document(
                page_content=entity_text(entity),
                metadata={"entity_id": entity.entity_id},
            )
            for entity in graph.entities
        ]
        self.bm25 = (
            BM25Index(self.entity_docs) if self.entity_docs else None
        )
        self.by_id = {entity.entity_id: entity for entity in graph.entities}

    def _exact_matches(self, query: str) -> dict[str, float]:
        normalized_query = normalize_name(query)
        tokens = set(
            re.findall(r"[a-z0-9_./\-]+", normalized_query)
        )
        scores: dict[str, float] = {}
        for entity in self.graph.entities:
            if is_noise_entity_name(entity.name):
                continue
            names = [entity.name, *entity.aliases]
            for name in names:
                key = normalize_name(name)
                if not key:
                    continue
                matched = False
                if " " in key:
                    matched = bool(
                        re.search(
                            rf"(?<![\w]){re.escape(key)}(?![\w])",
                            normalized_query,
                        )
                    )
                else:
                    matched = key in tokens
                if matched:
                    scores[entity.entity_id] = max(
                        scores.get(entity.entity_id, 0.0), 1.0
                    )
                    break
        return scores

    def link(self, query: str) -> list[EntitySeed]:
        if not self.graph.entities:
            return []
        exact_scores = self._exact_matches(query)
        if len(exact_scores) >= 2:
            # The query already names several concrete entities. Avoid an
            # extra LLM call and use the entity names themselves as the
            # English retrieval query for BM25/vector lookup.
            names = [
                self.by_id[entity_id].name
                for entity_id in exact_scores
                if entity_id in self.by_id
            ]
            analysis = QueryAnalysis(
                original=query,
                english_query=query + " " + " ".join(names),
                entity_names=[],
                used_llm=False,
            )
        else:
            analysis = self.analyzer.analyze(query)
        scores: dict[str, float] = dict(exact_scores)
        # Also try names returned by the query analyser directly.
        for name in analysis.entity_names:
            if is_noise_entity_name(name):
                continue
            entity_id = self.graph.find_entity_id(name)
            if entity_id:
                scores[entity_id] = max(scores.get(entity_id, 0.0), 1.0)

        bm25_scores: dict[str, float] = {}
        if self.bm25 is not None:
            results = self.bm25.search(
                analysis.english_query,
                k=min(30, len(self.entity_docs)),
            )
            normalized = _normalise_scores([score for _, score in results])
            for (index, _), norm in zip(results, normalized):
                entity_id = self.entity_docs[index].metadata["entity_id"]
                bm25_scores[entity_id] = max(
                    bm25_scores.get(entity_id, 0.0), norm
                )

        vector_scores: dict[str, float] = {}
        if self.vector_index is not None:
            for entity_id, score in self.vector_index.search(
                analysis.english_query, k=30
            ):
                vector_scores[entity_id] = max(
                    vector_scores.get(entity_id, 0.0), score
                )

        candidates = set(scores) | set(bm25_scores) | set(vector_scores)
        combined: list[EntitySeed] = []
        for entity_id in candidates:
            entity = self.by_id.get(entity_id)
            if entity is None:
                continue
            if is_noise_entity_name(entity.name):
                continue
            score = scores.get(entity_id, 0.0)
            channels = 0
            if entity_id in scores:
                channels += 1
            if entity_id in bm25_scores:
                score = max(score, 0.65 * bm25_scores[entity_id])
                channels += 1
            if entity_id in vector_scores:
                score = max(score, 0.9 * vector_scores[entity_id])
                channels += 1
            score = min(1.0, score + 0.05 * max(0, channels - 1))
            if score < 0.2:
                continue
            combined.append(
                EntitySeed(
                    entity_id=entity.entity_id,
                    name=entity.name,
                    score=score,
                    platforms=entity.platforms,
                )
            )
        combined.sort(key=lambda seed: seed.score, reverse=True)
        return combined[: self.max_seeds]

    def expand_query(
        self,
        question: str,
        seeds: list[EntitySeed] | None = None,
    ) -> str:
        seeds = seeds if seeds is not None else self.link(question)
        terms = [question]
        for seed in seeds[:5]:
            terms.append(seed.name)
            entity = self.by_id.get(seed.entity_id)
            if entity is not None:
                terms.extend(entity.aliases[:2])
        seen: set[str] = set()
        unique: list[str] = []
        for term in terms:
            value = term.strip()
            key = normalize_name(value)
            if not value or key in seen:
                continue
            seen.add(key)
            unique.append(value)
        return " ".join(unique)
