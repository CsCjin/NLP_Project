"""Local persistent entity vector store for GraphRAG query linking.

The main document vector store already uses a persistent Chroma directory.
This module mirrors that design for entity descriptions so entity linking can
survive process restarts without re-embedding the whole graph.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from my_rag.graphrag.schema import EntityRecord

ENTITY_COLLECTION_NAME = "graphrag_entities"
DEFAULT_BATCH_SIZE = 512


def entity_text(entity: EntityRecord) -> str:
    parts = [
        entity.name,
        f"type: {entity.entity_type}",
        f"platforms: {', '.join(entity.platforms)}",
    ]
    if entity.aliases:
        parts.append("aliases: " + ", ".join(entity.aliases))
    if entity.description:
        parts.append(entity.description)
    return "\n".join(parts)


def build_entity_vector_store(
    entities: list[EntityRecord],
    embeddings: Embeddings,
    persist_directory: Path,
    max_entities: int = 20_000,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> Chroma:
    persist_directory.mkdir(parents=True, exist_ok=True)
    selected = sorted(
        entities,
        key=lambda entity: entity.mention_count,
        reverse=True,
    )[:max_entities]
    store = Chroma(
        collection_name=ENTITY_COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(persist_directory),
    )
    store.reset_collection()
    for start in range(0, len(selected), batch_size):
        batch = selected[start : start + batch_size]
        documents = [
            Document(
                page_content=entity_text(entity),
                metadata={
                    "entity_id": entity.entity_id,
                    "name": entity.name,
                    "type": entity.entity_type,
                    "platforms": ",".join(entity.platforms),
                    "mention_count": entity.mention_count,
                },
            )
            for entity in batch
        ]
        store.add_documents(documents)
    manifest = {
        "collection": ENTITY_COLLECTION_NAME,
        "entity_count": len(selected),
        "persist_directory": str(persist_directory),
    }
    (persist_directory / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return store


class EntityVectorIndex:
    """Thin query wrapper around a persistent Chroma entity collection."""

    def __init__(self, store: Chroma) -> None:
        self.store = store

    @classmethod
    def load(
        cls,
        persist_directory: Path,
        embeddings: Embeddings,
    ) -> "EntityVectorIndex | None":
        if not persist_directory.exists():
            return None
        try:
            store = Chroma(
                collection_name=ENTITY_COLLECTION_NAME,
                embedding_function=embeddings,
                persist_directory=str(persist_directory),
            )
            if store._collection.count() == 0:
                return None
            return cls(store)
        except Exception:
            return None

    def count(self) -> int:
        return int(self.store._collection.count())

    def search(
        self,
        query: str,
        k: int = 20,
    ) -> list[tuple[str, float]]:
        if not query.strip():
            return []
        results = self.store.similarity_search_with_score(query, k=k)
        hits: list[tuple[str, float]] = []
        for document, distance in results:
            entity_id = document.metadata.get("entity_id")
            if not entity_id:
                continue
            # Chroma returns a distance (smaller is better). Convert to a
            # bounded similarity score.
            score = 1.0 / (1.0 + max(float(distance), 0.0))
            hits.append((str(entity_id), score))
        return hits
