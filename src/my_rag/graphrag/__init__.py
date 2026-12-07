"""Lightweight GraphRAG: entity graph, local search and persistence.

The package intentionally keeps the implementation small and deterministic:

- ``sections.py`` builds section-level extraction units from the existing
  chunk metadata;
- ``extractor.py`` supports LLM extraction and a no-LLM heuristic bootstrap;
- ``resolver.py`` normalises and merges entity mentions;
- ``graph_store.py`` persists the semantic graph and its section index;
- ``entity_vector_store.py`` persists entity embeddings in a local Chroma
  collection for query-time entity linking;
- ``linker.py`` and ``local_search.py`` implement graph-based retrieval.
"""

from my_rag.graphrag.schema import (
    ENTITY_TYPES,
    RELATION_TYPES,
    EntityMention,
    RelationMention,
    SectionUnit,
)

__all__ = [
    "ENTITY_TYPES",
    "RELATION_TYPES",
    "EntityMention",
    "RelationMention",
    "SectionUnit",
]
