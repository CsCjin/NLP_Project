"""Factory helpers for loading the persisted GraphRAG retriever."""

from __future__ import annotations

from pathlib import Path

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseLanguageModel

from my_rag.config import GRAPHRAG_DIR
from my_rag.core.chunk_catalog import ChunkCatalog
from my_rag.graphrag.entity_vector_store import EntityVectorIndex
from my_rag.graphrag.graph_store import (
    ENTITY_VECTOR_DIR,
    MANIFEST_FILENAME,
    SemanticGraph,
)
from my_rag.graphrag.linker import EntityLinker
from my_rag.graphrag.local_search import GraphLocalRetriever


def graphrag_available(output_dir: Path = GRAPHRAG_DIR) -> bool:
    return (
        (output_dir / MANIFEST_FILENAME).exists()
        and (output_dir / "sections.jsonl").exists()
        and (output_dir / "entities.jsonl").exists()
    )


def build_graph_retriever(
    catalog: ChunkCatalog,
    output_dir: Path = GRAPHRAG_DIR,
    embeddings: Embeddings | None = None,
    llm: BaseLanguageModel | None = None,
    use_llm_analysis: bool = True,
    max_hops: int = 2,
    max_sections: int = 12,
    max_chars: int = 3000,
) -> GraphLocalRetriever:
    if not graphrag_available(output_dir):
        raise FileNotFoundError(
            f"GraphRAG artifacts not found in {output_dir}. "
            "Run scripts/build_graph_index.py first."
        )
    graph = SemanticGraph.load(output_dir)
    vector_index = None
    if embeddings is not None:
        vector_index = EntityVectorIndex.load(
            output_dir / ENTITY_VECTOR_DIR,
            embeddings,
        )
    linker = EntityLinker(
        graph,
        vector_index=vector_index,
        llm=llm,
        use_llm_analysis=use_llm_analysis,
    )
    return GraphLocalRetriever(
        graph=graph,
        catalog=catalog,
        linker=linker,
        max_hops=max_hops,
        max_sections=max_sections,
        max_chars=max_chars,
    )
