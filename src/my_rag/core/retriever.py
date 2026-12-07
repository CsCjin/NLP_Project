"""Dense retrieval with reranking and sibling expansion."""

from __future__ import annotations

from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document

from my_rag.core.chunk_catalog import ChunkCatalog, content_hash
from my_rag.model.reranker import build_reranker

DEFAULT_CANDIDATE_K = 50
DEFAULT_COARSE_K = 20
DEFAULT_FINAL_K = 5


def _document_key(document: Document) -> tuple[str, str]:
    doc_id = (
        document.metadata.get("doc_id")
        or document.metadata.get("url")
        or document.metadata.get("source")
    )
    digest = (
        document.metadata.get("content_hash")
        or content_hash(document.page_content)
    )
    return str(doc_id), str(digest)


def retrieve_documents(
    vector_store: Chroma,
    query: str,
    k: int = 4,
    metadata_filter: dict[str, Any] | None = None,
) -> list[Document]:
    return vector_store.similarity_search(
        query,
        k=k,
        filter=metadata_filter,
    )


def retrieve_documents_with_rerank(
    vector_store: Chroma,
    catalog: ChunkCatalog,
    query: str,
    k: int = 4,
    candidate_k: int = DEFAULT_CANDIDATE_K,
    coarse_k: int = DEFAULT_COARSE_K,
    metadata_filter: dict[str, Any] | None = None,
    doc_type_penalties: dict[str, float] | None = None,
    expand_siblings: bool = True,
    sibling_window: int = 2,
    max_chars: int = 3000,
) -> list[Document]:
    """Dense candidates → coarse rerank → sibling merge → final rerank."""
    raw = vector_store.similarity_search(
        query,
        k=candidate_k,
        filter=metadata_filter,
    )
    candidates = [catalog.enrich(document) for document in raw]
    if not candidates:
        return []

    coarse_documents = list(
        build_reranker(
            top_n=min(coarse_k, len(candidates)),
            penalties=doc_type_penalties,
        ).compress_documents(candidates, query)
    )
    if not coarse_documents:
        return []

    expanded_documents: list[Document] = []
    if expand_siblings:
        expanded_documents = catalog.expand_siblings(
            coarse_documents,
            max_chars=max_chars,
            window=sibling_window,
        )

    rerank_pool: list[Document] = []
    seen: set[tuple[str, str]] = set()
    for document in [*coarse_documents, *expanded_documents]:
        key = _document_key(document)
        if key in seen:
            continue
        seen.add(key)
        rerank_pool.append(document)

    reranked = list(
        build_reranker(
            top_n=max(k * 3, 15),
            penalties=doc_type_penalties,
        ).compress_documents(rerank_pool, query)
    )

    selected: list[Document] = []
    seen_urls: set[str] = set()
    for document in reranked:
        url = (
            document.metadata.get("url")
            or document.metadata.get("doc_id")
            or document.metadata.get("source")
        )
        key = str(url)
        if key in seen_urls:
            continue
        seen_urls.add(key)
        selected.append(document)
        if len(selected) >= k:
            break

    if len(selected) < k:
        selected_ids = {id(document) for document in selected}
        for document in reranked:
            if id(document) in selected_ids:
                continue
            selected.append(document)
            if len(selected) >= k:
                break
    return selected[:k]
