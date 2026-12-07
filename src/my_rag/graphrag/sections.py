"""Build section-level extraction units from the existing chunk metadata."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from langchain_core.documents import Document

from my_rag.graphrag.schema import (
    SectionUnit,
    content_hash,
    section_id as make_section_id,
)

LINK_PATTERN = re.compile(r"\]\([^)]+\)")
MIN_SECTION_CHARS = 40
MAX_SECTION_CHARS = 4000


def _json_safe(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    return str(value)


def _is_navigation(text: str) -> bool:
    links = len(LINK_PATTERN.findall(text))
    if links == 0:
        return False
    visible = LINK_PATTERN.sub("", text)
    words = len(re.findall(r"\w+", visible))
    return links >= 3 and words <= links * 8


def _section_key(document: Document) -> tuple[str, str, int]:
    metadata = document.metadata
    doc_id = str(
        metadata.get("doc_id")
        or metadata.get("url")
        or metadata.get("source")
        or ""
    )
    parent_id = str(metadata.get("parent_id") or doc_id)
    section_index = int(metadata.get("section_index", 0) or 0)
    return doc_id, parent_id, section_index


def _section_text(documents: list[Document], max_chars: int) -> tuple[str, list[str]]:
    ordered = sorted(
        documents,
        key=lambda document: int(document.metadata.get("chunk_index", 0) or 0),
    )
    seen: set[str] = set()
    parts: list[str] = []
    chunk_hashes: list[str] = []
    for document in ordered:
        digest = str(
            document.metadata.get("content_hash")
            or content_hash(document.page_content)
        )
        if digest in seen:
            continue
        seen.add(digest)
        text = document.page_content.strip()
        if not text:
            continue
        parts.append(text)
        chunk_hashes.append(digest)
    return "\n\n".join(parts)[:max_chars], chunk_hashes


def build_section_units(
    documents: Iterable[Document],
    max_chars: int = MAX_SECTION_CHARS,
    min_chars: int = MIN_SECTION_CHARS,
) -> list[SectionUnit]:
    """Group chunks into deduplicated section units.

    The section key is ``(doc_id, parent_id, section_index)``, which matches
    the metadata already produced by ``ingestion/splitter.py`` and used by
    ``core/document_graph.py``.
    """
    grouped: dict[tuple[str, str, int], list[Document]] = defaultdict(list)
    for document in documents:
        grouped[_section_key(document)].append(document)

    # First merge chunks within a physical section.
    physical: list[tuple[str, str, dict[str, Any], str, list[str]]] = []
    for (doc_id, parent_id, section_index), documents_in_section in grouped.items():
        text, chunk_hashes = _section_text(documents_in_section, max_chars)
        if len(text) < min_chars or _is_navigation(text):
            continue
        metadata = _json_safe(dict(documents_in_section[0].metadata))
        metadata["doc_id"] = doc_id
        metadata["parent_id"] = parent_id
        metadata["section_index"] = section_index
        metadata["section_id"] = make_section_id(
            doc_id, parent_id, section_index
        )
        physical.append(
            (
                str(metadata["section_id"]),
                text,
                metadata,
                content_hash(text),
                chunk_hashes,
            )
        )

    # Then merge identical text across Python/JavaScript twin sections.
    units_by_hash: dict[str, SectionUnit] = {}
    for physical_id, text, metadata, digest, chunk_hashes in physical:
        unit = units_by_hash.get(digest)
        if unit is None:
            units_by_hash[digest] = SectionUnit(
                unit_id=digest,
                text=text,
                section_ids=[physical_id],
                primary_section_id=physical_id,
                metadata=dict(metadata),
                section_metadata={physical_id: dict(metadata)},
                chunk_hashes=list(chunk_hashes),
            )
            continue
        unit.section_ids.append(physical_id)
        unit.section_metadata[physical_id] = dict(metadata)
        for value in chunk_hashes:
            if value not in unit.chunk_hashes:
                unit.chunk_hashes.append(value)

    units = sorted(
        units_by_hash.values(),
        key=lambda unit: (
            str(unit.metadata.get("doc_id") or ""),
            int(unit.metadata.get("section_index", 0) or 0),
        ),
    )
    return units


@dataclass
class SectionIndex:
    """In-memory index over section units and their physical sections."""

    units: list[SectionUnit]
    by_unit_id: dict[str, SectionUnit] = field(default_factory=dict)
    by_section_id: dict[str, tuple[SectionUnit, str]] = field(
        default_factory=dict
    )
    by_doc_id: dict[str, list[SectionUnit]] = field(
        default_factory=lambda: defaultdict(list)
    )

    def __post_init__(self) -> None:
        if not self.by_unit_id:
            self.reindex()

    def reindex(self) -> None:
        self.by_unit_id = {unit.unit_id: unit for unit in self.units}
        self.by_section_id = {}
        self.by_doc_id = defaultdict(list)
        for unit in self.units:
            doc_id = str(unit.metadata.get("doc_id") or "")
            self.by_doc_id[doc_id].append(unit)
            for section_id in unit.section_ids:
                self.by_section_id[section_id] = (unit, section_id)

    def section_metadata(self, section_id: str) -> dict[str, Any]:
        entry = self.by_section_id.get(section_id)
        if entry is None:
            return {}
        unit, physical_id = entry
        return dict(
            unit.section_metadata.get(physical_id, unit.metadata)
        )

    def unit_for_section(self, section_id: str) -> SectionUnit | None:
        entry = self.by_section_id.get(section_id)
        return entry[0] if entry else None

    def stats(self) -> dict[str, int]:
        physical = sum(len(unit.section_ids) for unit in self.units)
        return {
            "units": len(self.units),
            "physical_sections": physical,
            "deduplicated_sections": physical - len(self.units),
            "documents": len(self.by_doc_id),
            "chars": sum(len(unit.text) for unit in self.units),
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for unit in self.units:
                handle.write(
                    json.dumps(unit.to_dict(), ensure_ascii=False) + "\n"
                )

    @classmethod
    def load(cls, path: Path) -> "SectionIndex":
        units: list[SectionUnit] = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                units.append(SectionUnit.from_dict(json.loads(line)))
        return cls(units=units)
