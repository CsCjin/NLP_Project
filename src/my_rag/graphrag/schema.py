"""Schema, constants and normalisation helpers for the GraphRAG layer."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

ENTITY_TYPES: tuple[str, ...] = (
    "product",
    "api",
    "concept",
    "configuration",
    "task",
    "error",
    "integration",
    "other",
)

RELATION_TYPES: tuple[str, ...] = (
    "PART_OF",
    "USES",
    "REQUIRES",
    "CONFIGURES",
    "RETURNS",
    "EXTENDS",
    "ALTERNATIVE_TO",
    "DEPRECATED_BY",
    "CAUSES",
    "SOLVED_BY",
    "RELATED_TO",
)

# Used by graph local search. Relations that describe structure or concrete
# dependencies are more useful than the generic RELATED_TO fallback.
RELATION_WEIGHTS: dict[str, float] = {
    "PART_OF": 1.0,
    "USES": 1.0,
    "REQUIRES": 0.95,
    "CONFIGURES": 0.9,
    "RETURNS": 0.7,
    "EXTENDS": 0.85,
    "ALTERNATIVE_TO": 0.9,
    "DEPRECATED_BY": 0.8,
    "CAUSES": 0.65,
    "SOLVED_BY": 0.65,
    "RELATED_TO": 0.35,
}

GENERIC_ENTITY_NAMES: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "use",
        "using",
        "what",
        "when",
        "where",
        "why",
        "with",
        "you",
        "your",
        "agent",
        "agents",
        "api",
        "apis",
        "app",
        "applications",
        "chain",
        "concept",
        "concepts",
        "config",
        "configuration",
        "data",
        "document",
        "documents",
        "example",
        "examples",
        "guide",
        "guides",
        "model",
        "models",
        "overview",
        "page",
        "pages",
        "python",
        "javascript",
        "reference",
        "run",
        "runs",
        "step",
        "steps",
        "tool",
        "tools",
        "tutorial",
        "tutorials",
        "use",
        "user",
        "users",
        "workflow",
        "workflows",
    }
)

CODE_IDENTIFIER_PATTERN = re.compile(
    r"`([^`\n]{2,100})`"
)
ENV_VAR_PATTERN = re.compile(r"\b[A-Z][A-Z0-9_]{2,}\b")
CLI_FLAG_PATTERN = re.compile(r"(?<!\w)--?[A-Za-z][A-Za-z0-9-]{1,50}")
CAMEL_OR_SNAKE_PATTERN = re.compile(
    r"\b(?:[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+|"
    r"[a-z][a-z0-9]*(?:_[a-z0-9]+)+)\b"
)
HEADING_TRAILING_JUNK = re.compile(r"\s*[#:]+\s*$")

QUESTION_ENTITY_PREFIXES = (
    "what ",
    "how ",
    "why ",
    "when ",
    "where ",
    "which ",
    "who ",
    "is ",
    "are ",
    "can ",
    "could ",
    "do ",
    "does ",
    "should ",
    "will ",
)


def is_noise_entity_name(name: str) -> bool:
    value = normalize_name(name)
    if len(value) < 3:
        return True
    if value in GENERIC_ENTITY_NAMES:
        return True
    if value.endswith(("?", "？")):
        return True
    if value.startswith(QUESTION_ENTITY_PREFIXES):
        return True
    return False


def normalize_text(text: str) -> str:
    """Normalise text for hashing and duplicate detection."""
    value = unicodedata.normalize("NFKC", text or "")
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    value = re.sub(r"[ \t]+", " ", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


def normalize_name(name: str) -> str:
    """Normalise an entity name while preserving code identifiers."""
    value = unicodedata.normalize("NFKC", name or "")
    value = value.replace("`", "").replace("**", "")
    value = HEADING_TRAILING_JUNK.sub("", value)
    value = re.sub(r"\s+", " ", value).strip()
    # Remove surrounding quotes/punctuation but keep _, -, . and /.
    value = value.strip(" \t\r\n.,;:!?\"'()[]{}")
    return value.lower()


def compact_name(name: str) -> str:
    """Return a comparison key that ignores separators and whitespace."""
    return re.sub(r"[\s_\-./]+", "", normalize_name(name))


def display_name(name: str) -> str:
    value = unicodedata.normalize("NFKC", name or "")
    value = value.replace("`", "").replace("**", "")
    value = HEADING_TRAILING_JUNK.sub("", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value.strip(" \t\r\n.,;:!?\"'()[]{}")


def content_hash(text: str) -> str:
    return hashlib.sha1(normalize_text(text).encode("utf-8")).hexdigest()


def entity_id(name: str, entity_type: str) -> str:
    key = f"{entity_type}|{normalize_name(name)}"
    return "ent_" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def section_id(doc_id: str, parent_id: str, section_index: int) -> str:
    return f"{doc_id}::{parent_id}::{int(section_index)}"


def relation_id(source_id: str, target_id: str, relation_type: str) -> str:
    key = f"{source_id}|{relation_type}|{target_id}"
    return "rel_" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def infer_entity_type(name: str) -> str:
    """Best-effort type inference used by the heuristic extractor."""
    value = display_name(name)
    lowered = value.lower()
    if ENV_VAR_PATTERN.fullmatch(value):
        return "configuration"
    if CLI_FLAG_PATTERN.fullmatch(value):
        return "configuration"
    if lowered.startswith(("langchain", "langgraph", "langsmith")):
        return "product"
    if lowered in {
        "deep agents",
        "managed deep agents",
        "langserve",
        "agent server",
        "studio",
        "playground",
        "smithdb",
    }:
        return "product"
    if "error" in lowered or "exception" in lowered or "failed" in lowered:
        return "error"
    if any(
        token in lowered
        for token in (
            "install",
            "deploy",
            "evaluate",
            "trace",
            "troubleshoot",
            "quickstart",
            "setup",
        )
    ):
        return "task"
    if (
        "_" in value
        or "." in value
        or any(character.isupper() for character in value[1:])
    ):
        return "api"
    return "concept"


@dataclass
class EntityMention:
    """A raw entity mention extracted from one section unit."""

    name: str
    entity_type: str = "concept"
    description: str = ""
    aliases: list[str] = field(default_factory=list)
    platform: str = "agnostic"
    section_ids: list[str] = field(default_factory=list)
    unit_id: str = ""
    evidence: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "type": self.entity_type,
            "description": self.description,
            "aliases": list(self.aliases),
            "platform": self.platform,
            "section_ids": list(self.section_ids),
            "unit_id": self.unit_id,
            "evidence": self.evidence,
        }


@dataclass
class RelationMention:
    """A raw relation mention extracted from one section unit."""

    source: str
    target: str
    relation_type: str = "RELATED_TO"
    description: str = ""
    evidence: str = ""
    platform: str = "agnostic"
    section_ids: list[str] = field(default_factory=list)
    unit_id: str = ""
    weight: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "type": self.relation_type,
            "description": self.description,
            "evidence": self.evidence,
            "platform": self.platform,
            "section_ids": list(self.section_ids),
            "unit_id": self.unit_id,
            "weight": self.weight,
        }


@dataclass
class EntityRecord:
    """A resolved canonical entity."""

    entity_id: str
    name: str
    entity_type: str
    description: str = ""
    aliases: list[str] = field(default_factory=list)
    platforms: list[str] = field(default_factory=list)
    section_ids: list[str] = field(default_factory=list)
    doc_ids: list[str] = field(default_factory=list)
    mention_count: int = 1
    evidence: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "name": self.name,
            "type": self.entity_type,
            "description": self.description,
            "aliases": list(self.aliases),
            "platforms": list(self.platforms),
            "section_ids": list(self.section_ids),
            "doc_ids": list(self.doc_ids),
            "mention_count": self.mention_count,
            "evidence": self.evidence,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "EntityRecord":
        return cls(
            entity_id=payload["entity_id"],
            name=payload["name"],
            entity_type=payload.get("type", "concept"),
            description=payload.get("description", ""),
            aliases=list(payload.get("aliases") or []),
            platforms=list(payload.get("platforms") or []),
            section_ids=list(payload.get("section_ids") or []),
            doc_ids=list(payload.get("doc_ids") or []),
            mention_count=int(payload.get("mention_count", 1)),
            evidence=payload.get("evidence", ""),
        )


@dataclass
class RelationRecord:
    """A resolved canonical relation."""

    relation_id: str
    source_id: str
    target_id: str
    relation_type: str
    description: str = ""
    evidence: str = ""
    platforms: list[str] = field(default_factory=list)
    section_ids: list[str] = field(default_factory=list)
    weight: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "relation_id": self.relation_id,
            "source_id": self.source_id,
            "target_id": self.target_id,
            "type": self.relation_type,
            "description": self.description,
            "evidence": self.evidence,
            "platforms": list(self.platforms),
            "section_ids": list(self.section_ids),
            "weight": self.weight,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RelationRecord":
        return cls(
            relation_id=payload["relation_id"],
            source_id=payload["source_id"],
            target_id=payload["target_id"],
            relation_type=payload.get("type", "RELATED_TO"),
            description=payload.get("description", ""),
            evidence=payload.get("evidence", ""),
            platforms=list(payload.get("platforms") or []),
            section_ids=list(payload.get("section_ids") or []),
            weight=float(payload.get("weight", 1.0)),
        )


@dataclass
class SectionUnit:
    """A deduplicated section-level extraction unit.

    ``section_ids`` may contain several physical sections (for example the
    Python and JavaScript variants of the same paragraph). Extraction is done
    once per unique text, while all physical sections remain addressable for
    retrieval and citation.
    """

    unit_id: str
    text: str
    section_ids: list[str]
    primary_section_id: str
    metadata: dict[str, Any]
    section_metadata: dict[str, dict[str, Any]] = field(default_factory=dict)
    chunk_hashes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "text": self.text,
            "section_ids": list(self.section_ids),
            "primary_section_id": self.primary_section_id,
            "metadata": self.metadata,
            "section_metadata": self.section_metadata,
            "chunk_hashes": list(self.chunk_hashes),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "SectionUnit":
        return cls(
            unit_id=payload["unit_id"],
            text=payload["text"],
            section_ids=list(payload.get("section_ids") or []),
            primary_section_id=payload.get(
                "primary_section_id",
                (payload.get("section_ids") or [""])[0],
            ),
            metadata=dict(payload.get("metadata") or {}),
            section_metadata=dict(payload.get("section_metadata") or {}),
            chunk_hashes=list(payload.get("chunk_hashes") or []),
        )
