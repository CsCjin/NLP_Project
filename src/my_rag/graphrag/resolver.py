"""Entity resolution for raw GraphRAG mentions."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Iterable

from my_rag.graphrag.schema import (
    ENTITY_TYPES,
    RELATION_TYPES,
    EntityMention,
    EntityRecord,
    RelationMention,
    RelationRecord,
    compact_name,
    display_name,
    entity_id as make_entity_id,
    normalize_name,
    relation_id as make_relation_id,
)
from my_rag.graphrag.sections import SectionIndex


@dataclass
class ResolutionStats:
    raw_entities: int = 0
    raw_relations: int = 0
    entities: int = 0
    relations: int = 0
    merged_entities: int = 0
    unresolved_relations: int = 0
    dropped_self_relations: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "raw_entities": self.raw_entities,
            "raw_relations": self.raw_relations,
            "entities": self.entities,
            "relations": self.relations,
            "merged_entities": self.merged_entities,
            "unresolved_relations": self.unresolved_relations,
            "dropped_self_relations": self.dropped_self_relations,
        }


@dataclass
class ResolutionResult:
    entities: list[EntityRecord] = field(default_factory=list)
    relations: list[RelationRecord] = field(default_factory=list)
    stats: ResolutionStats = field(default_factory=ResolutionStats)


TYPE_PRIORITY = {
    "product": 7,
    "api": 6,
    "configuration": 5,
    "task": 4,
    "error": 3,
    "integration": 3,
    "concept": 2,
    "other": 1,
}


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, value: int) -> int:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1


def _safe_type(value: str) -> str:
    value = (value or "other").lower()
    return value if value in ENTITY_TYPES else "other"


def _safe_relation(value: str) -> str:
    value = (value or "RELATED_TO").upper()
    return value if value in RELATION_TYPES else "RELATED_TO"


def _merge_alias_groups(
    groups: list[dict[str, Any]],
    union: _UnionFind,
) -> None:
    """Merge groups when one group's alias is another group's name."""
    by_name: dict[str, list[int]] = defaultdict(list)
    for index, group in enumerate(groups):
        by_name[group["normalized"]].append(index)
        for alias in group["aliases"]:
            by_name[alias].append(index)
    for indices in by_name.values():
        unique = list(dict.fromkeys(indices))
        if len(unique) <= 1:
            continue
        for left, right in zip(unique, unique[1:]):
            union.union(left, right)


class EntityResolver:
    """Merge mentions into canonical entities and aggregate relations."""

    def __init__(self, fuzzy_threshold: float = 0.93) -> None:
        self.fuzzy_threshold = fuzzy_threshold

    def resolve(
        self,
        entity_mentions: Iterable[EntityMention],
        relation_mentions: Iterable[RelationMention],
        section_index: SectionIndex | None = None,
    ) -> ResolutionResult:
        mentions = [mention for mention in entity_mentions if mention.name]
        relations = list(relation_mentions)
        stats = ResolutionStats(
            raw_entities=len(mentions),
            raw_relations=len(relations),
        )

        groups: dict[str, dict[str, Any]] = {}
        for mention in mentions:
            name = display_name(mention.name)
            normalized = normalize_name(name)
            if not normalized:
                continue
            entity_type = _safe_type(mention.entity_type)
            group = groups.get(normalized)
            if group is None:
                group = groups[normalized] = {
                    "normalized": normalized,
                    "compact": compact_name(name),
                    "types": Counter(),
                    "names": Counter(),
                    "aliases": set(),
                    "descriptions": [],
                    "platforms": set(),
                    "section_ids": [],
                    "doc_ids": [],
                    "mention_count": 0,
                    "evidence": "",
                }
            group["types"][entity_type] += 1
            group["names"][name] += 1
            group["mention_count"] += 1
            group["descriptions"].append(mention.description)
            group["platforms"].add(mention.platform or "agnostic")
            for alias in mention.aliases:
                alias_value = normalize_name(alias)
                if alias_value and alias_value != normalized:
                    group["aliases"].add(alias_value)
            for section_id in mention.section_ids:
                if section_id not in group["section_ids"]:
                    group["section_ids"].append(section_id)
                if section_index is not None:
                    metadata = section_index.section_metadata(section_id)
                    doc_id = str(metadata.get("doc_id") or "")
                    if doc_id and doc_id not in group["doc_ids"]:
                        group["doc_ids"].append(doc_id)
            if mention.evidence and len(mention.evidence) > len(group["evidence"]):
                group["evidence"] = mention.evidence

        group_list = list(groups.values())
        union = _UnionFind(len(group_list))

        # Compact names catch create_agent vs create agent, and
        # LangGraph vs lang-graph after normalisation.
        by_compact: dict[str, int] = {}
        for index, group in enumerate(group_list):
            key = group["compact"]
            if key in by_compact:
                union.union(index, by_compact[key])
            else:
                by_compact[key] = index

        _merge_alias_groups(group_list, union)

        # Conservative fuzzy merge inside first-letter blocks.
        if len(group_list) <= 50_000:
            blocks: dict[str, list[int]] = defaultdict(list)
            for index, group in enumerate(group_list):
                blocks[group["normalized"][:3]].append(index)
            for indices in blocks.values():
                if len(indices) < 2 or len(indices) > 120:
                    continue
                for position, left_index in enumerate(indices):
                    left = group_list[left_index]
                    for right_index in indices[position + 1 :]:
                        right = group_list[right_index]
                        if union.find(left_index) == union.find(right_index):
                            continue
                        left_name = left["normalized"]
                        right_name = right["normalized"]
                        if abs(len(left_name) - len(right_name)) > 6:
                            continue
                        ratio = SequenceMatcher(
                            None, left_name, right_name
                        ).ratio()
                        if ratio >= self.fuzzy_threshold:
                            union.union(left_index, right_index)

        merged: dict[int, list[int]] = defaultdict(list)
        for index in range(len(group_list)):
            merged[union.find(index)].append(index)

        entities: list[EntityRecord] = []
        alias_to_entity: dict[str, str] = {}
        for indices in merged.values():
            members = [group_list[index] for index in indices]
            name_counter: Counter[str] = Counter()
            type_counts: Counter[str] = Counter()
            member_names: set[str] = set()
            aliases: set[str] = set()
            platforms: set[str] = set()
            section_ids: list[str] = []
            doc_ids: list[str] = []
            descriptions: list[str] = []
            evidence = ""
            mention_count = 0
            for member in members:
                name_counter.update(member["names"])
                type_counts.update(member["types"])
                member_names.update(member["names"].keys())
                aliases.update(member["aliases"])
                platforms.update(member["platforms"])
                mention_count += member["mention_count"]
                descriptions.extend(member["descriptions"])
                if len(member["evidence"]) > len(evidence):
                    evidence = member["evidence"]
                for section_id in member["section_ids"]:
                    if section_id not in section_ids:
                        section_ids.append(section_id)
                for doc_id in member["doc_ids"]:
                    if doc_id not in doc_ids:
                        doc_ids.append(doc_id)

            # Prefer the most frequent display name; break ties by length.
            name = sorted(
                name_counter.items(),
                key=lambda item: (item[1], len(item[0])),
                reverse=True,
            )[0][0]
            normalized = normalize_name(name)
            entity_type = max(
                type_counts.items(),
                key=lambda item: (
                    item[1],
                    TYPE_PRIORITY.get(item[0], 0),
                ),
            )[0]
            canonical_id = make_entity_id(name, entity_type)
            description = max(
                (value for value in descriptions if value),
                key=len,
                default="",
            )
            alias_values = sorted(
                {
                    alias
                    for alias in (
                        aliases
                        | {
                            normalize_name(member_name)
                            for member_name in member_names
                        }
                    )
                    if alias and alias != normalized
                }
            )
            entity = EntityRecord(
                entity_id=canonical_id,
                name=name,
                entity_type=entity_type,
                description=description,
                aliases=alias_values,
                platforms=sorted(platforms) or ["agnostic"],
                section_ids=section_ids,
                doc_ids=doc_ids,
                mention_count=mention_count,
                evidence=evidence,
            )
            entities.append(entity)
            for alias in {normalized, *alias_values}:
                alias_to_entity.setdefault(alias, canonical_id)

        entities.sort(key=lambda entity: entity.mention_count, reverse=True)
        stats.entities = len(entities)
        stats.merged_entities = max(0, len(group_list) - len(entities))

        compact_to_entity: dict[str, str] = {}
        for entity in entities:
            compact_to_entity.setdefault(
                compact_name(entity.name), entity.entity_id
            )
            for alias in entity.aliases:
                compact_to_entity.setdefault(
                    compact_name(alias), entity.entity_id
                )

        # Aggregate relations.
        aggregated: dict[tuple[str, str, str], dict[str, Any]] = {}
        unresolved = 0
        self_relations = 0
        for mention in relations:
            source_id = self._lookup_entity_id(
                mention.source,
                alias_to_entity,
                compact_to_entity,
            )
            target_id = self._lookup_entity_id(
                mention.target,
                alias_to_entity,
                compact_to_entity,
            )
            if source_id is None or target_id is None:
                unresolved += 1
                continue
            if source_id == target_id:
                self_relations += 1
                continue
            relation_type = _safe_relation(mention.relation_type)
            key = (source_id, target_id, relation_type)
            payload = aggregated.get(key)
            if payload is None:
                payload = aggregated[key] = {
                    "source_id": source_id,
                    "target_id": target_id,
                    "type": relation_type,
                    "descriptions": [],
                    "evidence": "",
                    "platforms": set(),
                    "section_ids": [],
                    "weight": 0.0,
                }
            payload["weight"] += max(float(mention.weight), 0.1)
            if mention.description:
                payload["descriptions"].append(mention.description)
            if mention.evidence and len(mention.evidence) > len(
                payload["evidence"]
            ):
                payload["evidence"] = mention.evidence
            payload["platforms"].add(mention.platform or "agnostic")
            for section_id in mention.section_ids:
                if section_id not in payload["section_ids"]:
                    payload["section_ids"].append(section_id)

        resolved_relations: list[RelationRecord] = []
        for (source_id, target_id, relation_type), payload in aggregated.items():
            description = max(
                payload["descriptions"],
                key=len,
                default="",
            )
            resolved_relations.append(
                RelationRecord(
                    relation_id=make_relation_id(
                        source_id, target_id, relation_type
                    ),
                    source_id=source_id,
                    target_id=target_id,
                    relation_type=relation_type,
                    description=description,
                    evidence=payload["evidence"],
                    platforms=sorted(payload["platforms"]) or ["agnostic"],
                    section_ids=payload["section_ids"],
                    weight=payload["weight"],
                )
            )
        resolved_relations.sort(key=lambda relation: relation.weight, reverse=True)
        stats.relations = len(resolved_relations)
        stats.unresolved_relations = unresolved
        stats.dropped_self_relations = self_relations

        return ResolutionResult(
            entities=entities,
            relations=resolved_relations,
            stats=stats,
        )

    @staticmethod
    def _lookup_entity_id(
        name: str,
        alias_to_entity: dict[str, str],
        compact_to_entity: dict[str, str],
    ) -> str | None:
        normalized = normalize_name(name)
        if not normalized:
            return None
        direct = alias_to_entity.get(normalized)
        if direct:
            return direct
        return compact_to_entity.get(compact_name(name))
