"""Persistent semantic graph for GraphRAG."""

from __future__ import annotations

import json
import pickle
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import networkx as nx

from my_rag.graphrag.schema import (
    EntityRecord,
    RelationRecord,
    compact_name,
    normalize_name,
)
from my_rag.graphrag.sections import SectionIndex

GRAPH_VERSION = 1
GRAPH_FILENAME = "graph.pkl"
MANIFEST_FILENAME = "manifest.json"
ENTITIES_FILENAME = "entities.jsonl"
RELATIONS_FILENAME = "relations.jsonl"
SECTIONS_FILENAME = "sections.jsonl"
ENTITY_VECTOR_DIR = "entity_vector_store"


def section_node_id(section_id: str) -> str:
    return f"sec::{section_id}"


class SemanticGraph:
    """Entity graph plus structural section nodes.

    Node kinds:
    - entity nodes: ``entity_id`` (``ent_...``)
    - section nodes: ``sec::<doc_id>::<parent_id>::<index>``

    Edges:
    - entity -> section: ``MENTIONED_IN``
    - entity -> entity: one of ``RELATION_TYPES``
    """

    def __init__(
        self,
        section_index: SectionIndex,
        entities: list[EntityRecord] | None = None,
        relations: list[RelationRecord] | None = None,
    ) -> None:
        self.section_index = section_index
        self.entities: list[EntityRecord] = entities or []
        self.relations: list[RelationRecord] = relations or []
        self.graph = nx.MultiDiGraph()
        self.entity_by_id: dict[str, EntityRecord] = {}
        self.alias_to_entity: dict[str, str] = {}
        self.entity_adjacency: dict[
            str, list[tuple[str, str, float]]
        ] = defaultdict(list)
        self.entity_sections: dict[str, list[tuple[str, float]]] = (
            defaultdict(list)
        )
        self.section_entities: dict[str, list[str]] = defaultdict(list)
        self.build()

    def build(self) -> None:
        self.graph = nx.MultiDiGraph()
        self.entity_by_id = {}
        self.alias_to_entity = {}
        self.entity_adjacency = defaultdict(list)
        self.entity_sections = defaultdict(list)
        self.section_entities = defaultdict(list)

        for unit in self.section_index.units:
            for section_id in unit.section_ids:
                metadata = unit.section_metadata.get(
                    section_id, unit.metadata
                )
                node = section_node_id(section_id)
                self.graph.add_node(
                    node,
                    kind="section",
                    section_id=section_id,
                    unit_id=unit.unit_id,
                    doc_id=metadata.get("doc_id"),
                    parent_id=metadata.get("parent_id"),
                    section_index=metadata.get("section_index"),
                    url=metadata.get("url"),
                    title=metadata.get("title"),
                    doc_type=metadata.get("doc_type"),
                    platform=metadata.get("platform"),
                    headings=" > ".join(
                        str(value)
                        for key in ("h1", "h2", "h3")
                        if (value := metadata.get(key))
                    ),
                )

        for entity in self.entities:
            self.entity_by_id[entity.entity_id] = entity
            self.graph.add_node(
                entity.entity_id,
                kind="entity",
                name=entity.name,
                entity_type=entity.entity_type,
                description=entity.description,
                aliases=list(entity.aliases),
                platforms=list(entity.platforms),
                mention_count=entity.mention_count,
            )
            for alias in {entity.name, *entity.aliases}:
                key = normalize_name(alias)
                if key:
                    self.alias_to_entity.setdefault(key, entity.entity_id)
            for section_id in entity.section_ids:
                node = section_node_id(section_id)
                if node not in self.graph:
                    continue
                self.graph.add_edge(
                    entity.entity_id,
                    node,
                    type="MENTIONED_IN",
                    weight=1.0,
                )
                self.entity_sections[entity.entity_id].append(
                    (section_id, 1.0)
                )
                self.section_entities[section_id].append(entity.entity_id)

        for relation in self.relations:
            if (
                relation.source_id not in self.entity_by_id
                or relation.target_id not in self.entity_by_id
            ):
                continue
            self.graph.add_edge(
                relation.source_id,
                relation.target_id,
                key=relation.relation_id,
                type=relation.relation_type,
                description=relation.description,
                weight=relation.weight,
                platforms=list(relation.platforms),
                section_ids=list(relation.section_ids),
            )
            self.entity_adjacency[relation.source_id].append(
                (
                    relation.target_id,
                    relation.relation_type,
                    relation.weight,
                )
            )
            self.entity_adjacency[relation.target_id].append(
                (
                    relation.source_id,
                    relation.relation_type,
                    relation.weight,
                )
            )

        for entity_id in self.entity_adjacency:
            self.entity_adjacency[entity_id].sort(
                key=lambda item: item[2],
                reverse=True,
            )

    def entity_degree(self, entity_id: str) -> int:
        return len(self.entity_adjacency.get(entity_id, ()))

    def find_entity_id(self, name: str) -> str | None:
        key = normalize_name(name)
        if key in self.alias_to_entity:
            return self.alias_to_entity[key]
        compact = compact_name(name)
        for entity in self.entities:
            if compact_name(entity.name) == compact:
                return entity.entity_id
            if any(
                compact_name(alias) == compact
                for alias in entity.aliases
            ):
                return entity.entity_id
        return None

    def stats(self) -> dict[str, Any]:
        section_nodes = sum(
            1
            for _, data in self.graph.nodes(data=True)
            if data.get("kind") == "section"
        )
        mentioned_in = sum(
            1
            for _, _, data in self.graph.edges(data=True)
            if data.get("type") == "MENTIONED_IN"
        )
        return {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
            "entities": len(self.entities),
            "relations": len(self.relations),
            "sections": section_nodes,
            "mentioned_in_edges": mentioned_in,
            "weak_components": (
                nx.number_weakly_connected_components(self.graph)
                if self.graph.number_of_nodes()
                else 0
            ),
        }

    def save(
        self,
        output_dir: Path,
        extra_manifest: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        output_dir.mkdir(parents=True, exist_ok=True)
        self.section_index.save(output_dir / SECTIONS_FILENAME)

        with (output_dir / ENTITIES_FILENAME).open(
            "w", encoding="utf-8"
        ) as handle:
            for entity in self.entities:
                handle.write(
                    json.dumps(entity.to_dict(), ensure_ascii=False) + "\n"
                )
        with (output_dir / RELATIONS_FILENAME).open(
            "w", encoding="utf-8"
        ) as handle:
            for relation in self.relations:
                handle.write(
                    json.dumps(relation.to_dict(), ensure_ascii=False) + "\n"
                )

        with (output_dir / GRAPH_FILENAME).open("wb") as handle:
            pickle.dump(self.graph, handle, protocol=pickle.HIGHEST_PROTOCOL)

        manifest = {
            "version": GRAPH_VERSION,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "graph_path": str(output_dir / GRAPH_FILENAME),
            "entities_path": str(output_dir / ENTITIES_FILENAME),
            "relations_path": str(output_dir / RELATIONS_FILENAME),
            "sections_path": str(output_dir / SECTIONS_FILENAME),
            "entity_vector_store": str(
                output_dir / ENTITY_VECTOR_DIR
            ),
            **self.stats(),
        }
        if extra_manifest:
            manifest.update(extra_manifest)
        (output_dir / MANIFEST_FILENAME).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return manifest

    @classmethod
    def load(cls, output_dir: Path) -> "SemanticGraph":
        sections_path = output_dir / SECTIONS_FILENAME
        entities_path = output_dir / ENTITIES_FILENAME
        relations_path = output_dir / RELATIONS_FILENAME
        if not sections_path.exists() or not entities_path.exists():
            raise FileNotFoundError(
                f"GraphRAG artifacts not found in {output_dir}"
            )

        section_index = SectionIndex.load(sections_path)
        entities = [
            EntityRecord.from_dict(json.loads(line))
            for line in entities_path.read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]
        relations = [
            RelationRecord.from_dict(json.loads(line))
            for line in relations_path.read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ] if relations_path.exists() else []

        instance = cls(
            section_index=section_index,
            entities=entities,
            relations=relations,
        )
        graph_path = output_dir / GRAPH_FILENAME
        if graph_path.exists():
            try:
                with graph_path.open("rb") as handle:
                    instance.graph = pickle.load(handle)
            except Exception:
                # JSONL entities/relations are enough to rebuild the graph.
                instance.build()
        return instance


def build_semantic_graph(
    entities: list[EntityRecord],
    relations: list[RelationRecord],
    section_index: SectionIndex,
) -> SemanticGraph:
    return SemanticGraph(
        section_index=section_index,
        entities=entities,
        relations=relations,
    )
