"""Section-level entity and relation extraction for the GraphRAG layer."""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseLanguageModel

from my_rag.graphrag.prompts import (
    EXTRACTION_SYSTEM_PROMPT,
    EXTRACTION_USER_TEMPLATE,
)
from my_rag.graphrag.schema import (
    CLI_FLAG_PATTERN,
    CODE_IDENTIFIER_PATTERN,
    ENTITY_TYPES,
    ENV_VAR_PATTERN,
    GENERIC_ENTITY_NAMES,
    RELATION_TYPES,
    CAMEL_OR_SNAKE_PATTERN,
    EntityMention,
    RelationMention,
    SectionUnit,
    display_name,
    infer_entity_type,
    is_noise_entity_name,
    normalize_name,
)

PRODUCT_TERMS = (
    "Managed Deep Agents",
    "Deep Agents",
    "LangGraph Platform",
    "Agent Server",
    "LangChain",
    "LangGraph",
    "LangSmith",
    "LangServe",
    "SmithDB",
    "Playground",
    "Studio",
)

HEADING_STOPWORDS = {
    "overview",
    "introduction",
    "next steps",
    "related",
    "resources",
    "summary",
    "table of contents",
    "contents",
    "example",
    "examples",
    "usage",
    "prerequisites",
    "installation",
    "setup",
    "getting started",
}

ACRONYM_STOPWORDS = {
    "API",
    "APIS",
    "CLI",
    "CPU",
    "CSV",
    "EU",
    "FAQ",
    "GCP",
    "GPU",
    "HTML",
    "HTTP",
    "HTTPS",
    "JSON",
    "JWT",
    "LLM",
    "LLMS",
    "PDF",
    "RAG",
    "REST",
    "SDK",
    "SQL",
    "UI",
    "URL",
    "URLS",
    "US",
    "AWS",
    "TS",
    "JS",
}

JSON_FENCE_PATTERN = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


@dataclass
class ExtractionStats:
    units: int = 0
    requests: int = 0
    failures: int = 0
    resumed: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    elapsed_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "units": self.units,
            "requests": self.requests,
            "failures": self.failures,
            "resumed": self.resumed,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "elapsed_seconds": round(self.elapsed_seconds, 2),
        }


@dataclass
class ExtractionResult:
    entities: list[EntityMention] = field(default_factory=list)
    relations: list[RelationMention] = field(default_factory=list)
    stats: ExtractionStats = field(default_factory=ExtractionStats)


def parse_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from an LLM response, tolerating code fences."""
    value = (text or "").strip()
    value = JSON_FENCE_PATTERN.sub("", value).strip()
    start = value.find("{")
    end = value.rfind("}")
    if start >= 0 and end > start:
        value = value[start : end + 1]
    payload = json.loads(value)
    if not isinstance(payload, dict):
        raise ValueError("LLM response is not a JSON object")
    return payload


def _usage_from_response(response: Any) -> tuple[int, int]:
    usage = getattr(response, "usage_metadata", None)
    if isinstance(usage, dict):
        return (
            int(usage.get("input_tokens") or 0),
            int(usage.get("output_tokens") or 0),
        )
    metadata = getattr(response, "response_metadata", None) or {}
    token_usage = metadata.get("token_usage") or metadata.get("usage") or {}
    if isinstance(token_usage, dict):
        return (
            int(token_usage.get("prompt_tokens") or 0),
            int(token_usage.get("completion_tokens") or 0),
        )
    return 0, 0


def _response_text(response: Any) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("text") or ""))
        return "".join(parts)
    return str(content)


class _CheckpointMixin:
    extraction_path: Path
    workers: int
    resume: bool
    lock: threading.Lock

    def _load_checkpoint(self) -> dict[str, dict[str, Any]]:
        records: dict[str, dict[str, Any]] = {}
        if not self.extraction_path.exists():
            return records
        with self.extraction_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                unit_id = record.get("unit_id")
                if unit_id:
                    records[str(unit_id)] = record
        return records

    def _append_checkpoint(self, record: dict[str, Any]) -> None:
        with self.lock:
            self.extraction_path.parent.mkdir(parents=True, exist_ok=True)
            with self.extraction_path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(record, ensure_ascii=False) + "\n"
                )


class LLMExtractor(_CheckpointMixin):
    """Extract entities/relations with a chat model using JSON output."""

    def __init__(
        self,
        llm: BaseLanguageModel,
        extraction_path: Path,
        workers: int = 4,
        resume: bool = True,
        max_entities: int = 10,
        max_relations: int = 12,
        retries: int = 2,
    ) -> None:
        self.llm = llm
        self.extraction_path = extraction_path
        self.workers = max(1, workers)
        self.resume = resume
        self.max_entities = max_entities
        self.max_relations = max_relations
        self.retries = max(0, retries)
        self.lock = threading.Lock()
        self.stats = ExtractionStats()

        if not resume and extraction_path.exists():
            extraction_path.unlink()
        try:
            self.json_llm = llm.bind(
                response_format={"type": "json_object"}
            )
        except Exception:
            self.json_llm = None

    def _invoke(self, prompt_value: Any) -> Any:
        if self.json_llm is not None:
            try:
                return self.json_llm.invoke(prompt_value)
            except Exception:
                # Some providers reject response_format; fall back to a
                # prompt-only JSON request.
                pass
        return self.llm.invoke(prompt_value)

    def _extract_unit(self, unit: SectionUnit) -> dict[str, Any]:
        metadata = unit.metadata
        headings = " > ".join(
            str(value)
            for key in ("h1", "h2", "h3")
            if (value := metadata.get(key))
        )
        prompt = EXTRACTION_USER_TEMPLATE.format(
            title=metadata.get("title", ""),
            headings=headings,
            platform=metadata.get("platform", "agnostic"),
            doc_type=metadata.get("doc_type", ""),
            text=unit.text,
        )
        errors: list[str] = []
        for attempt in range(self.retries + 1):
            started = time.time()
            try:
                response = self._invoke(
                    [
                        ("system", EXTRACTION_SYSTEM_PROMPT),
                        ("human", prompt),
                    ]
                )
                input_tokens, output_tokens = _usage_from_response(response)
                with self.lock:
                    self.stats.requests += 1
                    self.stats.input_tokens += input_tokens
                    self.stats.output_tokens += output_tokens
                payload = parse_json_object(_response_text(response))
                record = self._normalise_payload(unit, payload)
                record["usage"] = {
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "elapsed_seconds": round(time.time() - started, 2),
                }
                return record
            except Exception as exc:
                errors.append(str(exc))
                if attempt < self.retries:
                    time.sleep(1.5 * (attempt + 1))
        with self.lock:
            self.stats.failures += 1
        return {
            "unit_id": unit.unit_id,
            "section_ids": unit.section_ids,
            "status": "error",
            "entities": [],
            "relations": [],
            "error": " | ".join(errors[-3:]),
        }

    def _normalise_payload(
        self,
        unit: SectionUnit,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        platform = str(unit.metadata.get("platform") or "agnostic")
        entities: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in payload.get("entities") or []:
            if not isinstance(item, dict):
                continue
            name = display_name(str(item.get("name") or ""))
            key = normalize_name(name)
            if not key or key in seen:
                continue
            seen.add(key)
            entity_type = str(item.get("type") or "other").lower()
            if entity_type not in ENTITY_TYPES:
                entity_type = "other"
            aliases = [
                display_name(str(alias))
                for alias in (item.get("aliases") or [])
                if str(alias).strip()
            ]
            entity_platform = str(item.get("platform") or platform)
            if entity_platform not in {"python", "javascript", "agnostic"}:
                entity_platform = platform
            entities.append(
                {
                    "name": name,
                    "type": entity_type,
                    "description": str(item.get("description") or "").strip(),
                    "aliases": aliases[:5],
                    "platform": entity_platform,
                }
            )
            if len(entities) >= self.max_entities:
                break

        allowed_names = {normalize_name(item["name"]) for item in entities}
        relations: list[dict[str, Any]] = []
        seen_relations: set[tuple[str, str, str]] = set()
        for item in payload.get("relations") or []:
            if not isinstance(item, dict):
                continue
            source = display_name(str(item.get("source") or ""))
            target = display_name(str(item.get("target") or ""))
            source_key = normalize_name(source)
            target_key = normalize_name(target)
            if (
                not source_key
                or not target_key
                or source_key == target_key
                or source_key not in allowed_names
                or target_key not in allowed_names
            ):
                continue
            relation_type = str(item.get("type") or "RELATED_TO").upper()
            if relation_type not in RELATION_TYPES:
                relation_type = "RELATED_TO"
            relation_key = (source_key, target_key, relation_type)
            if relation_key in seen_relations:
                continue
            seen_relations.add(relation_key)
            evidence = str(item.get("evidence") or "").strip()
            description = str(item.get("description") or "").strip()
            if not evidence and not description:
                continue
            relations.append(
                {
                    "source": source,
                    "target": target,
                    "type": relation_type,
                    "description": description,
                    "evidence": evidence or description,
                    "platform": platform,
                }
            )
            if len(relations) >= self.max_relations:
                break

        return {
            "unit_id": unit.unit_id,
            "section_ids": unit.section_ids,
            "status": "ok",
            "entities": entities,
            "relations": relations,
            "error": None,
        }

    def extract(self, units: Iterable[SectionUnit]) -> ExtractionResult:
        units = list(units)
        self.stats.units = len(units)
        started = time.time()
        records: dict[str, dict[str, Any]] = {}
        if self.resume:
            records = self._load_checkpoint()

        pending: list[SectionUnit] = []
        for unit in units:
            record = records.get(unit.unit_id)
            if record is not None and record.get("status") == "ok":
                self.stats.resumed += 1
                continue
            pending.append(unit)

        if pending:
            print(
                f"GraphRAG extraction: {len(pending)} pending, "
                f"{self.stats.resumed} resumed, workers={self.workers}",
                flush=True,
            )
        with ThreadPoolExecutor(max_workers=self.workers) as executor:
            futures = {
                executor.submit(self._extract_unit, unit): unit
                for unit in pending
            }
            completed = 0
            for future in as_completed(futures):
                unit = futures[future]
                try:
                    record = future.result()
                except Exception as exc:
                    record = {
                        "unit_id": unit.unit_id,
                        "section_ids": unit.section_ids,
                        "status": "error",
                        "entities": [],
                        "relations": [],
                        "error": str(exc),
                    }
                    with self.lock:
                        self.stats.failures += 1
                records[unit.unit_id] = record
                self._append_checkpoint(record)
                completed += 1
                if completed % 25 == 0 or completed == len(pending):
                    print(
                        f"  extracted {completed}/{len(pending)} sections",
                        flush=True,
                    )

        self.stats.elapsed_seconds = time.time() - started
        return self._result_from_records(units, records)

    def _result_from_records(
        self,
        units: list[SectionUnit],
        records: dict[str, dict[str, Any]],
    ) -> ExtractionResult:
        result = ExtractionResult(stats=self.stats)
        for unit in units:
            record = records.get(unit.unit_id)
            if record is None or record.get("status") != "ok":
                continue
            platform = str(unit.metadata.get("platform") or "agnostic")
            for item in record.get("entities") or []:
                result.entities.append(
                    EntityMention(
                        name=str(item.get("name") or ""),
                        entity_type=str(item.get("type") or "other"),
                        description=str(item.get("description") or ""),
                        aliases=list(item.get("aliases") or []),
                        platform=str(item.get("platform") or platform),
                        section_ids=list(unit.section_ids),
                        unit_id=unit.unit_id,
                        evidence=str(item.get("description") or ""),
                    )
                )
            for item in record.get("relations") or []:
                result.relations.append(
                    RelationMention(
                        source=str(item.get("source") or ""),
                        target=str(item.get("target") or ""),
                        relation_type=str(item.get("type") or "RELATED_TO"),
                        description=str(item.get("description") or ""),
                        evidence=str(item.get("evidence") or ""),
                        platform=str(item.get("platform") or platform),
                        section_ids=list(unit.section_ids),
                        unit_id=unit.unit_id,
                    )
                )
        return result


class HeuristicExtractor(_CheckpointMixin):
    """No-LLM bootstrap extractor based on headings and code identifiers.

    It is intentionally conservative and is useful for validating the graph
    plumbing, local persistence and retrieval integration without API cost.
    """

    def __init__(
        self,
        extraction_path: Path,
        workers: int = 1,
        resume: bool = True,
        max_entities: int = 15,
        max_relations: int = 12,
    ) -> None:
        self.extraction_path = extraction_path
        self.workers = max(1, workers)
        self.resume = resume
        self.max_entities = max_entities
        self.max_relations = max_relations
        self.lock = threading.Lock()
        self.stats = ExtractionStats()
        if not resume and extraction_path.exists():
            extraction_path.unlink()

    def _add_entity(
        self,
        entities: dict[str, dict[str, Any]],
        name: str,
        entity_type: str | None,
        platform: str,
        description: str,
    ) -> None:
        value = display_name(name)
        key = normalize_name(value)
        if not key or len(value) > 100:
            return
        if is_noise_entity_name(value) or key in HEADING_STOPWORDS:
            return
        if key in entities:
            return
        entities[key] = {
            "name": value,
            "type": entity_type or infer_entity_type(value),
            "description": description,
            "aliases": [],
            "platform": platform,
        }

    def _extract_unit(self, unit: SectionUnit) -> dict[str, Any]:
        metadata = unit.metadata
        platform = str(metadata.get("platform") or "agnostic")
        title = str(metadata.get("title") or "")
        headings = " > ".join(
            str(value)
            for key in ("h1", "h2", "h3")
            if (value := metadata.get(key))
        )
        description = f"Mentioned in {title or 'document'}"
        if headings:
            description += f" / {headings}"
        entities: dict[str, dict[str, Any]] = {}

        for key in ("h1", "h2", "h3"):
            heading = display_name(str(metadata.get(key) or ""))
            if (
                heading
                and len(heading) >= 3
                and normalize_name(heading) not in HEADING_STOPWORDS
            ):
                self._add_entity(
                    entities,
                    heading,
                    "concept",
                    platform,
                    description,
                )

        lowered = unit.text.lower()
        for product in PRODUCT_TERMS:
            if product.lower() in lowered:
                self._add_entity(
                    entities,
                    product,
                    "product",
                    platform,
                    description,
                )

        for match in CODE_IDENTIFIER_PATTERN.finditer(unit.text):
            raw = match.group(1).strip()
            if not raw or len(raw) > 100:
                continue
            token = raw.strip()
            if " " in token and not (
                ENV_VAR_PATTERN.fullmatch(token)
                or CLI_FLAG_PATTERN.fullmatch(token)
            ):
                # Backticked commands/sentences are not useful graph nodes.
                continue
            self._add_entity(
                entities,
                token,
                infer_entity_type(token),
                platform,
                description,
            )

        for pattern in (ENV_VAR_PATTERN, CLI_FLAG_PATTERN):
            for match in pattern.finditer(unit.text):
                token = match.group(0)
                if token in ACRONYM_STOPWORDS:
                    continue
                self._add_entity(
                    entities,
                    token,
                    "configuration",
                    platform,
                    description,
                )

        for match in CAMEL_OR_SNAKE_PATTERN.finditer(unit.text):
            token = match.group(0)
            if token.lower() in GENERIC_ENTITY_NAMES:
                continue
            self._add_entity(
                entities,
                token,
                infer_entity_type(token),
                platform,
                description,
            )

        entity_list = list(entities.values())[: self.max_entities]
        allowed = {normalize_name(item["name"]) for item in entity_list}
        relations: list[dict[str, Any]] = []
        seen: set[tuple[str, str, str]] = set()
        products = [
            item for item in entity_list if item["type"] == "product"
        ]

        def add_relation(
            source: dict[str, Any],
            target: dict[str, Any],
            relation_type: str,
        ) -> None:
            if len(relations) >= self.max_relations:
                return
            source_key = normalize_name(source["name"])
            target_key = normalize_name(target["name"])
            if (
                source_key == target_key
                or source_key not in allowed
                or target_key not in allowed
            ):
                return
            key = (source_key, target_key, relation_type)
            if key in seen:
                return
            seen.add(key)
            relations.append(
                {
                    "source": source["name"],
                    "target": target["name"],
                    "type": relation_type,
                    "description": f"Co-mentioned in {title or 'document'}",
                    "evidence": (headings or title or unit.text[:160])[:240],
                    "platform": platform,
                }
            )

        for product in products:
            for entity in entity_list:
                if entity is product:
                    continue
                if entity["type"] == "api":
                    add_relation(entity, product, "PART_OF")
                elif entity["type"] == "configuration":
                    add_relation(product, entity, "CONFIGURES")
                elif entity["type"] == "concept":
                    add_relation(entity, product, "RELATED_TO")

        if len(relations) < self.max_relations:
            for index, left in enumerate(entity_list):
                for right in entity_list[index + 1 :]:
                    add_relation(left, right, "RELATED_TO")
                    if len(relations) >= self.max_relations:
                        break
                if len(relations) >= self.max_relations:
                    break

        return {
            "unit_id": unit.unit_id,
            "section_ids": unit.section_ids,
            "status": "ok",
            "entities": entity_list,
            "relations": relations,
            "error": None,
        }

    def extract(self, units: Iterable[SectionUnit]) -> ExtractionResult:
        units = list(units)
        self.stats.units = len(units)
        started = time.time()
        records: dict[str, dict[str, Any]] = {}
        if self.resume:
            records = self._load_checkpoint()
        pending = [
            unit
            for unit in units
            if records.get(unit.unit_id, {}).get("status") != "ok"
        ]
        self.stats.resumed = len(units) - len(pending)
        if pending:
            print(
                f"GraphRAG heuristic extraction: {len(pending)} pending, "
                f"{self.stats.resumed} resumed",
                flush=True,
            )
        for index, unit in enumerate(pending, start=1):
            record = self._extract_unit(unit)
            records[unit.unit_id] = record
            self._append_checkpoint(record)
            if index % 500 == 0 or index == len(pending):
                print(
                    f"  extracted {index}/{len(pending)} sections",
                    flush=True,
                )
        self.stats.elapsed_seconds = time.time() - started
        return self._result_from_records(units, records)

    def _result_from_records(
        self,
        units: list[SectionUnit],
        records: dict[str, dict[str, Any]],
    ) -> ExtractionResult:
        result = ExtractionResult(stats=self.stats)
        for unit in units:
            record = records.get(unit.unit_id)
            if record is None or record.get("status") != "ok":
                continue
            platform = str(unit.metadata.get("platform") or "agnostic")
            for item in record.get("entities") or []:
                result.entities.append(
                    EntityMention(
                        name=str(item.get("name") or ""),
                        entity_type=str(item.get("type") or "other"),
                        description=str(item.get("description") or ""),
                        aliases=list(item.get("aliases") or []),
                        platform=str(item.get("platform") or platform),
                        section_ids=list(unit.section_ids),
                        unit_id=unit.unit_id,
                        evidence=str(item.get("description") or ""),
                    )
                )
            for item in record.get("relations") or []:
                result.relations.append(
                    RelationMention(
                        source=str(item.get("source") or ""),
                        target=str(item.get("target") or ""),
                        relation_type=str(item.get("type") or "RELATED_TO"),
                        description=str(item.get("description") or ""),
                        evidence=str(item.get("evidence") or ""),
                        platform=str(item.get("platform") or platform),
                        section_ids=list(unit.section_ids),
                        unit_id=unit.unit_id,
                    )
                )
        return result


def make_extractor(
    mode: str,
    extraction_path: Path,
    llm: BaseLanguageModel | None = None,
    workers: int = 4,
    resume: bool = True,
) -> LLMExtractor | HeuristicExtractor:
    if mode == "llm":
        if llm is None:
            raise ValueError("LLM mode requires a language model")
        return LLMExtractor(
            llm=llm,
            extraction_path=extraction_path,
            workers=workers,
            resume=resume,
        )
    if mode == "heuristic":
        return HeuristicExtractor(
            extraction_path=extraction_path,
            workers=workers,
            resume=resume,
        )
    raise ValueError(f"Unknown extraction mode: {mode}")
