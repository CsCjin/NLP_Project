"""Feature-based GraphRAG routing.

The existing metadata router stays unchanged. This module only decides whether
a question is a good fit for graph local search:

- good fit: explicit entities + relationship / multi-hop / cross-section cues;
- poor fit: single fact, UI clicks, exact values, vague questions, global
  summaries, pure code generation.

The classifier is deterministic and does not call an LLM. It builds an entity
lexicon from the persisted GraphRAG graph when available, and falls back to
code-identifier / product-name heuristics otherwise.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from my_rag.graphrag.schema import (
    CODE_IDENTIFIER_PATTERN,
    display_name,
    is_noise_entity_name,
    normalize_name,
)

RELATION_PATTERNS = (
    r"关系",
    r"区别",
    r"差异",
    r"对比",
    r"相比",
    r"配合",
    r"协同",
    r"联动",
    r"依赖",
    r"基于",
    r"底层",
    r"架构",
    r"生命周期",
    r"流程",
    r"之间",
    r"如何接入",
    r"接入",
    r"如何组合",
    r"如何连接",
    r"怎样连接",
    r"对应",
    r"迁移",
    r"拆分为",
    r"分别负责",
    r"on top of",
    r"relationship",
    r"relate",
    r"difference",
    r"differ",
    r"compare",
    r"versus",
    r"fit together",
    r"work with",
    r"extend",
    r"alternative",
    r"how does .* work",
    r"why does",
    r"why do",
)

COMPARISON_PATTERNS = (
    r"区别",
    r"差异",
    r"对比",
    r"相比",
    r"有什么不同",
    r"分别负责",
    r"difference",
    r"differ",
    r"compare",
    r"versus",
    r"\bvs\b",
    r"instead of",
)

CROSS_PAGE_PATTERNS = (
    r"跨",
    r"多个页面",
    r"多个 section",
    r"哪些组件",
    r"整体流程",
    r"完整流程",
    r"端到端",
    r"从.*到",
    r"多个步骤",
    r"中间步骤",
    r"生命周期",
    r"pipeline",
    r"architecture",
    r"components",
    r"end[- ]to[- ]end",
    r"across",
    r"multi[- ]step",
    r"agent loop",
    r"agent 循环",
    r"体系",
    r"组成部分",
    r"整体架构",
)

SINGLE_FACT_PATTERNS = (
    r"默认值",
    r"默认参数",
    r"哪个参数",
    r"什么参数",
    r"哪些参数",
    r"什么字段",
    r"哪些字段",
    r"多少",
    r"版本号",
    r"返回什么",
    r"具体值",
    r"什么值",
    r"what is the default",
    r"what'?s the default",
    r"which parameter",
    r"what parameter",
    r"what fields",
    r"which fields",
    r"how many",
    r"what version",
    r"exact value",
    r"what value",
    r"which package",
    r"what package",
    r"what command",
    r"which command",
)

UI_PATTERNS = (
    r"点击",
    r"按钮",
    r"界面",
    r"菜单",
    r"下拉",
    r"输入框",
    r"弹窗",
    r"playground",
    r"\bUI\b",
    r"\bclick\b",
    r"\bbutton\b",
    r"\bscreen\b",
    r"\bnavigate\b",
    r"where do i",
    r"top right",
    r"popover",
)

GLOBAL_PATTERNS = (
    r"总结",
    r"概述",
    r"整体",
    r"主要主题",
    r"有哪些主题",
    r"全局",
    r"整个文档",
    r"全部文档",
    r"归纳",
    r"summarize",
    r"summary",
    r"overview of all",
    r"main themes",
    r"whole documentation",
    r"across the documentation",
)

VAGUE_PATTERNS = (
    r"这个怎么",
    r"这个咋",
    r"怎么弄",
    r"报错了",
    r"帮我看",
    r"怎么办",
    r"不会用",
    r"怎么用",
    r"出错了",
    r"不工作",
    r"用不了",
    r"搞不定",
)

CODE_GENERATION_PATTERNS = (
    r"写一",
    r"实现一个",
    r"示例代码",
    r"代码示例",
    r"完整示例",
    r"write a",
    r"implement",
    r"complete example",
    r"code example",
)

PRICING_PATTERNS = (
    r"价格",
    r"费用",
    r"收费",
    r"计费",
    r"配额",
    r"限额",
    r"定价",
    r"pricing",
    r"price",
    r"billing",
    r"quota",
    r"limit",
)

FALLBACK_PRODUCTS = (
    "Managed Deep Agents",
    "Deep Agents",
    "LangGraph Platform",
    "Agent Server",
    "LangChain",
    "LangGraph",
    "LangSmith",
    "MCPAdapter",
    "LangServe",
    "SmithDB",
)

CAMEL_OR_SNAKE = re.compile(
    r"\b(?:[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+|"
    r"[a-z][a-z0-9]*(?:_[a-z0-9]+)+)\b"
)
TECH_ABBREVIATION = re.compile(
    r"\b[A-Za-z]{1,}[A-Z][A-Za-z0-9]*\b"
)
QUESTION_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_./\-]+")


@dataclass(frozen=True)
class GraphRouteDecision:
    use_graph: bool
    reason: str
    features: dict[str, Any] = field(default_factory=dict)


def _compile_patterns(patterns: tuple[str, ...]) -> re.Pattern[str]:
    return re.compile("|".join(f"(?:{pattern})" for pattern in patterns), re.IGNORECASE)


RELATION_RE = _compile_patterns(RELATION_PATTERNS)
COMPARISON_RE = _compile_patterns(COMPARISON_PATTERNS)
CROSS_PAGE_RE = _compile_patterns(CROSS_PAGE_PATTERNS)
SINGLE_FACT_RE = _compile_patterns(SINGLE_FACT_PATTERNS)
UI_RE = _compile_patterns(UI_PATTERNS)
GLOBAL_RE = _compile_patterns(GLOBAL_PATTERNS)
VAGUE_RE = _compile_patterns(VAGUE_PATTERNS)
CODE_GENERATION_RE = _compile_patterns(CODE_GENERATION_PATTERNS)
PRICING_RE = _compile_patterns(PRICING_PATTERNS)


@lru_cache(maxsize=1)
def _load_entity_lexicon() -> tuple[frozenset[str], tuple[str, ...]]:
    """Load entity names from data/graphrag/entities.jsonl when present."""
    from my_rag.config import GRAPHRAG_DIR

    path = GRAPHRAG_DIR / "entities.jsonl"
    single_tokens: set[str] = set()
    multi_phrases: set[str] = set()
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                names = [payload.get("name", "")]
                names.extend(payload.get("aliases") or [])
                for name in names:
                    value = display_name(str(name))
                    key = normalize_name(value)
                    if not key or is_noise_entity_name(value):
                        continue
                    if " " in key:
                        multi_phrases.add(key)
                    elif len(key) >= 3:
                        single_tokens.add(key)
    for product in FALLBACK_PRODUCTS:
        key = normalize_name(product)
        if " " in key:
            multi_phrases.add(key)
        else:
            single_tokens.add(key)
    return frozenset(single_tokens), tuple(
        sorted(multi_phrases, key=len, reverse=True)
    )


def extract_entities(question: str) -> list[str]:
    """Match question tokens against the persisted graph entity lexicon."""
    single_tokens, multi_phrases = _load_entity_lexicon()
    normalized = normalize_name(question)
    tokens = set(
        token.lower()
        for token in QUESTION_TOKEN_PATTERN.findall(normalized)
    )
    matches: list[str] = []
    seen: set[str] = set()

    for token in tokens:
        if token in single_tokens and token not in seen:
            seen.add(token)
            matches.append(token)

    for phrase in multi_phrases:
        if phrase in seen:
            continue
        if re.search(
            rf"(?<![\w]){re.escape(phrase)}(?![\w])",
            normalized,
        ):
            seen.add(phrase)
            matches.append(phrase)

    # Fallback for questions asked before a graph has been built.
    for match in CODE_IDENTIFIER_PATTERN.finditer(question):
        value = display_name(match.group(1))
        key = normalize_name(value)
        if key and not is_noise_entity_name(value) and key not in seen:
            seen.add(key)
            matches.append(value)
    for match in CAMEL_OR_SNAKE.finditer(question):
        value = display_name(match.group(0))
        key = normalize_name(value)
        if key and not is_noise_entity_name(value) and key not in seen:
            seen.add(key)
            matches.append(value)
    for match in TECH_ABBREVIATION.finditer(question):
        value = display_name(match.group(0))
        key = normalize_name(value)
        if (
            len(value) >= 3
            and key
            and not is_noise_entity_name(value)
            and key not in seen
        ):
            seen.add(key)
            matches.append(value)
    return matches[:10]


def classify_graph_route(question: str) -> GraphRouteDecision:
    """Decide if a question should use graph local search."""
    normalized = normalize_name(question)
    entities = extract_entities(question)
    relation_hit = bool(RELATION_RE.search(question))
    comparison_hit = bool(COMPARISON_RE.search(question))
    cross_page_hit = bool(CROSS_PAGE_RE.search(question))
    single_fact_hit = bool(SINGLE_FACT_RE.search(question))
    ui_hit = bool(UI_RE.search(question))
    global_hit = bool(GLOBAL_RE.search(question))
    vague_hit = bool(VAGUE_RE.search(question))
    code_generation_hit = bool(CODE_GENERATION_RE.search(question))
    pricing_hit = bool(PRICING_RE.search(question))

    # Short questions with no identifiable entity are usually ambiguous or
    # conversational; graph local search has nothing reliable to anchor on.
    if len(normalized) <= 12 and not entities:
        vague_hit = True

    features: dict[str, Any] = {
        "entities": entities[:8],
        "entity_count": len(entities),
        "relation": relation_hit,
        "comparison": comparison_hit,
        "cross_page": cross_page_hit,
        "single_fact": single_fact_hit,
        "ui": ui_hit,
        "global_summary": global_hit,
        "vague": vague_hit,
        "code_generation": code_generation_hit,
        "pricing": pricing_hit,
        "chars": len(question),
    }

    if global_hit:
        return GraphRouteDecision(
            False,
            "global_summary_out_of_scope",
            features,
        )
    if ui_hit:
        return GraphRouteDecision(False, "ui_step", features)
    if code_generation_hit:
        return GraphRouteDecision(False, "code_generation", features)
    if pricing_hit:
        return GraphRouteDecision(False, "pricing_or_limits", features)
    if comparison_hit:
        # Explicit two-sided comparisons tend to over-focus one entity in
        # graph local search; keep the baseline hybrid ranking for them.
        return GraphRouteDecision(
            False,
            "comparison_baseline_preferred",
            features,
        )
    if single_fact_hit and not (
        relation_hit and len(entities) >= 2
    ):
        return GraphRouteDecision(False, "single_fact_or_value", features)
    if vague_hit:
        return GraphRouteDecision(False, "vague_or_ambiguous", features)

    score = 0
    if len(entities) >= 2:
        score += 3
    elif len(entities) == 1:
        score += 1
    if relation_hit:
        score += 2
    if cross_page_hit:
        score += 2
    if entities and re.search(r"为什么|\bwhy\b", question, re.IGNORECASE):
        score += 1

    features["score"] = score
    if score >= 4 and entities:
        return GraphRouteDecision(
            True,
            "entity_relation_or_cross_page",
            features,
        )
    return GraphRouteDecision(
        False,
        "baseline_preferred",
        features,
    )
