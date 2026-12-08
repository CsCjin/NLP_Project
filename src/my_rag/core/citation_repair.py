"""Claim-level citation audit and deterministic citation repair."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterator

from langchain_core.documents import Document

CITATION_PATTERN = re.compile(r"\[S(\d+)\]")
FENCED_CODE_PATTERN = re.compile(r"```.*?```", re.DOTALL)
NUMBER_PATTERN = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?!\w)")
EN_WORD_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9_\-]+")
INLINE_CODE_PATTERN = re.compile(r"`([^`\n]+)`")
CAMEL_PATTERN = re.compile(r"\b[A-Za-z_][A-Za-z0-9_./\-]*[A-Za-z0-9_]\b")
CHINESE_SEQ_PATTERN = re.compile(r"[\u4e00-\u9fff]+")
REFUSAL_PATTERN = re.compile(
    r"无法从(?:给定|提供)?(?:的)?文档|"
    r"没有(?:相关|足够)的?(?:信息|文档)|"
    r"文档中(?:没有|未)|"
    r"无法回答|"
    r"cannot (?:find|answer)|"
    r"not (?:found|enough)|"
    r"no (?:relevant )?information|"
    r"unable to answer",
    re.IGNORECASE,
)

SENTENCE_BOUNDARY = re.compile(
    r"(?<=[。！？!?])\s*|(?<=[^\d])\.\s+(?=[A-Z\u4e00-\u9fff])"
)
LIST_MARKER_PATTERN = re.compile(
    r"^\s*(?:(?:step|步骤)\s*)?(?:\d+[.)]|[-*+])\s+",
    re.IGNORECASE,
)

EN_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "for", "from",
    "has", "have", "how", "i", "if", "in", "is", "it", "its", "may", "of",
    "on", "or", "that", "the", "their", "then", "there", "these", "this",
    "to", "use", "using", "was", "were", "what", "when", "where", "which",
    "who", "will", "with", "you", "your",
}

HIGH_RISK_PATTERN = re.compile(
    r"步骤|首先|然后|最后|安装|配置|设置|运行|执行|调用|返回|默认|参数|"
    r"step|install|configure|run|execute|call|return|default|parameter",
    re.IGNORECASE,
)
META_PATTERN = re.compile(
    r"provided context|context only|can't quote|cannot quote|only shows|"
    r"仅(?:能|提供|展示)|只能|无法(?:引用|展示|完整)|上下文(?:只|仅)",
    re.IGNORECASE,
)
QUOTED_PATTERN = re.compile(r"[\"“]([^\"”]{4,})[\"”]")
GENERIC_IDENTIFIERS = {
    "agent", "agents", "api", "deepseek", "javascript", "langchain",
    "langgraph", "langsmith", "llm", "model", "models", "openai",
    "python", "sdk", "typescript",
}


@dataclass
class ClaimFeatures:
    text: str
    tokens: set[str]
    bigrams: set[str]
    identifiers: set[str]
    numbers: set[str]
    citations: list[int]
    factual: bool


@dataclass
class SourceProfile:
    citation_id: str
    document: Document
    tokens: set[str]
    bigrams: set[str]
    identifiers: set[str]
    numbers: set[str]


@dataclass
class ClaimAudit:
    text: str
    citations: list[int]
    supported_citations: list[int]
    unsupported_citations: list[int]
    invalid_citations: list[int]
    best_source: str | None
    best_score: float
    factual: bool
    support_threshold: float = 0.45
    citation_candidate: bool = False

    @property
    def has_any_support(self) -> bool:
        return self.best_score >= self.support_threshold

    @property
    def has_supported_citation(self) -> bool:
        return bool(self.supported_citations)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "citations": self.citations,
            "supported_citations": self.supported_citations,
            "unsupported_citations": self.unsupported_citations,
            "invalid_citations": self.invalid_citations,
            "best_source": self.best_source,
            "best_score": round(self.best_score, 4),
            "factual": self.factual,
            "has_any_support": self.has_any_support,
            "has_supported_citation": self.has_supported_citation,
            "citation_candidate": self.citation_candidate,
        }


@dataclass
class CitationAuditResult:
    claims: list[ClaimAudit]
    totals: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "totals": dict(self.totals),
            "claims": [claim.to_dict() for claim in self.claims],
        }


@dataclass
class CitationRepairResult:
    answer: str
    original_answer: str
    audit: CitationAuditResult
    edits: list[dict[str, Any]]
    repaired: bool
    fallback: bool
    unsupported_claims: list[str]
    citation_map: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "original_answer": self.original_answer,
            "repaired": self.repaired,
            "fallback": self.fallback,
            "edits": self.edits,
            "unsupported_claims": self.unsupported_claims,
            "citation_map": self.citation_map,
            "audit": self.audit.to_dict(),
        }


def _english_tokens(text: str) -> set[str]:
    return {
        match.group(0).lower()
        for match in EN_WORD_PATTERN.finditer(text)
        if len(match.group(0)) >= 2
        and match.group(0).lower() not in EN_STOPWORDS
    }


def _chinese_bigrams(text: str) -> set[str]:
    bigrams: set[str] = set()
    for sequence in CHINESE_SEQ_PATTERN.findall(text):
        for index in range(len(sequence) - 1):
            bigrams.add(sequence[index : index + 2])
    return bigrams


def _identifiers(text: str) -> set[str]:
    values: set[str] = set()
    for match in INLINE_CODE_PATTERN.findall(text):
        value = match.strip().lower()
        if len(value) >= 2:
            values.add(value)
    for match in CAMEL_PATTERN.findall(text):
        value = match.lower()
        if len(value) < 2:
            continue
        api_like = (
            "_" in value
            or "." in value
            or "/" in value
            or "-" in value
            or match.isupper()
            or any(char.isupper() for char in match[1:])
        )
        if api_like:
            values.add(value)
    return values


def _numbers(text: str) -> set[str]:
    return {match.group(0) for match in NUMBER_PATTERN.finditer(text)}


def _quoted_strings(text: str) -> set[str]:
    return {
        match.group(1).strip().lower()
        for match in QUOTED_PATTERN.finditer(text)
        if match.group(1).strip()
    }


def _normalize_for_tokens(text: str) -> str:
    value = CITATION_PATTERN.sub(" ", text or "")
    value = FENCED_CODE_PATTERN.sub(" ", value)
    value = re.sub(r"https?://\S+", " ", value)
    return value.lower()


def _claim_features(sentence: str) -> ClaimFeatures:
    normalized = _normalize_for_tokens(sentence)
    citations = [int(value) for value in CITATION_PATTERN.findall(sentence)]
    without_citations = CITATION_PATTERN.sub(" ", sentence)
    clean = LIST_MARKER_PATTERN.sub("", without_citations).strip()
    factual = _is_factual_sentence(sentence, clean)
    return ClaimFeatures(
        text=sentence,
        tokens=_english_tokens(normalized),
        bigrams=_chinese_bigrams(normalized),
        identifiers=_identifiers(clean),
        numbers=_numbers(clean),
        citations=citations,
        factual=factual,
    )


def _is_factual_sentence(sentence: str, clean: str) -> bool:
    if not clean:
        return False
    if REFUSAL_PATTERN.search(clean) or META_PATTERN.search(clean):
        return False
    if clean.startswith("#") or clean.startswith("|") or clean.startswith("---"):
        return False
    if (
        len(clean) < 12
        and not NUMBER_PATTERN.search(clean)
        and not _identifiers(clean)
    ):
        return False
    if CITATION_PATTERN.search(sentence):
        return True
    if NUMBER_PATTERN.search(clean):
        return True
    if _identifiers(clean):
        return True
    if HIGH_RISK_PATTERN.search(clean):
        return True
    chinese_chars = len(CHINESE_SEQ_PATTERN.findall(clean))
    threshold = 18 if chinese_chars >= 4 else 40
    return len(clean) >= threshold


def _source_profile(index: int, document: Document) -> SourceProfile:
    metadata = document.metadata
    text = " ".join(
        str(value)
        for value in (
            metadata.get("title"),
            metadata.get("platform"),
            metadata.get("doc_type"),
            metadata.get("source"),
            metadata.get("h1"),
            metadata.get("h2"),
            metadata.get("h3"),
            metadata.get("url"),
            document.page_content,
        )
        if value
    )
    normalized = _normalize_for_tokens(text)
    return SourceProfile(
        citation_id=f"S{index}",
        document=document,
        tokens=_english_tokens(normalized),
        bigrams=_chinese_bigrams(normalized),
        identifiers=_identifiers(text),
        numbers=_numbers(text),
    )


def _idf_weights(profiles: list[SourceProfile]) -> dict[str, float]:
    document_frequency: Counter[str] = Counter()
    for profile in profiles:
        for token in profile.tokens | profile.bigrams:
            document_frequency[token] += 1
    total = max(len(profiles), 1)
    return {
        token: 1.0 + math.log((total + 1) / (frequency + 1))
        for token, frequency in document_frequency.items()
    }


def _weighted_coverage(
    values: set[str],
    profile_values: set[str],
    weights: dict[str, float],
) -> float:
    if not values:
        return 0.0
    total_weight = sum(weights.get(value, 1.0) for value in values)
    if total_weight <= 0:
        return 0.0
    covered = sum(
        weights.get(value, 1.0) for value in values if value in profile_values
    )
    return covered / total_weight


def _support_score(
    claim: ClaimFeatures,
    profile: SourceProfile,
    weights: dict[str, float],
) -> float:
    parts: list[tuple[float, float]] = []
    if claim.identifiers:
        parts.append(
            (
                len(claim.identifiers & profile.identifiers)
                / len(claim.identifiers),
                0.45,
            )
        )
    if claim.numbers:
        parts.append(
            (
                len(claim.numbers & profile.numbers) / len(claim.numbers),
                0.25,
            )
        )
    if claim.tokens:
        parts.append(
            (
                _weighted_coverage(claim.tokens, profile.tokens, weights),
                0.20,
            )
        )
    if claim.bigrams:
        parts.append(
            (
                _weighted_coverage(claim.bigrams, profile.bigrams, weights),
                0.10,
            )
        )
    if not parts:
        return 0.0
    weighted_total = sum(weight for _, weight in parts)
    return sum(score * weight for score, weight in parts) / weighted_total


def _sentence_spans(answer: str) -> Iterator[tuple[int, int, str]]:
    last = 0
    for match in FENCED_CODE_PATTERN.finditer(answer):
        if match.start() > last:
            yield from _text_sentence_spans(answer, last, match.start())
        last = match.end()
    if last < len(answer):
        yield from _text_sentence_spans(answer, last, len(answer))


def _text_sentence_spans(
    answer: str,
    start: int,
    end: int,
) -> Iterator[tuple[int, int, str]]:
    text = answer[start:end]
    last = 0
    for match in SENTENCE_BOUNDARY.finditer(text):
        sentence_end = match.start()
        if sentence_end > last:
            yield start + last, start + sentence_end, text[last:sentence_end]
        last = match.end()
    if last < len(text):
        yield start + last, end, text[last:]


def _trailing_insert(sentence: str, citation: str) -> str:
    match = re.search(r"([。！？.!?]?\s*)$", sentence)
    if match is None:
        return f"{sentence} {citation}"
    position = match.start()
    return f"{sentence[:position]} {citation}{sentence[position:]}"


def _clean_sentence(sentence: str) -> str:
    value = re.sub(r"[ \t]{2,}", " ", sentence)
    value = re.sub(r"\s+([，。！？,.!?])", r"\1", value)
    value = re.sub(r"([\[(])\s+", r"\1", value)
    return value.strip()


class CitationRepairer:
    """Audit and deterministically repair citation tokens.

    The repairer never rewrites factual prose. It only keeps, replaces, adds or
    removes ``[S#]`` tokens, and falls back to the original answer if the edit
    would introduce an invalid citation or empty output.
    """

    def __init__(
        self,
        max_edits: int = 8,
        keep_threshold: float = 0.55,
        replace_threshold: float = 0.45,
        add_threshold: float = 0.55,
        remove_threshold: float = 0.30,
        margin: float = 0.08,
    ) -> None:
        self.max_edits = max(0, max_edits)
        self.keep_threshold = keep_threshold
        self.replace_threshold = replace_threshold
        self.add_threshold = add_threshold
        self.remove_threshold = remove_threshold
        self.margin = margin

    def audit(
        self,
        question: str,
        documents: list[Document],
        answer: str,
    ) -> CitationAuditResult:
        del question  # reserved for future question-aware scoring
        profiles = [
            _source_profile(index, document)
            for index, document in enumerate(documents, start=1)
        ]
        weights = _idf_weights(profiles)
        valid_ids = {index for index in range(1, len(profiles) + 1)}
        claims: list[ClaimAudit] = []
        for _, _, sentence in _sentence_spans(answer or ""):
            features = _claim_features(sentence)
            if not features.factual:
                continue
            scores = {
                index: _support_score(features, profile, weights)
                for index, profile in enumerate(profiles, start=1)
            }
            best_index = max(scores, key=scores.get) if scores else None
            best_score = scores.get(best_index, 0.0) if best_index else 0.0
            supported: list[int] = []
            unsupported: list[int] = []
            invalid: list[int] = []
            for citation in features.citations:
                if citation not in valid_ids:
                    invalid.append(citation)
                elif scores.get(citation, 0.0) >= self.keep_threshold:
                    supported.append(citation)
                else:
                    unsupported.append(citation)
            claims.append(
                ClaimAudit(
                    text=sentence.strip(),
                    citations=features.citations,
                    supported_citations=supported,
                    unsupported_citations=unsupported,
                    invalid_citations=invalid,
                    best_source=(
                        f"S{best_index}" if best_index is not None else None
                    ),
                    best_score=best_score,
                    factual=features.factual,
                    support_threshold=self.replace_threshold,
                    citation_candidate=best_score >= self.add_threshold,
                )
            )
        return CitationAuditResult(
            claims=claims,
            totals=_audit_totals(claims),
        )

    def repair(
        self,
        question: str,
        documents: list[Document],
        answer: str,
        answer_language: str = "中文",
    ) -> CitationRepairResult:
        del answer_language  # citation edits do not change language
        original = answer or ""
        audit = self.audit(question, documents, original)
        if not audit.claims:
            return self._result(
                documents,
                original,
                original,
                audit,
                [],
                False,
                False,
                _unsupported_claims(audit),
            )

        profiles = [
            _source_profile(index, document)
            for index, document in enumerate(documents, start=1)
        ]
        weights = _idf_weights(profiles)
        valid_ids = {index for index in range(1, len(profiles) + 1)}
        edits_by_span: list[tuple[int, int, str]] = []
        edits: list[dict[str, Any]] = []
        edit_count = 0

        for start, end, sentence in _sentence_spans(original):
            features = _claim_features(sentence)
            if not features.factual:
                continue
            scores = {
                index: _support_score(features, profile, weights)
                for index, profile in enumerate(profiles, start=1)
            }

            replace_map: dict[int, int] = {}
            remove_ids: set[int] = set()
            keep_ids: set[int] = set()
            invalid_ids = [
                citation
                for citation in features.citations
                if citation not in valid_ids
            ]
            for citation in features.citations:
                if citation in valid_ids:
                    keep_ids.add(citation)

            add_ids: set[int] = set()
            if invalid_ids:
                candidate = self._exact_add_candidate(
                    features, profiles, scores
                )
                if candidate is not None:
                    for citation in invalid_ids:
                        replace_map[citation] = candidate
                else:
                    remove_ids.update(invalid_ids)
            elif not features.citations:
                candidate = self._exact_add_candidate(
                    features, profiles, scores
                )
                if candidate is not None and _needs_citation(features):
                    add_ids.add(candidate)

            if not replace_map and not remove_ids and not add_ids:
                continue

            new_sentence = sentence
            if replace_map:
                new_sentence = CITATION_PATTERN.sub(
                    lambda match: (
                        f"[S{replace_map[int(match.group(1))]}]"
                        if int(match.group(1)) in replace_map
                        else match.group(0)
                    ),
                    new_sentence,
                )
            if remove_ids:
                new_sentence = CITATION_PATTERN.sub(
                    lambda match: (
                        ""
                        if int(match.group(1)) in remove_ids
                        else match.group(0)
                    ),
                    new_sentence,
                )
            for citation in sorted(add_ids):
                new_sentence = _trailing_insert(new_sentence, f"[S{citation}]")
            new_sentence = _clean_sentence(new_sentence)

            if new_sentence == sentence:
                continue
            edit_count += len(replace_map) + len(remove_ids) + len(add_ids)
            if edit_count > self.max_edits:
                break
            edits_by_span.append((start, end, new_sentence))
            edits.append(
                {
                    "claim": sentence.strip(),
                    "replace": {
                        f"S{source}": f"S{target}"
                        for source, target in replace_map.items()
                    },
                    "remove": [f"S{value}" for value in sorted(remove_ids)],
                    "add": [f"S{value}" for value in sorted(add_ids)],
                }
            )

        if not edits_by_span:
            return self._result(
                documents,
                original,
                original,
                audit,
                [],
                False,
                False,
                _unsupported_claims(audit),
            )

        repaired = original
        for start, end, sentence in sorted(
            edits_by_span, key=lambda item: item[0], reverse=True
        ):
            repaired = repaired[:start] + sentence + repaired[end:]

        cited = {int(value) for value in CITATION_PATTERN.findall(repaired)}
        if not repaired.strip() or not cited <= valid_ids:
            return self._result(
                documents,
                original,
                original,
                audit,
                edits,
                True,
                True,
                _unsupported_claims(audit),
            )

        return self._result(
            documents,
            repaired,
            original,
            audit,
            edits,
            True,
            False,
            _unsupported_claims(audit),
        )

    def _exact_add_candidate(
        self,
        claim: ClaimFeatures,
        profiles: list[SourceProfile],
        scores: dict[int, float],
    ) -> int | None:
        """Return a source only when the claim has a strong exact signal.

        v6.1 is deliberately conservative: it fixes invalid IDs and fills
        citations only when a number, a non-generic identifier, or a quoted
        string matches a single source. Wrong-but-valid citations are left for
        the LLM verifier stage.
        """
        numbers = claim.numbers
        identifiers = {
            value
            for value in claim.identifiers
            if value not in GENERIC_IDENTIFIERS
        }
        quotes = _quoted_strings(claim.text)
        if not numbers and not identifiers and not quotes:
            return None

        candidates: list[int] = []
        for index, profile in enumerate(profiles, start=1):
            if scores.get(index, 0.0) < self.keep_threshold:
                continue
            if numbers and not numbers <= profile.numbers:
                continue
            if identifiers and not identifiers <= profile.identifiers:
                continue
            if quotes:
                content = profile.document.page_content.lower()
                if not all(quote in content for quote in quotes):
                    continue
            candidates.append(index)

        if len(candidates) == 1:
            return candidates[0]
        if len(candidates) > 1:
            ranked = sorted(
                candidates,
                key=lambda index: scores.get(index, 0.0),
                reverse=True,
            )
            # Near-duplicate documentation pages often contain the same API
            # name and score identically. In that case the top-ranked source is
            # an acceptable citation target; a clear winner is also accepted.
            if scores.get(ranked[0], 0.0) >= 0.70:
                return ranked[0]
        return None

    def _result(
        self,
        documents: list[Document],
        answer: str,
        original: str,
        audit: CitationAuditResult,
        edits: list[dict[str, Any]],
        repaired: bool,
        fallback: bool,
        unsupported_claims: list[str],
    ) -> CitationRepairResult:
        citation_map = {
            f"S{index}": {
                "title": document.metadata.get("title"),
                "url": document.metadata.get("url"),
                "doc_id": document.metadata.get("doc_id"),
                "content_hash": document.metadata.get("content_hash"),
            }
            for index, document in enumerate(documents, start=1)
        }
        return CitationRepairResult(
            answer=answer,
            original_answer=original,
            audit=audit,
            edits=edits,
            repaired=repaired,
            fallback=fallback,
            unsupported_claims=unsupported_claims,
            citation_map=citation_map,
        )


def _needs_citation(claim: ClaimFeatures) -> bool:
    return bool(
        claim.numbers
        or claim.identifiers
        or HIGH_RISK_PATTERN.search(claim.text)
        or CITATION_PATTERN.search(claim.text)
    )


def _unsupported_claims(audit: CitationAuditResult) -> list[str]:
    return [
        claim.text
        for claim in audit.claims
        if claim.factual and not claim.has_any_support
    ]


def _audit_totals(claims: list[ClaimAudit]) -> dict[str, Any]:
    total_claims = len(claims)
    citations = sum(len(claim.citations) for claim in claims)
    supported = sum(len(claim.supported_citations) for claim in claims)
    unsupported = sum(len(claim.unsupported_citations) for claim in claims)
    invalid = sum(len(claim.invalid_citations) for claim in claims)
    claims_with_citation = sum(1 for claim in claims if claim.citations)
    claims_with_supported = sum(
        1 for claim in claims if claim.has_supported_citation
    )
    claims_without_citation = total_claims - claims_with_citation
    claims_missing_citation = sum(
        1 for claim in claims if not claim.citations and claim.citation_candidate
    )
    claims_without_support = sum(
        1 for claim in claims if not claim.has_any_support
    )
    precision = supported / citations if citations else 0.0
    recall = claims_with_supported / total_claims if total_claims else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "claims": total_claims,
        "citations": citations,
        "supported_citations": supported,
        "unsupported_citations": unsupported,
        "invalid_citations": invalid,
        "claims_with_citation": claims_with_citation,
        "claims_with_supported_citation": claims_with_supported,
        "claims_without_citation": claims_without_citation,
        "claims_missing_citation": claims_missing_citation,
        "claims_without_any_support": claims_without_support,
        "citation_precision": precision,
        "citation_recall": recall,
        "citation_f1": f1,
        "invalid_citation_rate": invalid / citations if citations else 0.0,
        "missing_citation_rate": (
            claims_missing_citation / total_claims if total_claims else 0.0
        ),
        "unsupported_claim_rate": (
            claims_without_support / total_claims if total_claims else 0.0
        ),
    }
