"""Unit checks for claim-level citation audit and repair (no LLM/GPU)."""

from __future__ import annotations

from langchain_core.documents import Document

from my_rag.core.citation_repair import CitationRepairer


def make_documents() -> list[Document]:
    return [
        Document(
            page_content=(
                "LangChain supports init_chat_model with a temperature parameter. "
                "The default temperature is 0. Use ChatDeepSeek for DeepSeek models."
            ),
            metadata={"title": "Chat models", "url": "https://example.test/chat"},
        ),
        Document(
            page_content=(
                "LangGraph stream_mode supports updates, values, messages and "
                "custom modes. Use stream_mode='updates' to emit one event per step."
            ),
            metadata={"title": "Streaming", "url": "https://example.test/stream"},
        ),
    ]


def test_audit_supports_valid_citation() -> None:
    repairer = CitationRepairer()
    audit = repairer.audit(
        "q",
        make_documents(),
        "LangChain 使用 init_chat_model，默认 temperature 是 0 [S1]。",
    )
    assert audit.totals["claims"] == 1
    assert audit.totals["supported_citations"] == 1
    assert audit.totals["citation_precision"] == 1.0
    assert audit.totals["citation_recall"] == 1.0


def test_audit_detects_invalid_citation() -> None:
    repairer = CitationRepairer()
    audit = repairer.audit(
        "q",
        make_documents(),
        "LangChain 使用 init_chat_model [S9]。",
    )
    assert audit.totals["invalid_citations"] == 1
    assert audit.totals["citation_precision"] == 0.0


def test_audit_detects_missing_citation() -> None:
    repairer = CitationRepairer()
    audit = repairer.audit(
        "q",
        make_documents(),
        "LangChain 使用 init_chat_model，默认 temperature 是 0。",
    )
    assert audit.totals["claims"] == 1
    assert audit.totals["claims_missing_citation"] == 1
    assert audit.totals["missing_citation_rate"] == 1.0


def test_repair_leaves_valid_but_uncertain_citation() -> None:
    repairer = CitationRepairer()
    result = repairer.repair(
        "q",
        make_documents(),
        "LangChain 使用 init_chat_model [S2]。",
    )
    assert result.repaired is False
    assert "[S2]" in result.answer


def test_repair_removes_invalid_citation_without_evidence() -> None:
    repairer = CitationRepairer()
    result = repairer.repair(
        "q",
        make_documents(),
        "GPT-5 的价格是 100 美元 [S9]。",
    )
    assert "[S9]" not in result.answer
    assert result.unsupported_claims


def test_repair_removes_or_replaces_invalid_citation() -> None:
    repairer = CitationRepairer()
    result = repairer.repair(
        "q",
        make_documents(),
        "LangChain 使用 init_chat_model [S9]。",
    )
    assert result.repaired is True
    assert "[S9]" not in result.answer
    assert "[S1]" in result.answer


def test_repair_adds_missing_citation() -> None:
    repairer = CitationRepairer()
    result = repairer.repair(
        "q",
        make_documents(),
        "LangChain 使用 init_chat_model，默认 temperature 是 0。",
    )
    assert result.repaired is True
    assert "[S1]" in result.answer


def test_repair_leaves_valid_citation_even_when_rule_is_unsure() -> None:
    repairer = CitationRepairer()
    result = repairer.repair(
        "q",
        make_documents(),
        "GPT-5 的价格是 100 美元 [S1]。",
    )
    assert "[S1]" in result.answer
    assert result.unsupported_claims


def test_repair_keeps_code_blocks_unchanged() -> None:
    repairer = CitationRepairer()
    answer = (
        "```python\ninit_chat_model()\n```\n"
        "LangChain 使用 init_chat_model，默认 temperature 是 0 [S1]。"
    )
    result = repairer.repair("q", make_documents(), answer)
    assert "```python\ninit_chat_model()\n```" in result.answer


def test_repair_does_not_add_citation_to_generic_sentence() -> None:
    repairer = CitationRepairer()
    result = repairer.repair(
        "q",
        make_documents(),
        "这是一个简短的过渡说明。",
    )
    assert result.repaired is False
    assert result.answer == "这是一个简短的过渡说明。"


if __name__ == "__main__":
    tests = [
        value
        for name, value in sorted(globals().items())
        if name.startswith("test_") and callable(value)
    ]
    for test in tests:
        test()
        print(f"ok {test.__name__}")
    print(f"{len(tests)} checks passed")
