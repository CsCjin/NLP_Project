"""Unit checks for the bounded Draft-Critic loop (no LLM/GPU required)."""

from __future__ import annotations

import json

from my_rag.core.draft_critic import (
    DraftCriticLoop,
    parse_critique,
    rule_critique,
)


class FakeChain:
    def __init__(self, response: str) -> None:
        self.response = response

    def invoke(self, _: dict) -> str:
        return self.response


def make_loop(
    *,
    critique: str = '{"verdict": "accept"}',
    revised: str = "修订答案 [S1]",
    choice: str = "B",
    trigger: str = "always",
    use_selector: bool = False,
) -> DraftCriticLoop:
    loop = DraftCriticLoop.__new__(DraftCriticLoop)
    loop.critic_chain = FakeChain(critique)
    loop.revise_chain = FakeChain(revised)
    loop.select_chain = FakeChain(choice)
    loop.max_rounds = 1
    loop.use_llm_critic = True
    loop.trigger = trigger
    loop.use_selector = use_selector
    return loop


def test_parse_critique_accepts_json_and_fences() -> None:
    raw = json.dumps(
        {
            "verdict": "revise",
            "issues": [
                {
                    "type": "citation",
                    "severity": "blocking",
                    "detail": "missing citation",
                }
            ],
            "missing_evidence": ["API signature"],
            "unsupported_claims": ["default value"],
        }
    )
    critique = parse_critique(f"```json\n{raw}\n```")
    assert critique.verdict == "revise"
    assert len(critique.issues) == 1
    assert critique.blocking_issues
    assert critique.missing_evidence == ["API signature"]
    assert critique.unsupported_claims == ["default value"]


def test_parse_critique_falls_back_to_accept() -> None:
    critique = parse_critique("not json")
    assert critique.verdict == "accept"
    assert critique.issues == []


def test_rule_critique_valid_citation_passes() -> None:
    critique = rule_critique("答案 [S1]", "[S1] 内容", "中文")
    assert not critique.blocking_issues
    assert critique.verdict == "accept"


def test_rule_critique_invalid_citation_blocks() -> None:
    critique = rule_critique("答案 [S2]", "[S1] 内容", "中文")
    assert critique.blocking_issues
    assert critique.verdict == "revise"


def test_rule_critique_missing_citation_is_warning() -> None:
    critique = rule_critique("答案没有引用", "[S1] 内容", "中文")
    assert not critique.blocking_issues
    assert any(issue.type == "citation" for issue in critique.issues)


def test_rule_critique_language_mismatch_blocks() -> None:
    critique = rule_critique("English answer [S1]", "[S1] 内容", "中文")
    assert any(issue.type == "language" for issue in critique.blocking_issues)


def test_should_trigger_modes() -> None:
    assert make_loop(trigger="always").should_trigger(None, "hello", "") is True
    assert make_loop(trigger="never").should_trigger(None, "hello", "") is False
    auto = make_loop(trigger="auto")
    assert auto.should_trigger("graphrag", "hello", "") is True
    assert auto.should_trigger("default", "有什么区别", "") is True
    assert auto.should_trigger("default", "hello", "") is False


def test_run_accepts_without_revision() -> None:
    loop = make_loop()
    result = loop.run(
        question="q",
        context="[S1] 内容",
        draft="初稿 [S1]",
        answer_language="中文",
    )
    assert result.answer == "初稿 [S1]"
    assert result.revision_rounds == 0
    assert result.critic_accepted is True


def test_run_revises_when_critique_requires_it() -> None:
    loop = make_loop(
        critique='{"verdict": "revise", "issues": []}',
        revised="修订答案 [S1]",
    )
    result = loop.run(
        question="q",
        context="[S1] 内容",
        draft="初稿 [S1]",
        answer_language="中文",
    )
    assert result.answer == "修订答案 [S1]"
    assert result.revision_rounds == 1
    assert result.revised is True
    assert result.fallback_to_draft is False


def test_run_selector_can_keep_draft() -> None:
    loop = make_loop(
        critique='{"verdict": "revise", "issues": []}',
        revised="修订答案 [S1]",
        choice="A",
        use_selector=True,
    )
    result = loop.run(
        question="q",
        context="[S1] 内容",
        draft="初稿 [S1]",
        answer_language="中文",
    )
    assert result.answer == "初稿 [S1]"
    assert result.revision_rounds == 1
    assert result.fallback_to_draft is True
    assert result.selected_draft is True


def test_run_falls_back_when_revision_breaks_citation_guard() -> None:
    loop = make_loop(
        critique='{"verdict": "revise", "issues": []}',
        revised="修订答案 [S9]",
    )
    result = loop.run(
        question="q",
        context="[S1] 内容",
        draft="初稿 [S1]",
        answer_language="中文",
    )
    assert result.answer == "初稿 [S1]"
    assert result.revision_rounds == 1
    assert result.fallback_to_draft is True
    assert result.rule_guard_passed is False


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
