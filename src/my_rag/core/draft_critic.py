"""Bounded Draft-Critic-Reviser loop for the final RAG answer."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from langchain_core.language_models import BaseLanguageModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

CITATION_PATTERN = re.compile(r"\[S(\d+)\]")
CHINESE_PATTERN = re.compile(r"[\u4e00-\u9fff]")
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

CRITIC_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你是严格的 RAG 答案评审。只依据给定上下文判断，不使用外部知识。\n"
            "只输出 JSON，不要 Markdown 代码块，不要解释。\n"
            "JSON schema：\n"
            "{\n"
            '  "verdict": "accept|revise|reject",\n'
            '  "issues": [\n'
            "    {\n"
            '      "type": "unsupported_claim|missing_detail|citation|language|refusal|other",\n'
            '      "severity": "blocking|warning",\n'
            '      "detail": "具体问题",\n'
            '      "evidence": "S1 或空",\n'
            '      "fix": "建议如何改"\n'
            "    }\n"
            "  ],\n"
            '  "missing_evidence": ["context 缺少什么"],\n'
            '  "unsupported_claims": ["初稿中 context 不支持的结论"],\n'
            '  "citation_issues": ["引用问题"]\n'
            "}\n"
            "规则：\n"
            "1. 最多 3 个 issue。\n"
            "2. 没有 blocking 问题时 verdict 必须为 accept。\n"
            "3. context 不足时建议拒答，不要要求模型补充外部事实。\n"
            "4. 不要因为措辞风格提出 issue。\n"
            "5. 不要引用参考答案；只使用给定 context。",
        ),
        (
            "human",
            "问题：\n{{question}}\n\n"
            "上下文：\n{{context}}\n\n"
            "初稿：\n{{draft}}\n\n"
            "回答语言：{{answer_language}}",
        ),
    ],
    template_format="mustache",
)

REVISE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你是 RAG 答案修订器。只根据给定上下文修订初稿，不添加新事实。\n"
            "只修复 critique 指出的问题；保留正确内容、引用和结构。\n"
            "如果 critique 指出 context 证据不足，应明确拒答或降低确定性，不要编造。\n"
            "保持回答语言：{answer_language}。\n"
            "代码、API 名称、参数名、命令和 URL 保持原样。\n"
            "只输出修订后的最终答案，不要输出解释。",
        ),
        (
            "human",
            "问题：\n{question}\n\n"
            "上下文：\n{context}\n\n"
            "初稿：\n{draft}\n\n"
            "critique：\n{critique}\n\n"
            "请输出修订后的答案。",
        ),
    ]
)

SELECT_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你是 RAG 答案选择器。比较 A（初稿）和 B（修订稿），"
            "只依据给定上下文，选择事实更准确、证据更充分、引用更可靠的一份。\n"
            "如果两者接近，优先选择更简洁、没有新增无依据内容的一份。\n"
            "只输出一个大写字母 A 或 B，不要解释。",
        ),
        (
            "human",
            "问题：\n{question}\n\n"
            "上下文：\n{context}\n\n"
            "A（初稿）：\n{draft}\n\n"
            "B（修订稿）：\n{revised}\n\n"
            "选择 A 还是 B？",
        ),
    ]
)


@dataclass
class CritiqueIssue:
    type: str
    severity: str
    detail: str = ""
    evidence: str = ""
    fix: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "type": self.type,
            "severity": self.severity,
            "detail": self.detail,
            "evidence": self.evidence,
            "fix": self.fix,
        }


@dataclass
class Critique:
    verdict: str = "accept"
    issues: list[CritiqueIssue] = field(default_factory=list)
    missing_evidence: list[str] = field(default_factory=list)
    unsupported_claims: list[str] = field(default_factory=list)
    citation_issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "issues": [issue.to_dict() for issue in self.issues],
            "missing_evidence": list(self.missing_evidence),
            "unsupported_claims": list(self.unsupported_claims),
            "citation_issues": list(self.citation_issues),
        }

    @property
    def blocking_issues(self) -> list[CritiqueIssue]:
        return [
            issue
            for issue in self.issues
            if issue.severity == "blocking"
        ]


@dataclass
class LoopResult:
    answer: str
    draft: str
    critique: Critique | None = None
    revision_rounds: int = 0
    critic_accepted: bool = True
    rule_guard_passed: bool = True
    revised: bool = False
    fallback_to_draft: bool = False
    selected_draft: bool = False


def parse_critique(text: str) -> Critique:
    value = (text or "").strip()
    value = re.sub(r"^```(?:json)?\s*|\s*```$", "", value, flags=re.I)
    start = value.find("{")
    end = value.rfind("}")
    if start >= 0 and end > start:
        value = value[start : end + 1]
    try:
        payload = json.loads(value)
    except Exception:
        return Critique(verdict="accept")
    if not isinstance(payload, dict):
        return Critique(verdict="accept")

    issues: list[CritiqueIssue] = []
    for item in payload.get("issues") or []:
        if not isinstance(item, dict):
            continue
        severity = str(item.get("severity") or "warning").lower()
        if severity not in {"blocking", "warning"}:
            severity = "warning"
        issues.append(
            CritiqueIssue(
                type=str(item.get("type") or "other"),
                severity=severity,
                detail=str(item.get("detail") or ""),
                evidence=str(item.get("evidence") or ""),
                fix=str(item.get("fix") or ""),
            )
        )
        if len(issues) >= 3:
            break
    verdict = str(payload.get("verdict") or "accept").lower()
    if verdict not in {"accept", "revise", "reject"}:
        verdict = "accept"
    return Critique(
        verdict=verdict,
        issues=issues,
        missing_evidence=[
            str(value)
            for value in (payload.get("missing_evidence") or [])
            if str(value).strip()
        ],
        unsupported_claims=[
            str(value)
            for value in (payload.get("unsupported_claims") or [])
            if str(value).strip()
        ],
        citation_issues=[
            str(value)
            for value in (payload.get("citation_issues") or [])
            if str(value).strip()
        ],
    )


def rule_critique(
    draft: str,
    context: str,
    answer_language: str,
) -> Critique:
    issues: list[CritiqueIssue] = []
    if not (draft or "").strip():
        issues.append(
            CritiqueIssue(
                type="other",
                severity="blocking",
                detail="empty answer",
            )
        )

    valid_ids = {
        int(value)
        for value in CITATION_PATTERN.findall(context or "")
    }
    if valid_ids:
        for value in CITATION_PATTERN.findall(draft or ""):
            if int(value) not in valid_ids:
                issues.append(
                    CritiqueIssue(
                        type="citation",
                        severity="blocking",
                        detail=f"citation S{value} does not exist",
                        fix="remove or replace the invalid citation",
                    )
                )
                break
    if not REFUSAL_PATTERN.search(draft or "") and not CITATION_PATTERN.search(
        draft or ""
    ):
        issues.append(
            CritiqueIssue(
                type="citation",
                severity="warning",
                detail="answer has no source citation",
                fix="add [S1]-style citations where possible",
            )
        )

    chinese_chars = len(CHINESE_PATTERN.findall(draft or ""))
    non_space = len(re.sub(r"\s", "", draft or ""))
    ratio = chinese_chars / max(non_space, 1)
    language_ok = (
        chinese_chars >= 2
        if answer_language == "中文"
        else ratio < 0.05
    )
    if not language_ok:
        issues.append(
            CritiqueIssue(
                type="language",
                severity="blocking",
                detail="answer language does not match the question",
                fix=f"rewrite in {answer_language}",
            )
        )
    return Critique(verdict="revise" if issues else "accept", issues=issues)


class DraftCriticLoop:
    def __init__(
        self,
        llm: BaseLanguageModel,
        max_rounds: int = 1,
        use_llm_critic: bool = True,
        trigger: str = "always",
        use_selector: bool = False,
    ) -> None:
        self.critic_chain = CRITIC_PROMPT | llm | StrOutputParser()
        self.revise_chain = REVISE_PROMPT | llm | StrOutputParser()
        self.select_chain = SELECT_PROMPT | llm | StrOutputParser()
        self.max_rounds = max(0, max_rounds)
        self.use_llm_critic = use_llm_critic
        self.trigger = trigger
        self.use_selector = use_selector

    def should_trigger(
        self,
        route: str | None,
        question: str,
        draft: str,
    ) -> bool:
        if self.trigger == "always":
            return True
        if self.trigger == "never":
            return False
        # auto: focus on relationship/multi-hop questions and risky answers.
        if route == "graphrag":
            return True
        if REFUSAL_PATTERN.search(draft or ""):
            return True
        return bool(
            re.search(
                r"关系|区别|对比|为什么|流程|生命周期|如何配合|"
                r"difference|compare|why|relationship|lifecycle|"
                r"end[- ]to[- ]end",
                question,
                re.IGNORECASE,
            )
        )

    def run(
        self,
        question: str,
        context: str,
        draft: str,
        answer_language: str,
        route: str | None = None,
    ) -> LoopResult:
        rule = rule_critique(draft, context, answer_language)
        critique = rule
        if (
            self.use_llm_critic
            and self.max_rounds > 0
            and self.should_trigger(route, question, draft)
        ):
            try:
                raw = self.critic_chain.invoke(
                    {
                        "question": question,
                        "context": context,
                        "draft": draft,
                        "answer_language": answer_language,
                    }
                )
                llm_critique = parse_critique(raw)
                merged = Critique(
                    verdict=(
                        "revise"
                        if rule.blocking_issues
                        or llm_critique.verdict in {"revise", "reject"}
                        else "accept"
                    ),
                    issues=[*rule.issues, *llm_critique.issues][:3],
                    missing_evidence=llm_critique.missing_evidence,
                    unsupported_claims=llm_critique.unsupported_claims,
                    citation_issues=llm_critique.citation_issues,
                )
                critique = merged
            except Exception:
                critique = rule

        needs_revision = bool(
            critique.blocking_issues
            or critique.unsupported_claims
            or critique.missing_evidence
            or critique.verdict in {"revise", "reject"}
        )
        if not needs_revision:
            return LoopResult(
                answer=draft,
                draft=draft,
                critique=critique,
                revision_rounds=0,
                critic_accepted=critique.verdict == "accept",
                rule_guard_passed=not bool(rule.blocking_issues),
            )

        if self.max_rounds <= 0:
            return LoopResult(
                answer=draft,
                draft=draft,
                critique=critique,
                revision_rounds=0,
                critic_accepted=False,
                rule_guard_passed=not bool(rule.blocking_issues),
            )

        try:
            revised = self.revise_chain.invoke(
                {
                    "question": question,
                    "context": context,
                    "draft": draft,
                    "critique": json.dumps(
                        critique.to_dict(),
                        ensure_ascii=False,
                    ),
                    "answer_language": answer_language,
                }
            ).strip()
        except Exception:
            return LoopResult(
                answer=draft,
                draft=draft,
                critique=critique,
                revision_rounds=0,
                critic_accepted=False,
                rule_guard_passed=not bool(rule.blocking_issues),
                fallback_to_draft=True,
            )

        revised_rule = rule_critique(revised, context, answer_language)
        if revised_rule.blocking_issues:
            return LoopResult(
                answer=draft,
                draft=draft,
                critique=critique,
                revision_rounds=1,
                critic_accepted=False,
                rule_guard_passed=False,
                revised=True,
                fallback_to_draft=True,
            )
        if (
            self.use_selector
            and revised.strip()
            and revised.strip() != draft.strip()
        ):
            try:
                choice = self.select_chain.invoke(
                    {
                        "question": question,
                        "context": context,
                        "draft": draft,
                        "revised": revised,
                    }
                )
                match = re.search(r"\b([AB])\b", choice.upper())
                if match and match.group(1) == "A":
                    return LoopResult(
                        answer=draft,
                        draft=draft,
                        critique=critique,
                        revision_rounds=1,
                        critic_accepted=False,
                        rule_guard_passed=True,
                        revised=True,
                        fallback_to_draft=True,
                        selected_draft=True,
                    )
            except Exception:
                pass

        return LoopResult(
            answer=revised or draft,
            draft=draft,
            critique=critique,
            revision_rounds=1,
            critic_accepted=False,
            rule_guard_passed=True,
            revised=True,
        )
