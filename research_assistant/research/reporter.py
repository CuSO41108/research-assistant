import re

from research_assistant.llm import LLMClient
from research_assistant.research.evidence import evidence_to_context, format_source_link
from research_assistant.runtime.state import ResearchState
from research_assistant.schemas import EvidenceItem, Message, ResearchPlan


class ResearchReporter:
    def __init__(
        self,
        llm: LLMClient,
        max_chars_per_evidence: int = 1200,
    ) -> None:
        self.llm = llm
        self.max_chars_per_evidence = max_chars_per_evidence

    def write_report(
        self,
        plan: ResearchPlan,
        evidence: list[EvidenceItem],
        notes: list[str] | None = None,
    ) -> str:
        notes = notes or []
        messages = [
            Message(
                role="system",
                content=(
                    "You are a careful research assistant. Write a concise "
                    "Chinese research brief grounded only in the evidence. "
                    "Use bracket citations like [1] and [2]. If evidence is "
                    "weak or missing, say so. Do not invent sources. Do not "
                    "write the final source list; it will be appended."
                ),
            ),
            Message(
                role="user",
                content=self._build_report_prompt(plan, evidence, notes),
            ),
        ]

        try:
            report = self.llm.complete(messages).strip()
        except Exception:
            report = ""
        if self._looks_unusable(report):
            report = self._fallback_report(plan, evidence, notes)

        report = self._remove_unsupported_citations(report, len(evidence))
        return self._append_sources(report, evidence)

    def write_final_report(self, state: ResearchState) -> str:
        messages = [
            Message(
                role="system",
                content=(
                    "You are writing the final report for a stateful research agent. "
                    "Use only the supplied claims and evidence. The report must be "
                    "in Chinese and must contain exactly these section headings: "
                    "# 研究报告, ## Claims, ## Sources, ## Limitations."
                ),
            ),
            Message(role="user", content=self._build_final_report_prompt(state)),
        ]

        try:
            report = self.llm.complete(messages).strip()
        except Exception:
            report = ""
        if self._looks_unusable(report) or not self._has_required_final_sections(report):
            return self._fallback_final_report(state)

        report = self._with_normalized_sources(report, state.evidence)
        return self._with_nonempty_limitations(report, state)

    def fallback_final_report(self, state: ResearchState) -> str:
        return self._fallback_final_report(state)

    def _build_report_prompt(
        self,
        plan: ResearchPlan,
        evidence: list[EvidenceItem],
        notes: list[str],
    ) -> str:
        note_text = "\n".join(f"- {note}" for note in notes) or "- None"
        question_text = "\n".join(f"- {question}" for question in plan.questions)
        return (
            f"Research topic: {plan.topic}\n\n"
            f"Research brief:\n{plan.brief}\n\n"
            f"Subquestions:\n{question_text}\n\n"
            f"Notes:\n{note_text}\n\n"
            f"{evidence_to_context(evidence, self.max_chars_per_evidence)}\n\n"
            "Write in this structure:\n"
            "# 研究简报\n"
            "## 结论摘要\n"
            "## 关键发现\n"
            "## 证据不足与限制\n"
        )

    def _build_final_report_prompt(self, state: ResearchState) -> str:
        claims = "\n".join(
            f"- {claim.text} evidence={claim.evidence_ids} confidence={claim.confidence}"
            for claim in state.claims
        ) or "- None"
        gaps = "\n".join(
            f"- {gap.question}: {gap.reason} ({gap.status})"
            for gap in state.gaps
        ) or "- None"
        conflicts = "\n".join(
            f"- {conflict.description} evidence={conflict.evidence_ids}"
            for conflict in state.conflicts
        ) or "- None"
        return (
            f"Topic:\n{state.topic}\n\n"
            f"Claims:\n{claims}\n\n"
            f"Gaps:\n{gaps}\n\n"
            f"Conflicts:\n{conflicts}\n\n"
            f"{evidence_to_context(state.evidence, self.max_chars_per_evidence)}\n\n"
            "Write the final report. Every claim must cite evidence ids like [1]. "
            "The Sources section must list source links for all cited evidence. "
            "The Limitations section must mention unresolved gaps or weak evidence."
        )

    def _fallback_report(
        self,
        plan: ResearchPlan,
        evidence: list[EvidenceItem],
        notes: list[str],
    ) -> str:
        lines = [
            "# 研究简报",
            "",
            "## 结论摘要",
            f"本次研究主题是：{plan.topic}。",
            "",
            "## 关键发现",
        ]

        if evidence:
            for item in evidence:
                snippet = item.text.replace("\n", " ").strip()
                if len(snippet) > 220:
                    snippet = f"{snippet[:220].rstrip()}..."
                lines.append(f"- {snippet} [{item.id}]")
        else:
            lines.append("- 没有从本地资料中检索到可用证据，暂时不能给出可靠结论。")

        lines.extend(["", "## 证据不足与限制"])
        if notes:
            lines.extend(f"- {note}" for note in notes)
        else:
            lines.append("- 当前结论只基于本地资料检索结果，覆盖范围有限。")
        return "\n".join(lines)

    def _append_sources(
        self,
        report: str,
        evidence: list[EvidenceItem],
    ) -> str:
        if not evidence:
            return f"{report.rstrip()}\n"

        lines = [report.rstrip(), "", "## 引用来源"]
        for item in evidence:
            snippet = item.text.replace("\n", " ").strip()
            if len(snippet) > 180:
                snippet = f"{snippet[:180].rstrip()}..."
            lines.append(
                f"[{item.id}] {format_source_link(item.source)} - {snippet}"
            )
        return "\n".join(lines)

    def _fallback_final_report(self, state: ResearchState) -> str:
        lines = ["# 研究报告", "", "## Claims"]
        if state.claims:
            for claim in state.claims:
                citations = "".join(f" [{evidence_id}]" for evidence_id in claim.evidence_ids)
                lines.append(
                    f"- {claim.text}{citations} "
                    f"(confidence: {claim.confidence})"
                )
        elif state.evidence:
            for item in state.evidence:
                snippet = item.text.replace("\n", " ").strip()
                if len(snippet) > 180:
                    snippet = f"{snippet[:180].rstrip()}..."
                lines.append(f"- {snippet} [{item.id}] (confidence: low)")
        else:
            lines.append("- 没有足够证据形成可靠 claim。")

        lines.extend(["", "## Sources"])
        if state.evidence:
            for item in state.evidence:
                snippet = item.text.replace("\n", " ").strip()
                if len(snippet) > 180:
                    snippet = f"{snippet[:180].rstrip()}..."
                lines.append(
                    f"[{item.id}] {format_source_link(item.source)} - {snippet}"
                )
        else:
            lines.append("- No sources collected.")

        lines.extend(["", "## Limitations"])
        open_gaps = state.open_gaps()
        if open_gaps:
            for gap in open_gaps:
                lines.append(f"- {gap.question}: {gap.reason}")
        else:
            lines.append("- 当前报告仅基于本地资料和已选证据，覆盖范围有限。")

        return "\n".join(lines)

    def _with_normalized_sources(
        self,
        report: str,
        evidence: list[EvidenceItem],
    ) -> str:
        source_section = self._source_section(evidence)
        if "## Sources" not in report:
            return f"{report.rstrip()}\n\n{source_section}"

        return re.sub(
            r"## Sources\s*.*?(?=\n## |\Z)",
            source_section,
            report,
            flags=re.S,
        ).rstrip()

    def _with_nonempty_limitations(
        self,
        report: str,
        state: ResearchState,
    ) -> str:
        limitation_text = self._limitations_text(state)
        if "## Limitations" not in report:
            return f"{report.rstrip()}\n\n## Limitations\n{limitation_text}"

        match = re.search(r"## Limitations\s*(.*?)(?=\n## |\Z)", report, re.S)
        if match and match.group(1).strip():
            return report

        return re.sub(
            r"## Limitations\s*(?=\n## |\Z)",
            f"## Limitations\n{limitation_text}\n",
            report,
            flags=re.S,
        ).rstrip()

    def _limitations_text(self, state: ResearchState) -> str:
        open_gaps = state.open_gaps()
        if open_gaps:
            return "\n".join(
                f"- {gap.question}: {gap.reason}" for gap in open_gaps
            )

        return (
            "- 当前结论仅基于本地资料库和已选证据；如果资料库覆盖不完整，"
            "结论仍需要补充来源验证。"
        )

    def _source_section(self, evidence: list[EvidenceItem]) -> str:
        lines = ["## Sources"]
        if not evidence:
            lines.append("- No sources collected.")
            return "\n".join(lines)

        for item in evidence:
            snippet = item.text.replace("\n", " ").strip()
            if len(snippet) > 180:
                snippet = f"{snippet[:180].rstrip()}..."
            lines.append(
                f"[{item.id}] {format_source_link(item.source)} - {snippet}"
            )
        return "\n".join(lines)

    def _remove_unsupported_citations(self, report: str, evidence_count: int) -> str:
        if evidence_count <= 0:
            return re.sub(r"\[\d+\]", "", report)

        def replace(match: re.Match[str]) -> str:
            value = int(match.group(1))
            if 1 <= value <= evidence_count:
                return match.group(0)
            return ""

        return re.sub(r"\[(\d+)\]", replace, report)

    def _looks_unusable(self, report: str) -> bool:
        if not report:
            return True
        markers = [
            "LLM adapter is not wired",
            "LLM request failed:",
        ]
        return any(marker in report for marker in markers)

    def _has_required_final_sections(self, report: str) -> bool:
        required = ["# 研究报告", "## Claims", "## Sources", "## Limitations"]
        return all(section in report for section in required)
