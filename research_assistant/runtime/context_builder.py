from research_assistant.memory.long_term import LongTermMemory
from research_assistant.memory.short_term import ShortTermMemory
from research_assistant.research.evidence import evidence_to_context
from research_assistant.runtime.state import ResearchState
from research_assistant.schemas import Message


class RuntimeContextBuilder:
    def __init__(
        self,
        max_evidence_items: int = 8,
        max_tool_history_items: int = 5,
        max_memory_items: int = 3,
        max_evidence_chars: int = 1200,
    ) -> None:
        self.max_evidence_items = max_evidence_items
        self.max_tool_history_items = max_tool_history_items
        self.max_memory_items = max_memory_items
        self.max_evidence_chars = max_evidence_chars

    def build(
        self,
        state: ResearchState,
        short_term_memory: ShortTermMemory,
        long_term_memory: LongTermMemory | None = None,
    ) -> list[Message]:
        return [
            Message(role="system", content=self._system_prompt()),
            *short_term_memory.recent()[-4:],
            Message(
                role="user",
                content=self._state_prompt(state, long_term_memory),
            ),
        ]

    def _system_prompt(self) -> str:
        return (
            "You are the action router for a stateful research agent. "
            "Decide exactly one next action based on the current research state. "
            "Return only JSON with keys: thought, action, arguments, reason.\n\n"
            "Allowed actions:\n"
            "- search_docs: search local documents. arguments: {\"query\": str, \"top_k\": int}\n"
            "- read_file: read a full local source file. arguments: {\"path\": str}\n"
            "- critique_evidence: inspect whether evidence supports the topic. arguments: {}\n"
            "- refine_query: add or improve subquestions/search queries. arguments: {\"queries\": [str]}\n"
            "- write_claims: extract claims from evidence. arguments: {\"claims\": [{\"text\": str, \"evidence_ids\": [int], \"confidence\": str}]}\n"
            "- finish: write the final report. arguments: {}\n\n"
            "Do not finish if evidence is empty, claims are unsupported, or gaps remain important. "
            "When evidence is weak, search or refine queries before finishing."
        )

    def _state_prompt(
        self,
        state: ResearchState,
        long_term_memory: LongTermMemory | None,
    ) -> str:
        sections = [
            f"Topic:\n{state.topic}",
            self._plan_section(state),
            self._claims_section(state),
            self._gaps_section(state),
            self._conflicts_section(state),
            self._history_section(state),
            self._evidence_section(state),
            self._memory_section(state, long_term_memory),
            self._next_actions_section(state),
        ]
        return "\n\n".join(section for section in sections if section)

    def _plan_section(self, state: ResearchState) -> str:
        brief = state.plan.brief if state.plan else ""
        questions = state.subquestions or (state.plan.questions if state.plan else [])
        question_text = "\n".join(f"- {question}" for question in questions) or "- None"
        return f"Current plan:\nBrief: {brief}\nSubquestions:\n{question_text}"

    def _claims_section(self, state: ResearchState) -> str:
        if not state.claims:
            return "Claims:\n- None yet"

        lines = ["Claims:"]
        for claim in state.claims:
            evidence_ids = ", ".join(str(item) for item in claim.evidence_ids) or "none"
            lines.append(
                f"- {claim.text} | evidence=[{evidence_ids}] | confidence={claim.confidence}"
            )
        return "\n".join(lines)

    def _gaps_section(self, state: ResearchState) -> str:
        gaps = state.open_gaps()
        if not gaps:
            return "Open gaps:\n- None recorded"
        return "\n".join(
            ["Open gaps:"]
            + [f"- {gap.question}: {gap.reason}" for gap in gaps]
        )

    def _conflicts_section(self, state: ResearchState) -> str:
        if not state.conflicts:
            return "Conflicts:\n- None recorded"
        return "\n".join(
            ["Conflicts:"]
            + [
                f"- {conflict.description} | evidence={conflict.evidence_ids}"
                for conflict in state.conflicts
            ]
        )

    def _history_section(self, state: ResearchState) -> str:
        history = state.tool_history[-self.max_tool_history_items :]
        if not history:
            return "Recent actions:\n- None"

        lines = ["Recent actions:"]
        for record in history:
            status = "ok" if record.ok else f"error={record.error}"
            lines.append(
                f"- step={record.step} action={record.action} {status} "
                f"args={record.arguments} observation={record.observation[:240]}"
            )
        return "\n".join(lines)

    def _evidence_section(self, state: ResearchState) -> str:
        evidence = state.evidence[: self.max_evidence_items]
        return evidence_to_context(evidence, self.max_evidence_chars)

    def _memory_section(
        self,
        state: ResearchState,
        long_term_memory: LongTermMemory | None,
    ) -> str:
        if long_term_memory is None:
            return "Long-term memory:\n- Not configured"

        matches = long_term_memory.search(state.topic, top_k=self.max_memory_items)
        if not matches:
            return "Long-term memory:\n- No relevant records"

        lines = ["Long-term memory:"]
        for match in matches:
            text = str(match.get("text", match))[:240]
            lines.append(f"- {text}")
        return "\n".join(lines)

    def _next_actions_section(self, state: ResearchState) -> str:
        if not state.next_actions:
            return "Suggested next actions:\n- Decide based on state"
        return "\n".join(
            ["Suggested next actions:"]
            + [f"- {action}" for action in state.next_actions]
        )
