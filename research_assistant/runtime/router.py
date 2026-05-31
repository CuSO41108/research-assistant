from collections.abc import Sequence

from research_assistant.llm import LLMClient
from research_assistant.runtime.actions import AgentAction, parse_agent_action
from research_assistant.runtime.state import ResearchState
from research_assistant.schemas import Message


class ToolRouter:
    def __init__(self, llm: LLMClient, default_top_k: int = 4) -> None:
        self.llm = llm
        self.default_top_k = default_top_k

    def decide(
        self,
        messages: Sequence[Message],
        state: ResearchState,
    ) -> AgentAction:
        raw = self.llm.complete(messages)
        try:
            return parse_agent_action(raw)
        except ValueError:
            return self._fallback_action(state)

    def _fallback_action(self, state: ResearchState) -> AgentAction:
        if not state.subquestions:
            return AgentAction(
                thought="No subquestions exist yet, so split the topic into searchable questions.",
                action="refine_query",
                arguments={
                    "queries": [
                        state.topic,
                        f"{state.topic} 的核心定义是什么？",
                        f"{state.topic} 的关键机制是什么？",
                    ]
                },
                reason="Create initial search directions.",
            )

        if not state.evidence:
            query = self._next_unsearched_query(state) or state.subquestions[0]
            return AgentAction(
                thought="No evidence has been collected yet.",
                action="search_docs",
                arguments={"query": query, "top_k": self.default_top_k},
                reason="Collect local evidence before drawing conclusions.",
            )

        if state.claims:
            return AgentAction(
                thought="Supported claims exist; unresolved gaps can be reported as limitations.",
                action="finish",
                arguments={},
                reason="Write the final cited research report with limitations.",
            )

        if state.open_gaps():
            query = self._next_unsearched_query(state)
            if query:
                return AgentAction(
                    thought="Open gaps remain, so search the next unsearched subquestion.",
                    action="search_docs",
                    arguments={"query": query, "top_k": self.default_top_k},
                    reason="Try to resolve evidence gaps before writing claims.",
                )

            return AgentAction(
                thought="Open gaps remain, but every known subquestion has already been searched.",
                action="write_claims",
                arguments={},
                reason="Write only supported claims and keep unresolved gaps as limitations.",
            )

        if not state.claims:
            return AgentAction(
                thought="Evidence exists but claims have not been extracted.",
                action="critique_evidence",
                arguments={},
                reason="Check evidence quality before writing claims.",
            )

        return AgentAction(
            thought="The state has evidence and claims.",
            action="finish",
            arguments={},
            reason="Write the final cited research report.",
        )

    def _next_unsearched_query(self, state: ResearchState) -> str | None:
        searched = {
            str(record.arguments.get("query", ""))
            for record in state.tool_history
            if record.action == "search_docs"
        }
        for question in state.subquestions:
            if question not in searched:
                return question
        return None

    def _search_count(self, state: ResearchState) -> int:
        return sum(1 for record in state.tool_history if record.action == "search_docs")
