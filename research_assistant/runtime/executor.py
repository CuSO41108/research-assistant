from dataclasses import dataclass
from typing import Any

from research_assistant.config import Settings
from research_assistant.research.evidence import chunks_to_evidence, select_evidence
from research_assistant.research.reporter import ResearchReporter
from research_assistant.runtime.actions import AgentAction
from research_assistant.runtime.critic import ResearchCritic
from research_assistant.runtime.state import ResearchState, StepRecord
from research_assistant.schemas import Claim, EvidenceItem, Gap, RetrievedChunk, ToolResult
from research_assistant.tools.registry import ToolRegistry


@dataclass
class ExecutionResult:
    record: StepRecord


class ActionExecutor:
    def __init__(
        self,
        settings: Settings,
        tools: ToolRegistry,
        critic: ResearchCritic,
        reporter: ResearchReporter,
    ) -> None:
        self.settings = settings
        self.tools = tools
        self.critic = critic
        self.reporter = reporter

    def execute(
        self,
        step: int,
        action: AgentAction,
        state: ResearchState,
    ) -> ExecutionResult:
        if action.action == "search_docs":
            record = self._search_docs(step, action, state)
        elif action.action == "read_file":
            record = self._read_file(step, action, state)
        elif action.action == "critique_evidence":
            record = self._critique_evidence(step, action, state)
        elif action.action == "refine_query":
            record = self._refine_query(step, action, state)
        elif action.action == "write_claims":
            record = self._write_claims(step, action, state)
        elif action.action == "finish":
            record = self._finish(step, action, state)
        else:
            record = StepRecord(
                step=step,
                thought=action.thought,
                action=action.action,
                arguments=action.arguments,
                reason=action.reason,
                ok=False,
                error=f"Unsupported action: {action.action}",
            )

        state.add_step(record)
        return ExecutionResult(record=record)

    def _search_docs(
        self,
        step: int,
        action: AgentAction,
        state: ResearchState,
    ) -> StepRecord:
        query = str(action.arguments.get("query") or state.topic).strip()
        top_k = int(action.arguments.get("top_k", self.settings.top_k))
        result = self.tools.run("search_docs", {"query": query, "top_k": top_k})
        chunks = self._chunks_from_tool_result(result)

        if chunks:
            new_evidence = chunks_to_evidence(
                question=query,
                chunks=chunks,
                start_id=len(state.evidence) + 1,
            )
            state.evidence = select_evidence(
                [*state.evidence, *new_evidence],
                limit=self.settings.max_evidence_items,
            )
            state.next_actions = ["critique_evidence", "write_claims", "read_file"]
        else:
            self._append_gap(
                state,
                Gap(
                    question=query,
                    reason="search_docs returned no matching local evidence.",
                ),
            )
            state.next_actions = ["refine_query", "search_docs"]

        return StepRecord(
            step=step,
            thought=action.thought,
            action=action.action,
            arguments={"query": query, "top_k": top_k},
            reason=action.reason,
            ok=result.ok,
            observation=f"search_docs returned {len(chunks)} chunks.",
            error=result.error,
        )

    def _read_file(
        self,
        step: int,
        action: AgentAction,
        state: ResearchState,
    ) -> StepRecord:
        path = str(action.arguments.get("path", "")).strip()
        result = self.tools.run("read_file", {"path": path})
        if result.ok and result.content.strip():
            content = result.content.strip()
            truncated = len(content) > self.settings.max_read_file_chars
            if truncated:
                content = (
                    content[: self.settings.max_read_file_chars].rstrip()
                    + "\n...[truncated by runtime]"
                )
            item = EvidenceItem(
                id=len(state.evidence) + 1,
                question=state.topic,
                text=content,
                source=path,
                score=None,
                metadata={
                    "tool": "read_file",
                    "truncated": truncated,
                    "original_chars": len(result.content),
                },
            )
            state.evidence = select_evidence(
                [*state.evidence, item],
                limit=self.settings.max_evidence_items,
            )
            state.next_actions = ["critique_evidence", "write_claims"]
            observation = f"read_file added evidence from {path}."
        else:
            self._append_gap(
                state,
                Gap(question=path or state.topic, reason=result.error or "read_file returned empty content."),
            )
            state.next_actions = ["search_docs", "refine_query"]
            observation = "read_file did not add evidence."

        return StepRecord(
            step=step,
            thought=action.thought,
            action=action.action,
            arguments={"path": path},
            reason=action.reason,
            ok=result.ok,
            observation=observation,
            error=result.error,
        )

    def _critique_evidence(
        self,
        step: int,
        action: AgentAction,
        state: ResearchState,
    ) -> StepRecord:
        gaps = self.critic.critique(state)
        self._append_gaps(state, gaps)
        if gaps:
            state.next_actions = ["refine_query", "search_docs", "write_claims"]
        elif not state.claims:
            state.next_actions = ["write_claims"]
        else:
            state.next_actions = ["finish"]

        return StepRecord(
            step=step,
            thought=action.thought,
            action=action.action,
            arguments=action.arguments,
            reason=action.reason,
            ok=True,
            observation=f"critique_evidence found {len(gaps)} open gaps.",
        )

    def _refine_query(
        self,
        step: int,
        action: AgentAction,
        state: ResearchState,
    ) -> StepRecord:
        queries = self._extract_queries(action.arguments)
        if not queries:
            queries = [
                state.topic,
                f"{state.topic} 的定义是什么？",
                f"{state.topic} 的关键区别和限制是什么？",
            ]

        added = []
        for query in queries:
            if query not in state.subquestions:
                state.subquestions.append(query)
                added.append(query)

        if state.plan is not None:
            state.plan.questions = list(state.subquestions)
        state.next_actions = ["search_docs", "critique_evidence"]

        return StepRecord(
            step=step,
            thought=action.thought,
            action=action.action,
            arguments={"queries": queries},
            reason=action.reason,
            ok=True,
            observation=f"Added {len(added)} subquestions.",
        )

    def _write_claims(
        self,
        step: int,
        action: AgentAction,
        state: ResearchState,
    ) -> StepRecord:
        claims = self._claims_from_arguments(action.arguments)
        if not claims:
            claims = self._fallback_claims(state)

        state.claims = claims
        gaps = self.critic.critique(state)
        self._append_gaps(state, gaps)
        state.next_actions = ["finish"] if self.critic.can_finish(state) else [
            "critique_evidence",
            "search_docs",
        ]

        return StepRecord(
            step=step,
            thought=action.thought,
            action=action.action,
            arguments=action.arguments,
            reason=action.reason,
            ok=bool(claims),
            observation=f"write_claims produced {len(claims)} claims.",
            error=None if claims else "No evidence available for claim writing.",
        )

    def _finish(
        self,
        step: int,
        action: AgentAction,
        state: ResearchState,
    ) -> StepRecord:
        if not self.critic.can_finish(state):
            gaps = self.critic.critique(state)
            if not gaps and not state.claims:
                gaps = [
                    Gap(
                        question=state.topic,
                        reason="Claims have not been written yet.",
                    )
                ]
            self._append_gaps(state, gaps)
            state.next_actions = ["refine_query", "search_docs", "write_claims"]
            return StepRecord(
                step=step,
                thought=action.thought,
                action=action.action,
                arguments=action.arguments,
                reason=action.reason,
                ok=False,
                observation="finish blocked because evidence or claims are insufficient.",
                error="Evidence is not sufficient to finish.",
            )

        state.final_report = self.reporter.write_final_report(state)
        state.finished = True
        state.next_actions = []
        return StepRecord(
            step=step,
            thought=action.thought,
            action=action.action,
            arguments=action.arguments,
            reason=action.reason,
            ok=True,
            observation="Final report generated.",
        )

    def _chunks_from_tool_result(self, result: ToolResult) -> list[RetrievedChunk]:
        if not result.ok:
            return []
        return result.metadata.get("chunks", [])

    def _extract_queries(self, arguments: dict[str, Any]) -> list[str]:
        if isinstance(arguments.get("queries"), list):
            return [
                str(query).strip()
                for query in arguments["queries"]
                if str(query).strip()
            ]
        query = str(arguments.get("query", "")).strip()
        return [query] if query else []

    def _claims_from_arguments(self, arguments: dict[str, Any]) -> list[Claim]:
        raw_claims = arguments.get("claims", [])
        if not isinstance(raw_claims, list):
            return []

        claims = []
        for raw_claim in raw_claims:
            if not isinstance(raw_claim, dict):
                continue
            text = str(raw_claim.get("text", "")).strip()
            if not text:
                continue
            raw_ids = raw_claim.get("evidence_ids", [])
            evidence_ids = [
                int(value)
                for value in raw_ids
                if str(value).strip().isdigit()
            ]
            claims.append(
                Claim(
                    text=text,
                    evidence_ids=evidence_ids,
                    confidence=str(raw_claim.get("confidence", "medium")),
                )
            )
        return claims

    def _fallback_claims(self, state: ResearchState) -> list[Claim]:
        claims = []
        for item in state.evidence[:4]:
            snippet = item.text.replace("\n", " ").strip()
            if len(snippet) > 180:
                snippet = f"{snippet[:180].rstrip()}..."
            claims.append(
                Claim(
                    text=f"本地资料显示：{snippet}",
                    evidence_ids=[item.id],
                    confidence="medium",
                )
            )
        return claims

    def _append_gaps(self, state: ResearchState, gaps: list[Gap]) -> None:
        for gap in gaps:
            self._append_gap(state, gap)

    def _append_gap(self, state: ResearchState, gap: Gap) -> None:
        key = (gap.question, gap.reason)
        existing = {(item.question, item.reason) for item in state.gaps}
        if key not in existing:
            state.gaps.append(gap)
