from dataclasses import asdict
import time

from research_assistant.config import Settings
from research_assistant.memory.long_term import LongTermMemory
from research_assistant.memory.short_term import ShortTermMemory
from research_assistant.research.reporter import ResearchReporter
from research_assistant.research.run_store import ResearchRun, ResearchRunStore
from research_assistant.runtime.actions import AgentAction
from research_assistant.runtime.context_builder import RuntimeContextBuilder
from research_assistant.runtime.critic import ResearchCritic
from research_assistant.runtime.executor import ActionExecutor
from research_assistant.runtime.router import ToolRouter
from research_assistant.runtime.state import ResearchState, StepRecord
from research_assistant.schemas import Citation, Message, ResearchResult


class ResearchAgentRuntime:
    def __init__(
        self,
        settings: Settings,
        router: ToolRouter,
        executor: ActionExecutor,
        context_builder: RuntimeContextBuilder,
        run_store: ResearchRunStore,
        short_term_memory: ShortTermMemory,
        long_term_memory: LongTermMemory | None = None,
        reporter: ResearchReporter | None = None,
        critic: ResearchCritic | None = None,
    ) -> None:
        self.settings = settings
        self.router = router
        self.executor = executor
        self.context_builder = context_builder
        self.run_store = run_store
        self.short_term_memory = short_term_memory
        self.long_term_memory = long_term_memory
        self.reporter = reporter
        self.critic = critic

    def run(self, topic: str) -> ResearchResult:
        run = self.run_store.create(topic)
        state = ResearchState.start(topic)
        return self._run_loop(run, state, event="run_started")

    def resume_latest(self) -> ResearchResult:
        run = self.run_store.find_latest_resumable()
        if run is None:
            raise ValueError("No resumable research run was found.")
        return self.resume(run.run_id)

    def resume(self, run_id: str) -> ResearchResult:
        run = self.run_store.get(run_id)
        state = self.run_store.load_state(run)
        return self._run_loop(run, state, event="run_resumed")

    def _run_loop(
        self,
        run: ResearchRun,
        state: ResearchState,
        event: str,
    ) -> ResearchResult:
        self._write_artifacts(run, state)
        self.run_store.update_metadata(
            run,
            topic=state.topic,
            status="running",
            state=state,
        )
        self._trace(run, event, {"topic": state.topic})
        deadline = self._deadline()

        try:
            if state.finished and state.final_report:
                self.run_store.update_metadata(
                    run,
                    topic=state.topic,
                    status="completed",
                    state=state,
                )
                return self._result_for(run, state)

            start_step = len(state.tool_history) + 1
            end_step = start_step + self.settings.max_steps

            for step in range(start_step, end_step):
                if self._deadline_reached(deadline):
                    self._trace(
                        run,
                        "run_deadline_reached",
                        {"step": step, "max_run_seconds": self.settings.max_run_seconds},
                    )
                    break

                messages = self.context_builder.build(
                    state=state,
                    short_term_memory=self.short_term_memory,
                    long_term_memory=self.long_term_memory,
                )
                action = self.router.decide(messages, state)
                self._trace(run, "action_selected", asdict(action) | {"step": step})
                if (
                    action.action == "finish"
                    and self._time_remaining(deadline) < self.settings.min_reporter_seconds
                ):
                    self._trace(
                        run,
                        "deadline_before_finish",
                        {
                            "step": step,
                            "remaining_seconds": self._time_remaining(deadline),
                        },
                    )
                    self._force_final_report(run, state, use_fallback_report=True)
                    break

                result = self.executor.execute(step, action, state)
                self.run_store.append_step(run, result.record)
                self._trace(run, "action_finished", asdict(result.record))
                self._write_artifacts(run, state)
                self.run_store.update_metadata(
                    run,
                    topic=state.topic,
                    status="running",
                    state=state,
                )

                if state.finished:
                    break

            if not state.final_report:
                self._force_final_report(
                    run,
                    state,
                    use_fallback_report=(
                        self._deadline_reached(deadline)
                        or self._time_remaining(deadline)
                        < self.settings.min_reporter_seconds
                    ),
                )

            report_path = self.run_store.write_report(run, state.final_report or "")
            self._trace(run, "report_written", {"artifact": str(report_path)})
            self._write_artifacts(run, state)
            self.run_store.update_metadata(
                run,
                topic=state.topic,
                status="completed",
                state=state,
            )
            return self._result_for(run, state)
        except Exception as error:
            self.run_store.update_metadata(
                run,
                topic=state.topic,
                status="failed",
                state=state,
                error=str(error),
            )
            raise

    def _result_for(self, run: ResearchRun, state: ResearchState) -> ResearchResult:
        answer = f"{state.final_report}\n\n---\nRun artifacts saved to: {run.path}"
        return ResearchResult(
            question=state.topic,
            answer=answer,
            chunks=[],
            citations=self._citations_from_state(state),
            notes=[gap.reason for gap in state.open_gaps()],
            plan=state.plan,
            evidence=state.evidence,
            claims=state.claims,
            gaps=state.gaps,
            conflicts=state.conflicts,
            run_id=run.run_id,
            artifacts={
                "plan": str(run.path / "plan.json"),
                "evidence": str(run.path / "evidence.json"),
                "report": str(run.path / "report.md"),
                "trace": str(run.path / "trace.jsonl"),
                "state": str(run.path / "state.json"),
                "steps": str(run.path / "steps.jsonl"),
                "metadata": str(run.path / "metadata.json"),
            },
        )

    def _write_artifacts(self, run: ResearchRun, state: ResearchState) -> None:
        if state.plan is not None:
            self.run_store.write_plan(run, state.plan)
        self.run_store.write_evidence(run, state.evidence)
        self.run_store.write_state(run, state)

    def _trace(self, run: ResearchRun, event: str, payload: dict | None = None) -> None:
        self.run_store.append_trace(run, event, payload)

    def _deadline(self) -> float | None:
        if self.settings.max_run_seconds <= 0:
            return None
        return time.monotonic() + self.settings.max_run_seconds

    def _deadline_reached(self, deadline: float | None) -> bool:
        return deadline is not None and time.monotonic() >= deadline

    def _time_remaining(self, deadline: float | None) -> float:
        if deadline is None:
            return float("inf")
        return max(deadline - time.monotonic(), 0)

    def _force_final_report(
        self,
        run: ResearchRun,
        state: ResearchState,
        use_fallback_report: bool = False,
    ) -> None:
        if not state.claims and state.evidence:
            action = AgentAction(
                thought="The step budget ended before claims were written.",
                action="write_claims",
                arguments={},
                reason="Create fallback claims before finalizing with limitations.",
            )
            step = len(state.tool_history) + 1
            result = self.executor.execute(step, action, state)
            self.run_store.append_step(run, result.record)
            self._trace(run, "action_finished", asdict(result.record))

        reporter = self.reporter or self.executor.reporter
        if use_fallback_report:
            state.final_report = reporter.fallback_final_report(state)
            self._trace(run, "fallback_report_used", {"reason": "deadline_or_budget"})
        else:
            state.final_report = reporter.write_final_report(state)
        state.finished = True
        record = StepRecord(
            step=len(state.tool_history) + 1,
            thought="The maximum step budget was reached.",
            action="finish",
            arguments={},
            reason="Force a final report with explicit limitations.",
            ok=True,
            observation="Final report generated after step budget.",
        )
        state.add_step(record)
        self.run_store.append_step(run, record)
        self._trace(run, "forced_finish", asdict(record))

    def _citations_from_state(self, state: ResearchState) -> list[Citation]:
        return [
            Citation(
                source=item.source,
                snippet=item.text[: self.settings.citation_snippet_chars].replace(
                    "\n",
                    " ",
                ),
            )
            for item in state.evidence
        ]
