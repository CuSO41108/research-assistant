import json
from pathlib import Path

from research_assistant.config import Settings
from research_assistant.harness import ResearchHarness
from research_assistant.memory.short_term import ShortTermMemory
from research_assistant.research.reporter import ResearchReporter
from research_assistant.runtime.actions import AgentAction, parse_agent_action
from research_assistant.runtime.critic import ResearchCritic
from research_assistant.runtime.executor import ActionExecutor
from research_assistant.runtime.router import ToolRouter
from research_assistant.runtime.state import ResearchState
from research_assistant.schemas import Claim, EvidenceItem, Gap, RetrievedChunk, ToolResult
from research_assistant.tools.registry import Tool, ToolRegistry
from research_assistant.research.run_store import ResearchRunStore


class FakeLLM:
    def __init__(self, responses: list[str]) -> None:
        self.responses = responses
        self.calls = 0

    def complete(self, messages):
        response = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        return response


def test_parse_agent_action_from_fenced_json():
    raw = """
    ```json
    {
      "thought": "Need local evidence.",
      "action": "search_docs",
      "arguments": {"query": "Agent memory", "top_k": 4},
      "reason": "Collect sources."
    }
    ```
    """

    action = parse_agent_action(raw)

    assert action.action == "search_docs"
    assert action.arguments["query"] == "Agent memory"


def test_executor_search_updates_research_state(tmp_path):
    tools = ToolRegistry()
    tools.register(
        Tool(
            name="search_docs",
            description="fake search",
            handler=lambda arguments: ToolResult(
                name="search_docs",
                content="",
                metadata={
                    "chunks": [
                        RetrievedChunk(
                            text="Agent memory stores useful context.",
                            source=str(tmp_path / "note.md"),
                            score=1.0,
                        )
                    ]
                },
            ),
        )
    )
    settings = Settings(runs_dir=tmp_path / "runs", max_evidence_items=4)
    executor = ActionExecutor(
        settings=settings,
        tools=tools,
        critic=ResearchCritic(),
        reporter=ResearchReporter(FakeLLM([""])),
    )
    state = ResearchState.start("Agent memory")

    result = executor.execute(
        step=1,
        action=AgentAction(
            thought="Need evidence",
            action="search_docs",
            arguments={"query": "Agent memory", "top_k": 4},
            reason="Collect local context",
        ),
        state=state,
    )

    assert result.record.action == "search_docs"
    assert len(state.evidence) == 1
    assert state.tool_history[0].observation == "search_docs returned 1 chunks."
    assert "write_claims" in state.next_actions


def test_router_fallback_writes_claims_when_gaps_remain_but_queries_are_exhausted():
    state = ResearchState.start("Agent memory")
    state.subquestions = ["Agent memory", "RAG"]
    state.evidence = [
        EvidenceItem(
            id=1,
            question="Agent memory",
            text="Agent memory stores useful context.",
            source="note.md",
            score=1.0,
        )
    ]
    state.gaps = [
        Gap(
            question="RAG",
            reason="No selected evidence directly answers this subquestion.",
        )
    ]
    state.add_step(
        _step_record(step=1, action="search_docs", query="Agent memory")
    )
    state.add_step(_step_record(step=2, action="search_docs", query="RAG"))
    router = ToolRouter(FakeLLM(["not json"]))

    action = router.decide([], state)

    assert action.action == "write_claims"
    assert "limitations" in action.reason


def test_executor_read_file_truncates_large_evidence(tmp_path):
    tools = ToolRegistry()
    tools.register(
        Tool(
            name="read_file",
            description="fake read",
            handler=lambda arguments: ToolResult(
                name="read_file",
                content="x" * 50,
            ),
        )
    )
    settings = Settings(
        runs_dir=tmp_path / "runs",
        max_read_file_chars=10,
        max_evidence_items=4,
    )
    executor = ActionExecutor(
        settings=settings,
        tools=tools,
        critic=ResearchCritic(),
        reporter=ResearchReporter(FakeLLM([""])),
    )
    state = ResearchState.start("Agent memory")

    executor.execute(
        step=1,
        action=AgentAction(
            thought="Need full source",
            action="read_file",
            arguments={"path": "note.md"},
            reason="Expand context",
        ),
        state=state,
    )

    assert len(state.evidence) == 1
    assert state.evidence[0].text == "x" * 10 + "\n...[truncated by runtime]"
    assert state.evidence[0].metadata["truncated"] is True


def test_runtime_blocks_finish_then_searches_when_evidence_is_missing(tmp_path):
    source = tmp_path / "note.md"
    source.write_text("Agent memory stores useful context.", encoding="utf-8")
    llm = FakeLLM(
        [
            '{"thought":"ready","action":"finish","arguments":{},"reason":"try"}',
            '{"thought":"need evidence","action":"search_docs","arguments":{"query":"Agent memory","top_k":4},"reason":"fill gap"}',
            '{"thought":"write","action":"write_claims","arguments":{"claims":[{"text":"Agent memory stores context.","evidence_ids":[1],"confidence":"high"}]},"reason":"extract"}',
            '{"thought":"done","action":"finish","arguments":{},"reason":"enough evidence"}',
            "# 研究报告\n\n## Claims\n- Agent memory stores context [1]\n\n## Sources\n[1] note.md\n\n## Limitations\n- 仅基于本地测试资料。",
        ]
    )
    calls = {"search": 0}
    tools = ToolRegistry()
    tools.register(
        Tool(
            name="search_docs",
            description="fake search",
            handler=lambda arguments: _search_once(arguments, source, calls),
        )
    )
    settings = Settings(
        runs_dir=tmp_path / "runs",
        max_steps=4,
        max_evidence_items=4,
    )
    harness = ResearchHarness(
        settings=settings,
        llm=llm,
        tools=tools,
        short_term_memory=ShortTermMemory(),
        run_store=ResearchRunStore(tmp_path / "runs"),
    )

    result = harness.research("Agent memory 和 RAG 的区别是什么？")
    steps = [
        json.loads(line)
        for line in Path(result.artifacts["steps"]).read_text(encoding="utf-8").splitlines()
    ]

    assert calls["search"] == 1
    assert steps[0]["action"] == "finish"
    assert steps[0]["ok"] is False
    assert steps[1]["action"] == "search_docs"
    assert "## Claims" in result.answer
    assert "## Sources" in result.answer
    assert "## Limitations" in result.answer


def test_resume_latest_continues_latest_unfinished_run(tmp_path):
    source = tmp_path / "note.md"
    source.write_text("Agent memory stores useful context.", encoding="utf-8")
    run_store = ResearchRunStore(tmp_path / "runs")
    run = run_store.create("Agent memory")
    state = ResearchState.start("Agent memory")
    state.subquestions = ["Agent memory"]
    if state.plan is not None:
        state.plan.questions = list(state.subquestions)
    run_store.write_state(run, state)
    run_store.update_metadata(run, status="running", topic=state.topic, state=state)

    llm = FakeLLM(
        [
            '{"thought":"need evidence","action":"search_docs","arguments":{"query":"Agent memory","top_k":4},"reason":"resume search"}',
            '{"thought":"write","action":"write_claims","arguments":{"claims":[{"text":"Agent memory stores context.","evidence_ids":[1],"confidence":"high"}]},"reason":"extract"}',
            '{"thought":"done","action":"finish","arguments":{},"reason":"enough evidence"}',
            "# 研究报告\n\n## Claims\n- Agent memory stores context [1]\n\n## Sources\n[1] note.md\n\n## Limitations\n- 仅基于本地测试资料。",
        ]
    )
    tools = ToolRegistry()
    tools.register(
        Tool(
            name="search_docs",
            description="fake search",
            handler=lambda arguments: _search_once(arguments, source, {"search": 0}),
        )
    )
    harness = ResearchHarness(
        settings=Settings(runs_dir=tmp_path / "runs", max_steps=4),
        llm=llm,
        tools=tools,
        short_term_memory=ShortTermMemory(),
        run_store=run_store,
    )

    result = harness.resume_latest()
    metadata = json.loads(
        Path(result.artifacts["metadata"]).read_text(encoding="utf-8")
    )

    assert result.run_id == run.run_id
    assert metadata["status"] == "completed"
    assert metadata["finished"] is True
    assert Path(result.artifacts["steps"]).exists()


def test_reporter_normalizes_sources_to_markdown_links(tmp_path):
    source = tmp_path / "note.md"
    source.write_text("Agent memory stores useful context.", encoding="utf-8")
    state = ResearchState.start("Agent memory")
    state.evidence = [
        EvidenceItem(
            id=1,
            question="Agent memory",
            text="Agent memory stores useful context.",
            source=str(source),
            score=1.0,
        )
    ]
    state.claims = [
        Claim(
            text="Agent memory stores useful context.",
            evidence_ids=[1],
            confidence="high",
        )
    ]
    reporter = ResearchReporter(
        FakeLLM(
            [
                "# 研究报告\n\n## Claims\n- Agent memory stores useful context [1]\n\n## Sources\n[1] plain path\n\n## Limitations\n- Only local evidence."
            ]
        )
    )

    report = reporter.write_final_report(state)

    assert "## Sources" in report
    assert "file:///" in report
    assert "[note.md]" in report


def test_reporter_fills_empty_limitations_section(tmp_path):
    source = tmp_path / "note.md"
    source.write_text("Agent memory stores useful context.", encoding="utf-8")
    state = ResearchState.start("Agent memory")
    state.evidence = [
        EvidenceItem(
            id=1,
            question="Agent memory",
            text="Agent memory stores useful context.",
            source=str(source),
            score=1.0,
        )
    ]
    state.claims = [
        Claim(
            text="Agent memory stores useful context.",
            evidence_ids=[1],
            confidence="high",
        )
    ]
    reporter = ResearchReporter(
        FakeLLM(
            [
                "# 研究报告\n\n## Claims\n- Agent memory stores useful context [1]\n\n## Sources\n[1] note.md\n\n## Limitations"
            ]
        )
    )

    report = reporter.write_final_report(state)

    assert "## Limitations\n- 当前结论仅基于本地资料库" in report


def _search_once(arguments, source: Path, calls: dict[str, int]) -> ToolResult:
    calls["search"] += 1
    return ToolResult(
        name="search_docs",
        content="",
        metadata={
            "chunks": [
                RetrievedChunk(
                    text=source.read_text(encoding="utf-8"),
                    source=str(source),
                    score=1.0,
                )
            ]
        },
    )


def _step_record(step: int, action: str, query: str):
    from research_assistant.runtime.state import StepRecord

    return StepRecord(
        step=step,
        thought="test",
        action=action,
        arguments={"query": query},
        reason="test",
        observation="test",
    )
