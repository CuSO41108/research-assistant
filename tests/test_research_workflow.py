from pathlib import Path

from research_assistant.config import Settings
from research_assistant.harness import ResearchHarness
from research_assistant.memory.short_term import ShortTermMemory
from research_assistant.research.evidence import (
    chunks_to_evidence,
    select_evidence,
)
from research_assistant.research.planner import ResearchPlanner
from research_assistant.research.run_store import ResearchRunStore
from research_assistant.schemas import Message, RetrievedChunk, ToolResult
from research_assistant.tools.registry import Tool, ToolRegistry


class FakeLLM:
    def __init__(self, responses: list[str]) -> None:
        self.responses = responses
        self.calls = 0

    def complete(self, messages):
        response = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        return response


def test_planner_falls_back_when_llm_returns_non_json():
    planner = ResearchPlanner(FakeLLM(["not json"]), max_questions=3)

    plan = planner.plan("Agent memory", [])

    assert plan.topic == "Agent memory"
    assert "Agent memory" in plan.brief
    assert len(plan.questions) == 3


def test_select_evidence_dedupes_and_renumbers():
    chunks = [
        RetrievedChunk(text="Agent memory stores context.", source="a.md", score=0.2),
        RetrievedChunk(text="Agent memory stores context.", source="a.md", score=0.1),
        RetrievedChunk(text="RAG retrieves evidence.", source="b.md", score=0.3),
    ]
    evidence = chunks_to_evidence("question", chunks)

    selected = select_evidence(evidence, limit=3)

    assert [item.id for item in selected] == [1, 2]
    assert [item.source for item in selected] == ["b.md", "a.md"]


def test_run_store_writes_research_artifacts(tmp_path):
    store = ResearchRunStore(tmp_path / "runs")
    run = store.create("Agent memory")
    plan = ResearchPlanner(FakeLLM(["not json"]), max_questions=1).plan(
        "Agent memory",
        [],
    )

    plan_path = store.write_plan(run, plan)
    evidence_path = store.write_evidence(run, [])
    report_path = store.write_report(run, "# Report")
    trace_path = store.append_trace(run, "done")

    assert plan_path.exists()
    assert evidence_path.exists()
    assert report_path.read_text(encoding="utf-8") == "# Report"
    assert trace_path.exists()


def test_harness_creates_research_run_with_report_and_sources(tmp_path):
    source = tmp_path / "note.md"
    source.write_text("Agent memory stores useful context.", encoding="utf-8")
    llm = FakeLLM(
        [
            '{"brief":"Compare memory and RAG.","questions":["Agent memory","RAG"]}',
            "# 研究简报\n\n## 结论摘要\nAgent memory 保存上下文 [1]。",
        ]
    )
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
                            source=str(source),
                            score=1.0,
                        )
                    ]
                },
            ),
        )
    )
    settings = Settings(runs_dir=tmp_path / "runs", max_evidence_items=3)
    harness = ResearchHarness(
        settings=settings,
        llm=llm,
        tools=tools,
        short_term_memory=ShortTermMemory(),
        run_store=ResearchRunStore(tmp_path / "runs"),
    )

    result = harness.research("Agent memory 和 RAG 的区别是什么？")

    assert result.run_id
    assert Path(result.artifacts["report"]).exists()
    assert Path(result.artifacts["evidence"]).exists()
    assert Path(result.artifacts["trace"]).exists()
    assert "## Claims" in result.answer
    assert "## Sources" in result.answer
    assert "## Limitations" in result.answer
    assert "Run artifacts saved to:" in result.answer
    assert len(result.evidence) == 1
