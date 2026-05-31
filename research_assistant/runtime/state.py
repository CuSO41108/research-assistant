from dataclasses import asdict, dataclass, field
from typing import Any

from research_assistant.schemas import (
    Claim,
    Conflict,
    EvidenceItem,
    Gap,
    ResearchPlan,
)


@dataclass
class StepRecord:
    step: int
    thought: str
    action: str
    arguments: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    ok: bool = True
    observation: str = ""
    error: str | None = None


@dataclass
class ResearchState:
    topic: str
    plan: ResearchPlan | None = None
    subquestions: list[str] = field(default_factory=list)
    evidence: list[EvidenceItem] = field(default_factory=list)
    claims: list[Claim] = field(default_factory=list)
    gaps: list[Gap] = field(default_factory=list)
    conflicts: list[Conflict] = field(default_factory=list)
    tool_history: list[StepRecord] = field(default_factory=list)
    next_actions: list[str] = field(default_factory=list)
    final_report: str | None = None
    finished: bool = False

    @classmethod
    def start(cls, topic: str) -> "ResearchState":
        topic = topic.strip()
        return cls(
            topic=topic,
            plan=ResearchPlan(
                topic=topic,
                brief=f"围绕“{topic}”进行本地资料研究，优先形成有证据支撑的结论。",
                questions=[],
            ),
            next_actions=["refine_query", "search_docs"],
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ResearchState":
        plan_data = data.get("plan")
        return cls(
            topic=str(data.get("topic", "")),
            plan=ResearchPlan(**plan_data) if isinstance(plan_data, dict) else None,
            subquestions=list(data.get("subquestions", [])),
            evidence=[
                EvidenceItem(**item)
                for item in data.get("evidence", [])
                if isinstance(item, dict)
            ],
            claims=[
                Claim(**item)
                for item in data.get("claims", [])
                if isinstance(item, dict)
            ],
            gaps=[
                Gap(**item)
                for item in data.get("gaps", [])
                if isinstance(item, dict)
            ],
            conflicts=[
                Conflict(**item)
                for item in data.get("conflicts", [])
                if isinstance(item, dict)
            ],
            tool_history=[
                StepRecord(**item)
                for item in data.get("tool_history", [])
                if isinstance(item, dict)
            ],
            next_actions=list(data.get("next_actions", [])),
            final_report=data.get("final_report"),
            finished=bool(data.get("finished", False)),
        )

    def add_step(self, record: StepRecord) -> None:
        self.tool_history.append(record)

    def open_gaps(self) -> list[Gap]:
        return [gap for gap in self.gaps if gap.status == "open"]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
