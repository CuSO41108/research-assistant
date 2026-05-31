from dataclasses import dataclass, field
from typing import Any, Literal


Role = Literal["system", "user", "assistant", "tool"]


@dataclass
class Message:
    role: Role
    content: str
    name: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievedChunk:
    text: str
    source: str
    score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Citation:
    source: str
    snippet: str


@dataclass
class ResearchPlan:
    topic: str
    brief: str
    questions: list[str] = field(default_factory=list)


@dataclass
class EvidenceItem:
    id: int
    question: str
    text: str
    source: str
    score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Claim:
    text: str
    evidence_ids: list[int] = field(default_factory=list)
    confidence: str = "medium"


@dataclass
class Gap:
    question: str
    reason: str
    status: str = "open"


@dataclass
class Conflict:
    description: str
    evidence_ids: list[int] = field(default_factory=list)
    status: str = "open"


@dataclass
class ToolResult:
    name: str
    content: str
    ok: bool = True
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ContextBundle:
    messages: list[Message]
    chunks: list[RetrievedChunk] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass
class ResearchResult:
    question: str
    answer: str
    chunks: list[RetrievedChunk] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    plan: ResearchPlan | None = None
    evidence: list[EvidenceItem] = field(default_factory=list)
    claims: list[Claim] = field(default_factory=list)
    gaps: list[Gap] = field(default_factory=list)
    conflicts: list[Conflict] = field(default_factory=list)
    run_id: str | None = None
    artifacts: dict[str, str] = field(default_factory=dict)
