import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from research_assistant.research.evidence import evidence_to_records
from research_assistant.runtime.state import ResearchState, StepRecord
from research_assistant.schemas import EvidenceItem, ResearchPlan


@dataclass(frozen=True)
class ResearchRun:
    run_id: str
    path: Path


class ResearchRunStore:
    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root_dir / "index.jsonl"

    def create(self, topic: str) -> ResearchRun:
        base_id = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{_slugify(topic)}"
        run_id = base_id
        path = self.root_dir / run_id
        suffix = 2
        while path.exists():
            run_id = f"{base_id}-{suffix}"
            path = self.root_dir / run_id
            suffix += 1

        path.mkdir(parents=True, exist_ok=False)
        run = ResearchRun(run_id=run_id, path=path)
        self.update_metadata(run, topic=topic, status="created")
        return run

    def get(self, run_id: str) -> ResearchRun:
        path = self.root_dir / run_id
        if not path.exists() or not path.is_dir():
            raise FileNotFoundError(f"Unknown research run: {run_id}")
        return ResearchRun(run_id=run_id, path=path)

    def find_latest_resumable(self) -> ResearchRun | None:
        candidates = []
        for path in self.root_dir.iterdir():
            if not path.is_dir():
                continue
            run = ResearchRun(run_id=path.name, path=path)
            metadata = self.read_metadata(run)
            state_path = path / "state.json"
            if not state_path.exists():
                continue
            status = metadata.get("status", "")
            if status == "completed":
                continue
            try:
                state = self.load_state(run)
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                continue
            if state.finished:
                continue
            updated_at = metadata.get("updated_at") or datetime.fromtimestamp(
                state_path.stat().st_mtime
            ).isoformat(timespec="seconds")
            candidates.append((updated_at, run))

        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0], reverse=True)
        return candidates[0][1]

    def write_plan(self, run: ResearchRun, plan: ResearchPlan) -> Path:
        path = run.path / "plan.json"
        path.write_text(
            json.dumps(asdict(plan), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return path

    def write_evidence(
        self,
        run: ResearchRun,
        evidence: list[EvidenceItem],
    ) -> Path:
        path = run.path / "evidence.json"
        path.write_text(
            json.dumps(evidence_to_records(evidence), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return path

    def write_report(self, run: ResearchRun, report: str) -> Path:
        path = run.path / "report.md"
        path.write_text(report, encoding="utf-8")
        return path

    def write_state(self, run: ResearchRun, state: ResearchState) -> Path:
        path = run.path / "state.json"
        path.write_text(
            json.dumps(state.to_dict(), ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        return path

    def load_state(self, run: ResearchRun) -> ResearchState:
        path = run.path / "state.json"
        return ResearchState.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def append_step(self, run: ResearchRun, record: StepRecord) -> Path:
        path = run.path / "steps.jsonl"
        with path.open("a", encoding="utf-8") as file:
            file.write(
                json.dumps(asdict(record), ensure_ascii=False, default=str) + "\n"
            )
        return path

    def read_metadata(self, run: ResearchRun) -> dict[str, Any]:
        path = run.path / "metadata.json"
        if not path.exists():
            return {
                "run_id": run.run_id,
                "status": "unknown",
                "path": str(run.path),
            }
        return json.loads(path.read_text(encoding="utf-8"))

    def update_metadata(
        self,
        run: ResearchRun,
        status: str,
        topic: str | None = None,
        state: ResearchState | None = None,
        error: str | None = None,
    ) -> Path:
        path = run.path / "metadata.json"
        now = datetime.now().isoformat(timespec="seconds")
        metadata = self.read_metadata(run)
        metadata.update(
            {
                "run_id": run.run_id,
                "path": str(run.path),
                "status": status,
                "updated_at": now,
                "artifacts": {
                    "metadata": str(path),
                    "plan": str(run.path / "plan.json"),
                    "evidence": str(run.path / "evidence.json"),
                    "report": str(run.path / "report.md"),
                    "trace": str(run.path / "trace.jsonl"),
                    "state": str(run.path / "state.json"),
                    "steps": str(run.path / "steps.jsonl"),
                },
            }
        )
        metadata.setdefault("created_at", now)
        if topic is not None:
            metadata["topic"] = topic
        if state is not None:
            metadata["finished"] = state.finished
            metadata["last_step"] = len(state.tool_history)
            metadata["resumable"] = not state.finished and status != "completed"
        if error:
            metadata["error"] = error

        path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        self._append_index_record(metadata)
        return path

    def append_trace(
        self,
        run: ResearchRun,
        event: str,
        payload: dict[str, Any] | None = None,
    ) -> Path:
        path = run.path / "trace.jsonl"
        record = {
            "time": datetime.now().isoformat(timespec="seconds"),
            "event": event,
            "payload": payload or {},
        }
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        return path

    def _append_index_record(self, metadata: dict[str, Any]) -> None:
        record = {
            "run_id": metadata.get("run_id"),
            "topic": metadata.get("topic"),
            "status": metadata.get("status"),
            "updated_at": metadata.get("updated_at"),
            "finished": metadata.get("finished"),
            "resumable": metadata.get("resumable"),
            "path": metadata.get("path"),
        }
        with self.index_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def _slugify(text: str, max_length: int = 42) -> str:
    slug = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]+", "-", text.strip())
    slug = slug.strip("-").lower()
    if not slug:
        return "research"
    return slug[:max_length].strip("-") or "research"
