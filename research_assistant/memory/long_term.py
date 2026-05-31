import json
from pathlib import Path
from typing import Any, Mapping


class LongTermMemory:
    """Dependency-light long-term memory backed by JSON or JSONL files.

    Use ``.jsonl`` when you want append-friendly storage and ``.json`` when you
    want a readable list of records. Records are plain dictionaries so learners
    can inspect and edit them without understanding a database first.
    """

    def __init__(self, path: Path | str) -> None:
        self.path = path
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def add(
        self,
        item: Mapping[str, Any] | str,
        **metadata: Any,
    ) -> dict[str, Any]:
        """Store one memory record.

        Passing a string creates ``{"text": item}``; passing a dictionary keeps
        the record shape under the caller's control. Extra keyword arguments are
        merged into the stored record.
        """

        record = self._record_from(item, metadata)
        if self._uses_jsonl:
            with self.path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
            return record

        items = self.all()
        items.append(record)
        self.path.write_text(
            json.dumps(items, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return record

    def all(self) -> list[dict]:
        if not self.path.exists():
            return []

        if self._uses_jsonl:
            return self._read_jsonl()

        raw = self.path.read_text(encoding="utf-8").strip()
        if not raw:
            return []

        records = json.loads(raw)
        if isinstance(records, dict) and isinstance(records.get("records"), list):
            records = records["records"]
        if not isinstance(records, list):
            raise ValueError(f"{self.path} must contain a JSON list of records")
        return [dict(record) for record in records]

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Return records that match a substring query, ranked by simple score."""

        query = query.strip()
        if not query or top_k <= 0:
            return []

        scored_records = []
        for index, record in enumerate(self.all()):
            score = self._score(record, query)
            if score > 0:
                match = dict(record)
                match["_score"] = score
                scored_records.append((score, index, match))

        scored_records.sort(key=lambda match: (-match[0], match[1]))
        return [record for _, _, record in scored_records[:top_k]]

    def query(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Alias for ``search`` for scripts that read more naturally this way."""

        return self.search(query, top_k=top_k)

    @property
    def _uses_jsonl(self) -> bool:
        return self.path.suffix.lower() == ".jsonl"

    def _read_jsonl(self) -> list[dict[str, Any]]:
        records = []
        for line_number, line in enumerate(
            self.path.read_text(encoding="utf-8").splitlines(),
            start=1,
        ):
            line = line.strip()
            if not line:
                continue

            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(
                    f"{self.path}:{line_number} must contain a JSON object"
                )
            records.append(record)
        return records

    def _record_from(
        self,
        item: Mapping[str, Any] | str,
        metadata: Mapping[str, Any],
    ) -> dict[str, Any]:
        if isinstance(item, str):
            record: dict[str, Any] = {"text": item.strip()}
        else:
            record = dict(item)

        record.update(metadata)
        return record

    def _score(self, record: Mapping[str, Any], query: str) -> int:
        haystack = json.dumps(record, ensure_ascii=False, sort_keys=True).lower()
        query_text = query.lower()
        score = 3 if query_text in haystack else 0

        for term in query_text.split():
            if term:
                score += haystack.count(term)
        return score
