from pathlib import Path


class SessionSummaryMemory:
    """Small helper for the running summary of one research session.

    The summary can be kept in memory for tests and experiments, or persisted
    to a plain text file when a notebook/script wants to resume later.
    """

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path is not None else None
        self.summary = self._load()

    def update(self, new_summary: str) -> None:
        """Replace the current summary with a cleaned-up version."""

        self.summary = new_summary.strip()
        self._save()

    def append(self, note: str) -> None:
        """Add a note to the end of the summary, separated by a blank line."""

        note = note.strip()
        if not note:
            return

        current = self.read()
        next_summary = f"{current}\n\n{note}" if current else note
        self.update(next_summary)

    def read(self) -> str:
        """Return the latest summary, re-reading from disk when configured."""

        if self.path is not None:
            self.summary = self._load()
        return self.summary

    def clear(self) -> None:
        """Clear the summary without deleting the backing file."""

        self.summary = ""
        self._save()

    def _load(self) -> str:
        if self.path is None or not self.path.exists():
            return ""
        return self.path.read_text(encoding="utf-8").strip()

    def _save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(self.summary, encoding="utf-8")
