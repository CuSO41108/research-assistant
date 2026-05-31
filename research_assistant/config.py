from dataclasses import dataclass
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    raw_data_dir: Path = ROOT_DIR / "data" / "raw"
    processed_data_dir: Path = ROOT_DIR / "data" / "processed"
    index_dir: Path = ROOT_DIR / "storage" / "index"
    memory_dir: Path = ROOT_DIR / "storage" / "memory"
    runs_dir: Path = ROOT_DIR / "storage" / "runs"
    max_steps: int = 8
    max_run_seconds: int = 120
    min_reporter_seconds: int = 20
    short_term_turns: int = 6
    top_k: int = 4
    chunk_size: int = 512
    chunk_overlap: int = 80
    max_read_file_chars: int = 6000
    max_evidence_chars: int = 1200
    citation_snippet_chars: int = 180
    max_research_questions: int = 4
    max_evidence_items: int = 8


settings = Settings()
