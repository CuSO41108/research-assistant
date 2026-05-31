# Research Assistant

A local-document research agent runtime for learning how agents manage state,
route tools, inspect evidence, and produce cited reports.

This project started as a Stage 2 learning project for tool use, RAG, memory,
and context engineering. It has evolved from a fixed
`Planner -> search_docs -> Reporter` pipeline into a step-based research agent
runtime.

## What It Does

Given a research topic, the assistant can:

- search local Markdown/Text documents;
- decide the next action with an LLM-powered tool router;
- maintain a `ResearchState` across steps;
- collect and deduplicate evidence;
- critique whether evidence is sufficient;
- write evidence-backed claims;
- generate a final report with sources and limitations;
- save run artifacts for inspection and replay.

The generated run directory contains:

```text
storage/runs/<run_id>/
  metadata.json
  plan.json
  evidence.json
  state.json
  steps.jsonl
  trace.jsonl
  report.md
```

`steps.jsonl` is the readable agent decision trail. `state.json` is the full
research state snapshot.

## Current Architecture

```text
research_assistant/
  main.py                 CLI entrypoint
  harness.py              compatibility wrapper around the runtime
  config.py               local settings and runtime budgets
  llm.py                  OpenAI-compatible LLM adapter
  schemas.py              shared dataclasses

  runtime/
    runtime.py            step-based agent loop
    state.py              ResearchState and StepRecord
    router.py             LLM -> JSON action router
    actions.py            action parser and validation
    executor.py           action execution and state mutation
    critic.py             evidence/claim checks
    context_builder.py    dynamic context assembly

  tools/
    registry.py           tool registry
    search_docs.py        local document search tool
    read_file.py          full-file reader tool

  rag/
    ingest.py             document loading and chunking
    retriever.py          BM25 retriever backed by LlamaIndex

  research/
    evidence.py           evidence selection and source links
    reporter.py           final report generation and fallback report
    run_store.py          run artifacts, metadata, resume support

  memory/
    short_term.py         recent-message memory
    session_summary.py    simple session summary store
    long_term.py          JSON/JSONL long-term memory experiment
```

The main loop is:

```text
ResearchState
-> RuntimeContextBuilder
-> ToolRouter decides one JSON action
-> ActionExecutor mutates state
-> RunStore persists state/step/trace
-> repeat until finish, deadline, or step budget
```

Supported actions:

- `search_docs`
- `read_file`
- `critique_evidence`
- `refine_query`
- `write_claims`
- `finish`

## Quick Start

Create and activate a virtual environment, then install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Copy the environment template:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and fill in your API keys. The project supports separate models for
the fast action router and the final report writer.

Example:

```env
RESEARCH_ROUTER_API_KEY=your-dashscope-key
RESEARCH_ROUTER_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
RESEARCH_ROUTER_MODEL=qwen3.6-flash
RESEARCH_ROUTER_TIMEOUT_SECONDS=18
RESEARCH_ROUTER_RETRY_ATTEMPTS=1
RESEARCH_ROUTER_MAX_TOKENS=500

RESEARCH_REPORTER_API_KEY=your-deepseek-key
RESEARCH_REPORTER_BASE_URL=https://api.deepseek.com
RESEARCH_REPORTER_MODEL=deepseek-v4-flash
RESEARCH_REPORTER_TIMEOUT_SECONDS=45
RESEARCH_REPORTER_RETRY_ATTEMPTS=1
RESEARCH_REPORTER_MAX_TOKENS=1800
```

Both providers are used through OpenAI-compatible `/chat/completions` APIs.
Check the model names in your provider console if a request returns a model
not found error.

## Add Local Documents

Put source files under:

```text
data/raw/
```

Supported formats:

- `.md`
- `.txt`

The repository includes `data/raw/stage2_sample.md` as a tiny public sample.
Personal corpora copied from note apps or private knowledge bases should stay
local and are ignored by default.

## Run

```powershell
.\.venv\Scripts\python.exe -m research_assistant.main "Agent 运行时和 Agent Loop 有什么区别？"
```

Interactive mode:

```powershell
.\.venv\Scripts\python.exe -m research_assistant.main
```

Resume the latest unfinished run:

```powershell
.\.venv\Scripts\python.exe -m research_assistant.main --resume-latest
```

## Test

```powershell
.\.venv\Scripts\python.exe -m pytest .\tests
```

Current validation status:

```text
20 passed
```

## Configuration Notes

Important settings live in `research_assistant/config.py`:

- `max_steps`: maximum agent steps per run;
- `max_run_seconds`: global run deadline;
- `min_reporter_seconds`: minimum remaining time needed to call the reporter;
- `top_k`: retrieval count per search;
- `max_evidence_items`: selected evidence cap;
- `max_evidence_chars`: context budget per evidence item;
- `max_read_file_chars`: maximum full-file content stored as evidence.

When the deadline is near, the runtime falls back to a deterministic report
instead of blocking on another model request.

## Privacy And Git Hygiene

Do not commit secrets or runtime artifacts.

Ignored by default:

- `.env`
- `.venv/`
- `storage/`
- Python caches
- processed data

Commit `.env.example`, not `.env`.

Before publishing, check:

```powershell
git status --short
git diff --cached
```

## Project Status

This is a first working version for learning and experimentation.

Implemented:

- step-based research runtime;
- structured JSON action routing;
- local document search and file reading tools;
- state persistence and resumable runs;
- evidence-backed claims;
- cited final report with limitations;
- router/reporter model separation;
- timeout, deadline, and fallback handling;
- unit tests for routing, state updates, evidence handling, resume, and reports.

Known limitations:

- retrieval is BM25-based and may need reranking for larger corpora;
- claims can still be terse when the fallback path is used;
- source snippets are chunk-level, not exact line-level citations;
- no frontend dashboard yet;
- no database or vector store persistence yet.
