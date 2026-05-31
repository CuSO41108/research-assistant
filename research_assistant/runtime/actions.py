import json
import re
from dataclasses import dataclass, field
from typing import Any


ALLOWED_ACTIONS = {
    "search_docs",
    "read_file",
    "critique_evidence",
    "refine_query",
    "write_claims",
    "finish",
}


@dataclass(frozen=True)
class AgentAction:
    thought: str
    action: str
    arguments: dict[str, Any] = field(default_factory=dict)
    reason: str = ""


def parse_agent_action(raw_text: str) -> AgentAction:
    data = _loads_json_object(raw_text)
    if not isinstance(data, dict):
        raise ValueError("Action response must contain a JSON object.")

    action = str(data.get("action", "")).strip()
    if action not in ALLOWED_ACTIONS:
        raise ValueError(f"Unsupported action: {action}")

    arguments = data.get("arguments", {})
    if not isinstance(arguments, dict):
        raise ValueError("Action arguments must be a JSON object.")

    return AgentAction(
        thought=str(data.get("thought", "")).strip(),
        action=action,
        arguments=arguments,
        reason=str(data.get("reason", "")).strip(),
    )


def _loads_json_object(text: str):
    text = text.strip()
    if not text:
        return None

    fenced_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fenced_match:
        text = fenced_match.group(1)
    elif "{" in text and "}" in text:
        text = text[text.find("{") : text.rfind("}") + 1]

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None
