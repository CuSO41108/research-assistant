from collections.abc import Sequence
import os
from pathlib import Path
import time
from typing import Protocol

import httpx

from research_assistant.schemas import Message


class LLMClient(Protocol):
    def complete(self, messages: Sequence[Message]) -> str:
        """Return the assistant response for the prepared context."""


class PlaceholderLLM:
    def complete(self, messages: Sequence[Message]) -> str:
        context_message = next(
            (message for message in reversed(messages) if message.name == "retrieved_context"),
            None,
        )
        if context_message is None:
            return "LLM adapter is not wired yet, and no retrieved context was provided."

        return (
            "LLM adapter is not wired yet. Retrieved context is ready, so the next "
            "step is to replace PlaceholderLLM with a real provider.\n\n"
            f"{context_message.content}"
        )


class OpenAICompatibleLLM:
    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        timeout_seconds: float = 45,
        retry_attempts: int = 2,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        name: str = "llm",
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = max(timeout_seconds, 1)
        self.retry_attempts = max(retry_attempts, 1)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.name = name

    def complete(self, messages: Sequence[Message]) -> str:
        payload = {
            "model": self.model,
            "messages": [self._to_chat_message(message) for message in messages],
            "temperature": self.temperature,
        }
        if self.max_tokens is not None:
            payload["max_tokens"] = self.max_tokens

        last_error = None
        for attempt in range(1, self.retry_attempts + 1):
            try:
                response = httpx.post(
                    f"{self.base_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=self.timeout_seconds,
                )
                response.raise_for_status()
                data = response.json()
                return data["choices"][0]["message"]["content"]
            except httpx.HTTPStatusError as error:
                last_error = self._format_http_status_error(error)
                if error.response.status_code in {401, 403}:
                    break
                if attempt == self.retry_attempts:
                    break
                time.sleep(1)
            except (httpx.HTTPError, KeyError, IndexError) as error:
                last_error = error
                if attempt == self.retry_attempts:
                    break
                time.sleep(1)

        return f"LLM request failed ({self.name}, model={self.model}): {last_error}"

    def _format_http_status_error(self, error: httpx.HTTPStatusError) -> str:
        try:
            details = error.response.json()
        except ValueError:
            details = error.response.text
        return f"HTTP {error.response.status_code}: {details}"

    def _to_chat_message(self, message: Message) -> dict[str, str]:
        if message.role == "tool":
            name = message.name or "tool"
            return {
                "role": "user",
                "content": f"Tool result from {name}:\n{message.content}",
            }

        return {
            "role": message.role,
            "content": message.content,
        }


def create_default_llm() -> LLMClient:
    return create_llm_from_env(prefix=None)


def create_llm_from_env(
    prefix: str | None = None,
    *,
    default_timeout_seconds: float = 45,
    default_retry_attempts: int = 2,
    default_temperature: float = 0.2,
    default_max_tokens: int | None = None,
    default_model: str = "gpt-4.1-mini",
    name: str = "llm",
) -> LLMClient:
    load_project_env()

    api_key = _env_first(_keys(prefix, "API_KEY") + [
        "OPENAI_COMPATIBLE_API_KEY",
        "OPENAI_API_KEY",
    ])
    if api_key:
        return OpenAICompatibleLLM(
            api_key=api_key,
            base_url=_env_first(
                _keys(prefix, "BASE_URL")
                + ["OPENAI_COMPATIBLE_BASE_URL", "OPENAI_BASE_URL"],
                "https://api.openai.com/v1",
            ),
            model=_env_first(
                _keys(prefix, "MODEL")
                + ["OPENAI_COMPATIBLE_MODEL", "OPENAI_MODEL"],
                default_model,
            ),
            timeout_seconds=_env_float(
                _keys(prefix, "TIMEOUT_SECONDS")
                + ["OPENAI_COMPATIBLE_TIMEOUT_SECONDS"],
                default_timeout_seconds,
            ),
            retry_attempts=_env_int(
                _keys(prefix, "RETRY_ATTEMPTS")
                + ["OPENAI_COMPATIBLE_RETRY_ATTEMPTS"],
                default_retry_attempts,
            ),
            temperature=_env_float(
                _keys(prefix, "TEMPERATURE")
                + ["OPENAI_COMPATIBLE_TEMPERATURE"],
                default_temperature,
            ),
            max_tokens=_env_optional_int(
                _keys(prefix, "MAX_TOKENS")
                + ["OPENAI_COMPATIBLE_MAX_TOKENS"],
                default_max_tokens,
            ),
            name=name,
        )

    return PlaceholderLLM()


def _keys(prefix: str | None, suffix: str) -> list[str]:
    if not prefix:
        return []
    return [
        f"{prefix}_{suffix}",
        f"{prefix}_OPENAI_COMPATIBLE_{suffix}",
    ]


def _env_first(keys: list[str], default: str | None = None) -> str | None:
    for key in keys:
        value = os.getenv(key)
        if value:
            return value
    return default


def _env_float(keys: list[str], default: float) -> float:
    value = _env_first(keys)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _env_int(keys: list[str], default: int) -> int:
    value = _env_first(keys)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _env_optional_int(keys: list[str], default: int | None) -> int | None:
    value = _env_first(keys)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def load_project_env() -> None:
    env_path = Path(__file__).resolve().parents[1] / ".env"
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
