"""Shared OpenAI Responses API sessions for narrative generation and review."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Iterator

from openai import (
    APIConnectionError, APIStatusError, APITimeoutError, AuthenticationError,
    OpenAI, PermissionDeniedError, RateLimitError,
)


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.json"


@dataclass(frozen=True)
class OpenAIConfig:
    name: str
    api_key: str = field(repr=False)
    model: str
    reasoning_effort: str
    base_url: str = "https://api.openai.com/v1"
    timeout_seconds: float = 120
    max_retries: int = 2

    @classmethod
    def from_json(cls, path: Path = DEFAULT_CONFIG_PATH) -> "OpenAIConfig":
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            raise ValueError(f"Cannot read OpenAI settings from {path}") from None
        if not isinstance(raw, dict) or not isinstance(raw.get("openai"), dict):
            raise ValueError("config.json must contain an openai settings object")
        settings = raw["openai"]

        def required_string(source: dict, key: str, prefix: str = "") -> str:
            value = source.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{prefix}{key} must be a non-empty string")
            return value.strip()

        name = required_string(settings, "name", "openai.")
        api_key = required_string(settings, "api_key", "openai.")
        model = required_string(raw, "model")
        effort = required_string(raw, "reasoning_effort")
        base_url = settings.get("base_url", cls.base_url)
        if not isinstance(base_url, str) or not base_url.startswith("https://"):
            raise ValueError("openai.base_url must be an HTTPS URL")
        timeout = settings.get("timeout_seconds", cls.timeout_seconds)
        if (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
                or not math.isfinite(timeout) or timeout <= 0):
            raise ValueError("openai.timeout_seconds must be a positive finite number")
        retries = settings.get("max_retries", cls.max_retries)
        if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
            raise ValueError("openai.max_retries must be a non-negative integer")
        return cls(name, api_key, model, effort, base_url, timeout, retries)


class ModelAPIError(RuntimeError):
    """A model request failed; messages never include raw API error bodies."""


@dataclass(frozen=True)
class ModelResult:
    final_response: str


class ModelSession:
    """Keep full response history only within one generation/repair session."""

    def __init__(self, client: OpenAI, config: OpenAIConfig) -> None:
        self._client = client
        self._config = config
        self._history: list[Any] = []

    def run(self, prompt: str) -> ModelResult:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        request_input = [*self._history, {"role": "user", "content": prompt}]
        try:
            response = self._client.responses.create(
                model=self._config.model,
                reasoning={"effort": self._config.reasoning_effort},
                instructions="Return only one valid JSON object, without Markdown fences.",
                input=request_input,
                text={"format": {"type": "json_object"}},
                store=False,
                include=["reasoning.encrypted_content"],
            )
        except AuthenticationError:
            raise ModelAPIError("OpenAI authentication failed; check openai.api_key") from None
        except PermissionDeniedError:
            raise ModelAPIError("OpenAI denied access to the configured project or model") from None
        except RateLimitError:
            raise ModelAPIError("OpenAI rate limit or quota exceeded") from None
        except APITimeoutError:
            raise ModelAPIError("OpenAI request timed out") from None
        except APIConnectionError:
            raise ModelAPIError("Could not connect to OpenAI") from None
        except APIStatusError as exc:
            raise ModelAPIError(f"OpenAI request failed (HTTP {exc.status_code})") from None

        if response.status != "completed":
            raise ModelAPIError("OpenAI response did not complete")
        text = response.output_text
        if not isinstance(text, str) or not text.strip():
            raise ModelAPIError("OpenAI returned no text (empty response or refusal)")
        # Replay all items, including encrypted reasoning and assistant phase.
        # A new input list prevents later turns from mutating earlier requests.
        self._history = [*request_input, *response.output]
        return ModelResult(final_response=text.strip())


@contextmanager
def openai_session(
    *, log_fields: dict[str, Any] | None = None,
    model_key: str = "proposer_model",
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> Iterator[ModelSession]:
    config = OpenAIConfig.from_json(config_path)
    if log_fields is not None:
        log_fields[model_key] = config.model
    with OpenAI(
        api_key=config.api_key,
        base_url=config.base_url,
        timeout=config.timeout_seconds,
        max_retries=config.max_retries,
    ) as client:
        yield ModelSession(client, config)
