"""Thin LLM client layer.

`ClaudeLLM` calls the Anthropic API when ANTHROPIC_API_KEY is set.
`MockLLM` is deterministic and offline, so the whole pipeline (and the tests)
run without an API key or network access.
"""

from __future__ import annotations

import json
import os
import re
from typing import Protocol


class LLM(Protocol):
    def complete(self, system: str, prompt: str) -> str: ...


class ClaudeLLM:
    def __init__(self, model: str | None = None, max_tokens: int = 1024) -> None:
        try:
            import anthropic  # lazy import: optional dependency
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("Install the 'anthropic' package: pip install -r requirements.txt") from exc
        self._client = anthropic.Anthropic()
        self.model = model or os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")
        self.max_tokens = max_tokens

    def complete(self, system: str, prompt: str) -> str:  # pragma: no cover - network
        msg = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in msg.content if block.type == "text")


class MockLLM:
    """Echoes candidate IDs back as a valid ranking with a templated reason."""

    def complete(self, system: str, prompt: str) -> str:
        ids = re.findall(r'"id":\s*"([^"]+)"', prompt)
        return json.dumps(
            [{"id": i, "reason": "Curated pick based on the recipient profile (mock LLM)."} for i in ids]
        )


def get_llm() -> LLM:
    if os.getenv("ANTHROPIC_API_KEY"):
        return ClaudeLLM()
    return MockLLM()
