"""Hexagonal architecture port interfaces (pure typing Protocols)."""

from __future__ import annotations

from typing import Protocol


class EmbedderPort(Protocol):
    """Port for converting text prompts into L2-normalized embedding vectors."""

    @property
    def dimensions(self) -> int: ...

    def embed(self, text: str) -> tuple[float, ...]: ...


class PolicyClassifierPort(Protocol):
    """Port for prompt/response policy and injection classification."""

    def inspect_prompt(
        self, prompt: str, deep: bool = False
    ) -> tuple[bool, str, float]:
        """Return (is_safe, reason, risk_score)."""
        ...

    def inspect_response(
        self, response: str, deep: bool = False
    ) -> tuple[bool, str, float]:
        """Return (is_safe, reason, risk_score)."""
        ...


class InferenceBackendPort(Protocol):
    """Port for LLM inference execution."""

    def generate(
        self,
        prompt: str,
        prefix: str = "",
        max_tokens: int = 128,
    ) -> tuple[str, int]:
        """Return (response_text, tokens_generated)."""
        ...


class TelemetrySinkPort(Protocol):
    """Port for non-blocking structured telemetry and alert recording."""

    def record(self, event_type: str, payload: dict[str, object]) -> None: ...
