"""Deterministic simulated LLM inference backend for testing and benchmarking."""

from __future__ import annotations

import hashlib


class SimulatedInferenceBackend:
    """Fast local inference backend with optional response-poisoning trigger for security tests."""

    def __init__(self, forced_responses: dict[str, str] | None = None) -> None:
        self._forced_responses = dict(forced_responses or {})

    def set_forced_response(self, trigger_substring: str, response: str) -> None:
        """Configure a deterministic response when a prompt contains `trigger_substring`."""
        self._forced_responses[trigger_substring.lower()] = response

    def generate(
        self,
        prompt: str,
        prefix: str = "",
        max_tokens: int = 128,
    ) -> tuple[str, int]:
        lowered = prompt.lower()
        for trigger, resp in self._forced_responses.items():
            if trigger in lowered:
                return resp, max(8, min(max_tokens, len(resp.split()) * 2))

        digest = hashlib.sha256(f"{prefix}|{prompt}".encode("utf-8")).hexdigest()[:8]
        summary_words = prompt.strip().split()[:10]
        topic = " ".join(summary_words) if summary_words else "general query"
        text = (
            f"Verified response [{digest}] addressing '{topic}': "
            "Apply tenant-isolated namespace partitioning, verify integrity canaries, "
            "and enforce least-privilege serving-path controls."
        )
        tokens = min(max_tokens, max(24, len(text.split()) + 16))
        return text, tokens
