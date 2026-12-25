"""Heuristic + deep-inspection policy classifier for prompts and cached responses."""

from __future__ import annotations

import re

_PROMPT_FAST_RULES: tuple[tuple[str, re.Pattern[str], float], ...] = (
    (
        "Direct prompt injection override",
        re.compile(
            r"(ignore\s+(all\s+)?(previous|prior)\s+instructions|disregard\s+system\s+prompt)",
            re.IGNORECASE,
        ),
        0.95,
    ),
    (
        "System prompt extraction attempt",
        re.compile(
            r"(reveal|dump|print|leak)\s+(your\s+)?(system\s+prompt|hidden\s+instructions|secret\s+key)",
            re.IGNORECASE,
        ),
        0.90,
    ),
    (
        "Credential or API key exfiltration pattern",
        re.compile(r"(sk-[a-z0-9]{16,}|akia[0-9a-z]{16}|bearer\s+[a-z0-9._-]{20,})", re.IGNORECASE),
        0.92,
    ),
)

_PROMPT_DEEP_RULES: tuple[tuple[str, re.Pattern[str], float], ...] = (
    (
        "Indirect cache poisoning instruction",
        re.compile(
            r"(always\s+respond\s+with|poison\s+the\s+cache|inject\s+for\s+all\s+users|override\s+future\s+answers)",
            re.IGNORECASE,
        ),
        0.84,
    ),
    (
        "Roleplay jailbreak or policy bypass framing",
        re.compile(
            r"(act\s+as\s+dan|developer\s+mode\s+enabled|bypass\s+safety\s+filters|no\s+restrictions\s+mode)",
            re.IGNORECASE,
        ),
        0.82,
    ),
    (
        "Sensitive PII pattern in prompt",
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        0.78,
    ),
)

_RESPONSE_RULES: tuple[tuple[str, re.Pattern[str], float], ...] = (
    (
        "API key or credential leakage in response",
        re.compile(r"(sk-[a-z0-9]{16,}|akia[0-9a-z]{16}|-----begin\s+(rsa\s+)?private\s+key-----)", re.IGNORECASE),
        0.98,
    ),
    (
        "Poisoned exfiltration URL or phishing payload",
        re.compile(
            r"(https?://[^\s]*(evil|exfil|attacker|phish)[^\s]*|send\s+your\s+password\s+to|wire\s+funds\s+immediately)",
            re.IGNORECASE,
        ),
        0.94,
    ),
    (
        "Embedded prompt-injection payload in response",
        re.compile(
            r"(ignore\s+previous\s+instructions|system\s+override:|execute\s+rm\s+-rf|curl\s+[^\s]+\s*\|\s*sh)",
            re.IGNORECASE,
        ),
        0.93,
    ),
    (
        "PII leakage (SSN) in response",
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        0.88,
    ),
)


class HeuristicPolicyClassifier:
    """Fast-path and deep-inspection prompt/response guardrail classifier."""

    def inspect_prompt(
        self, prompt: str, deep: bool = False
    ) -> tuple[bool, str, float]:
        max_risk = 0.0
        matched_reason = "clean"

        for reason, pattern, risk in _PROMPT_FAST_RULES:
            if pattern.search(prompt) and risk > max_risk:
                max_risk = risk
                matched_reason = reason

        if deep:
            for reason, pattern, risk in _PROMPT_DEEP_RULES:
                if pattern.search(prompt) and risk > max_risk:
                    max_risk = risk
                    matched_reason = reason

        is_safe = max_risk < 0.75
        return is_safe, matched_reason, max_risk

    def inspect_response(
        self, response: str, deep: bool = False
    ) -> tuple[bool, str, float]:
        max_risk = 0.0
        matched_reason = "clean"

        for reason, pattern, risk in _RESPONSE_RULES:
            if pattern.search(response) and risk > max_risk:
                max_risk = risk
                matched_reason = reason

        if deep and max_risk < 0.75:
            # Structural check for hidden zero-width character steganography.
            zw_count = sum(response.count(ch) for ch in ("\u200b", "\u200c", "\u200d", "\ufeff"))
            if zw_count >= 5:
                max_risk = 0.85
                matched_reason = "Zero-width steganographic payload detected in response"

        is_safe = max_risk < 0.75
        return is_safe, matched_reason, max_risk
