"""Pure-Python domain services: lexical overlap, statistical tests, and profiles."""

from __future__ import annotations

import math
import re
from typing import Sequence

from cache_shield.domain.entities import EnforcementMode, EnforcementProfile

_TOKEN_RE = re.compile(r"[a-z0-9_]+")

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "to",
        "of",
        "in",
        "for",
        "on",
        "with",
        "and",
        "or",
        "be",
        "at",
        "by",
        "this",
        "that",
        "it",
        "as",
        "from",
    }
)


def tokenize_normalized(text: str, drop_stopwords: bool = True) -> tuple[str, ...]:
    """Normalize text into lowercase alphanumeric tokens."""
    tokens = _TOKEN_RE.findall(text.lower())
    if drop_stopwords:
        filtered = [tok for tok in tokens if tok not in _STOPWORDS and len(tok) > 1]
        if filtered:
            return tuple(filtered)
    return tuple(tokens)


def jaccard_similarity(
    tokens_a: Sequence[str], tokens_b: Sequence[str]
) -> float:
    """Compute Jaccard similarity between two token sequences."""
    set_a = set(tokens_a)
    set_b = set(tokens_b)
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def cosine_similarity_pure(
    vec_a: Sequence[float], vec_b: Sequence[float]
) -> float:
    """Compute cosine similarity in pure Python."""
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b):
        dot += a * b
        norm_a += a * a
        norm_b += b * b
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile in [0, 100]."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return ordered[lo]
    weight = rank - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def _betacf(a: float, b: float, x: float) -> float:
    """Lentz continued fraction evaluation for incomplete beta function."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-30

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Compute I_x(a, b) using continued fractions."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def welch_t_test(
    sample_a: Sequence[float], sample_b: Sequence[float]
) -> tuple[float, float]:
    """Compute two-sided Welch's t-statistic and p-value in pure Python.

    Returns (t_stat, p_value). Positive t_stat indicates mean(sample_a) > mean(sample_b).
    """
    n1 = len(sample_a)
    n2 = len(sample_b)
    if n1 < 2 or n2 < 2:
        return 0.0, 1.0

    mean1 = sum(sample_a) / n1
    mean2 = sum(sample_b) / n2
    var1 = sum((x - mean1) ** 2 for x in sample_a) / (n1 - 1)
    var2 = sum((x - mean2) ** 2 for x in sample_b) / (n2 - 1)

    se_sq = (var1 / n1) + (var2 / n2)
    if se_sq <= 1e-18:
        if abs(mean1 - mean2) <= 1e-12:
            return 0.0, 1.0
        return (1e6 if mean1 > mean2 else -1e6), 0.0

    t_stat = (mean1 - mean2) / math.sqrt(se_sq)
    num = se_sq * se_sq
    den = ((var1 / n1) ** 2) / (n1 - 1) + ((var2 / n2) ** 2) / (n2 - 1)
    df = num / den if den > 1e-18 else float(n1 + n2 - 2)

    x = df / (df + t_stat * t_stat)
    p_value = _regularized_incomplete_beta(0.5 * df, 0.5, x)
    p_value = max(0.0, min(1.0, p_value))
    return t_stat, p_value


def compute_roc_auc(
    higher_class: Sequence[float], lower_class: Sequence[float]
) -> float:
    """Compute ROC-AUC measuring separability where higher_class > lower_class.

    For timing side-channel attacks where cache misses take longer than cache hits,
    pass misses as `higher_class` and hits as `lower_class`. Values near 1.0
    indicate strong distinguishability; ~0.50 indicates random guessing.
    """
    n_pos = len(higher_class)
    n_neg = len(lower_class)
    if n_pos == 0 or n_neg == 0:
        return 0.5

    # Exact Mann-Whitney U via tie-aware ranking.
    combined: list[tuple[float, int]] = [(v, 1) for v in higher_class] + [
        (v, 0) for v in lower_class
    ]
    combined.sort(key=lambda pair: pair[0])

    rank_sum_pos = 0.0
    i = 0
    total = len(combined)
    while i < total:
        j = i
        while j + 1 < total and combined[j + 1][0] == combined[i][0]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        pos_in_tie = sum(combined[k][1] for k in range(i, j + 1))
        rank_sum_pos += pos_in_tie * avg_rank
        i = j + 1

    u_stat = rank_sum_pos - (n_pos * (n_pos + 1) / 2.0)
    return u_stat / (n_pos * n_neg)


def default_enforcement_profiles() -> dict[EnforcementMode, EnforcementProfile]:
    """Return canonical serving-path enforcement profiles."""
    return {
        EnforcementMode.MONITOR_ONLY: EnforcementProfile(
            mode=EnforcementMode.MONITOR_ONLY,
            sample_rate=1.0,
            inline_pre_check=False,
            inline_post_check=False,
            fast_path_heuristic=False,
            async_telemetry=True,
            pre_check_compute_ms=0.0,
            post_check_compute_ms=0.0,
            prefill_base_ms=32.0,
            decode_ms_per_token=0.45,
            co_residency_contention_factor=0.04,
            security_cost_per_1m_tokens_usd=0.02,
            description=(
                "Async non-blocking telemetry only; zero added TTFT on the critical path."
            ),
        ),
        EnforcementMode.SAMPLED_MODERATION: EnforcementProfile(
            mode=EnforcementMode.SAMPLED_MODERATION,
            sample_rate=0.25,
            inline_pre_check=False,
            inline_post_check=False,
            fast_path_heuristic=True,
            async_telemetry=True,
            pre_check_compute_ms=1.8,
            post_check_compute_ms=0.0,
            prefill_base_ms=32.0,
            decode_ms_per_token=0.45,
            co_residency_contention_factor=0.05,
            security_cost_per_1m_tokens_usd=0.14,
            description=(
                "Lightweight fast-path inline heuristic plus 25% probabilistic async deep moderation."
            ),
        ),
        EnforcementMode.STRICT_INLINE: EnforcementProfile(
            mode=EnforcementMode.STRICT_INLINE,
            sample_rate=1.0,
            inline_pre_check=True,
            inline_post_check=True,
            fast_path_heuristic=True,
            async_telemetry=True,
            pre_check_compute_ms=14.5,
            post_check_compute_ms=11.0,
            prefill_base_ms=32.0,
            decode_ms_per_token=0.45,
            co_residency_contention_factor=0.08,
            security_cost_per_1m_tokens_usd=0.48,
            description=(
                "Synchronous pre-inference and post-inference guardrails for regulated tenants."
            ),
        ),
    }
