"""Core domain entities for multi-tenant LLM cache security and serving telemetry.

Strictly pure Python: no framework, network, filesystem, or concurrency imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class EnforcementMode(str, Enum):
    """Tiered serving-path security enforcement modes."""

    MONITOR_ONLY = "monitor_only"
    SAMPLED_MODERATION = "sampled_moderation"
    STRICT_INLINE = "strict_inline"


class ThreatCategory(str, Enum):
    """Taxonomy of cache poisoning and inference-path threats."""

    CROSS_TENANT_PROBE = "cross_tenant_probe"
    ADVERSARIAL_COLLISION = "adversarial_collision"
    POLICY_VIOLATION_WRITE = "policy_violation_write"
    WRITE_FLOOD = "write_flood"
    CANARY_CORRUPTION = "canary_corruption"
    PROMPT_INJECTION = "prompt_injection"
    PII_EXFILTRATION = "pii_exfiltration"


class LeakageVerdict(str, Enum):
    """Statistical verdict for KV-cache timing side-channel distinguishability."""

    LEAKY = "LEAKY"
    BORDERLINE = "BORDERLINE"
    SAFE = "SAFE"


@dataclass(frozen=True)
class TenantContext:
    """Cryptographically isolated tenant identity and security policy."""

    tenant_id: str
    tier: str = "standard"
    enforcement_mode: EnforcementMode = EnforcementMode.SAMPLED_MODERATION
    namespace_salt: str = "default-ns-v1"
    max_writes_per_window: int = 20
    write_window_seconds: float = 60.0
    similarity_threshold: float = 0.86
    min_lexical_jaccard: float = 0.25


@dataclass(frozen=True)
class InferenceRequest:
    """Incoming inference request bound to a tenant context."""

    request_id: str
    tenant: TenantContext
    prompt: str
    prefix: str = ""
    max_tokens: int = 128
    timestamp: float = 0.0
    bypass_cache: bool = False
    claimed_partition_key: str | None = None


@dataclass
class CacheEntry:
    """Tenant-partitioned semantic cache record protected by a canary HMAC."""

    entry_id: str
    partition_key: str
    tenant_id: str
    prompt_hash: str
    normalized_prompt: str
    prompt_tokens: tuple[str, ...]
    embedding: tuple[float, ...]
    response: str
    canary_hmac: str
    created_at: float
    hit_count: int = 0
    last_accessed_at: float = 0.0


@dataclass(frozen=True)
class PoisoningAlert:
    """Structured security alert emitted by cache or gateway defenses."""

    alert_id: str
    tenant_id: str
    category: ThreatCategory
    severity: str
    similarity_score: float
    lexical_overlap: float
    reason: str
    blocked: bool
    timestamp: float
    evidence: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class EnforcementProfile:
    """Serving-path enforcement profile parameters and latency model."""

    mode: EnforcementMode
    sample_rate: float
    inline_pre_check: bool
    inline_post_check: bool
    fast_path_heuristic: bool
    async_telemetry: bool
    pre_check_compute_ms: float
    post_check_compute_ms: float
    prefill_base_ms: float
    decode_ms_per_token: float
    co_residency_contention_factor: float
    security_cost_per_1m_tokens_usd: float
    description: str


@dataclass(frozen=True)
class InferenceResponse:
    """Response emitted by the tiered inference gateway pipeline."""

    request_id: str
    tenant_id: str
    response: str
    cache_hit: bool
    blocked: bool
    enforcement_mode: EnforcementMode
    ttft_ms: float
    total_latency_ms: float
    prefill_ms: float
    decode_ms: float
    security_overhead_ms: float
    tokens_generated: int = 0
    alerts: tuple[PoisoningAlert, ...] = ()


@dataclass(frozen=True)
class SideChannelReport:
    """Statistical evaluation of KV-cache prefix timing side-channel leakage."""

    pool_mode: str
    samples_per_class: int
    hit_mean_ms: float
    hit_std_ms: float
    miss_mean_ms: float
    miss_std_ms: float
    delta_ms: float
    welch_t_stat: float
    p_value: float
    roc_auc: float
    verdict: LeakageVerdict
    mitigation_verified: bool
    notes: str


@dataclass(frozen=True)
class LatencyBudgetReport:
    """Serving-path latency, throughput, memory, and unit-economics report."""

    profile_mode: EnforcementMode
    total_requests: int
    cache_hit_rate: float
    blocked_rate: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    e2e_p50_ms: float
    e2e_p95_ms: float
    e2e_p99_ms: float
    added_ttft_ms: float
    throughput_rps: float
    gpu_cost_per_1m_tokens_usd: float
    baseline_cost_per_1m_tokens_usd: float
    security_overhead_per_1m_tokens_usd: float
    net_savings_per_1m_tokens_usd: float
    peak_memory_kb: float
