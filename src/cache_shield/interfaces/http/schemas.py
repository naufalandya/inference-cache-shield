"""Pydantic v2 request/response schemas for the Inference Cache Shield HTTP API."""

from __future__ import annotations

from pydantic import BaseModel, Field

from cache_shield.domain.entities import EnforcementMode


class InferRequestSchema(BaseModel):
    tenant_id: str | None = Field(default=None, min_length=1, max_length=128)
    prompt: str = Field(..., min_length=1, max_length=16000)
    prefix: str = Field(default="", max_length=4000)
    enforcement_mode: EnforcementMode = Field(
        default=EnforcementMode.SAMPLED_MODERATION
    )
    tier: str = Field(default="standard")
    namespace_salt: str = Field(default="default-ns-v1")
    max_tokens: int = Field(default=128, ge=1, le=4096)
    bypass_cache: bool = Field(default=False)
    claimed_partition_key: str | None = Field(default=None)


class AlertSchema(BaseModel):
    alert_id: str
    tenant_id: str
    category: str
    severity: str
    similarity_score: float
    lexical_overlap: float
    reason: str
    blocked: bool


class InferResponseSchema(BaseModel):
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
    tokens_generated: int
    alerts: list[AlertSchema]


class SideChannelAuditRequestSchema(BaseModel):
    samples_per_class: int = Field(default=40, ge=10, le=300)
    pool_mode: str | None = Field(
        default=None,
        description="Optional single pool mode ('shared_vulnerable', 'tenant_isolated', 'constant_time_padded'). If omitted, audits all 3.",
    )


class SideChannelReportSchema(BaseModel):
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
    verdict: str
    mitigation_verified: bool
    notes: str


class SideChannelAuditResponseSchema(BaseModel):
    reports: list[SideChannelReportSchema]


class EconomicsRequestSchema(BaseModel):
    cache_hit_rates: list[float] = Field(default_factory=lambda: [0.0, 0.30, 0.50, 0.70])
    cluster_hourly_usd: float = Field(default=16.0, gt=0.0)
    cluster_tokens_per_sec: float = Field(default=2200.0, gt=0.0)
