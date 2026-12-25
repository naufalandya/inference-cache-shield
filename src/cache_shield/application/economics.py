"""Unit-economics modeling translating cache hit rates & security tiers into $/1M tokens."""

from __future__ import annotations

from dataclasses import dataclass

from cache_shield.domain.entities import (
    EnforcementMode,
    EnforcementProfile,
    LatencyBudgetReport,
)
from cache_shield.domain.services import default_enforcement_profiles


@dataclass(frozen=True)
class EconomicsConfig:
    """Cluster GPU cost and throughput assumptions for serving-path BOM modeling."""

    cluster_hourly_usd: float = 16.0  # e.g., 4x H100 disaggregated serving node group
    cluster_tokens_per_sec: float = 2200.0
    cache_infra_cost_per_1m_tokens_usd: float = 0.04
    avg_tokens_per_request: int = 256


class EconomicsTradeoffUseCase:
    """Translates enforcement profiles and cache hit-rates into GPU unit-economics."""

    def __init__(
        self,
        config: EconomicsConfig | None = None,
        profiles: dict[EnforcementMode, EnforcementProfile] | None = None,
    ) -> None:
        self._config = config or EconomicsConfig()
        self._profiles = profiles or default_enforcement_profiles()

    @property
    def baseline_cost_per_1m_tokens_usd(self) -> float:
        """Uncached, unprotected LLM GPU cost per 1M generated+prompt tokens."""
        cost_per_sec = self._config.cluster_hourly_usd / 3600.0
        cost_per_token = cost_per_sec / self._config.cluster_tokens_per_sec
        return cost_per_token * 1_000_000.0

    def compute_unit_economics(
        self,
        mode: EnforcementMode,
        cache_hit_rate: float,
    ) -> dict[str, float]:
        """Compute baseline, security overhead, effective GPU cost, and net savings ($/1M tokens)."""
        hit_rate = max(0.0, min(1.0, cache_hit_rate))
        profile = self._profiles[mode]
        baseline = self.baseline_cost_per_1m_tokens_usd
        miss_gpu_cost = baseline * (1.0 - hit_rate)
        cache_overhead = self._config.cache_infra_cost_per_1m_tokens_usd
        security_overhead = profile.security_cost_per_1m_tokens_usd
        effective_total = miss_gpu_cost + cache_overhead + security_overhead
        net_savings = baseline - effective_total
        return {
            "baseline_cost_per_1m_tokens_usd": round(baseline, 4),
            "security_overhead_per_1m_tokens_usd": round(security_overhead, 4),
            "cache_infra_per_1m_tokens_usd": round(cache_overhead, 4),
            "gpu_cost_per_1m_tokens_usd": round(effective_total, 4),
            "net_savings_per_1m_tokens_usd": round(net_savings, 4),
        }

    def build_latency_budget_report(
        self,
        mode: EnforcementMode,
        total_requests: int,
        cache_hit_rate: float,
        blocked_rate: float,
        ttft_p50_ms: float,
        ttft_p95_ms: float,
        ttft_p99_ms: float,
        e2e_p50_ms: float,
        e2e_p95_ms: float,
        e2e_p99_ms: float,
        added_ttft_ms: float,
        throughput_rps: float,
        peak_memory_kb: float,
    ) -> LatencyBudgetReport:
        """Combine measured latency/throughput stats with GPU unit-economics."""
        econ = self.compute_unit_economics(mode=mode, cache_hit_rate=cache_hit_rate)
        return LatencyBudgetReport(
            profile_mode=mode,
            total_requests=total_requests,
            cache_hit_rate=round(cache_hit_rate, 4),
            blocked_rate=round(blocked_rate, 4),
            ttft_p50_ms=round(ttft_p50_ms, 3),
            ttft_p95_ms=round(ttft_p95_ms, 3),
            ttft_p99_ms=round(ttft_p99_ms, 3),
            e2e_p50_ms=round(e2e_p50_ms, 3),
            e2e_p95_ms=round(e2e_p95_ms, 3),
            e2e_p99_ms=round(e2e_p99_ms, 3),
            added_ttft_ms=round(added_ttft_ms, 3),
            throughput_rps=round(throughput_rps, 2),
            gpu_cost_per_1m_tokens_usd=econ["gpu_cost_per_1m_tokens_usd"],
            baseline_cost_per_1m_tokens_usd=econ["baseline_cost_per_1m_tokens_usd"],
            security_overhead_per_1m_tokens_usd=econ[
                "security_overhead_per_1m_tokens_usd"
            ],
            net_savings_per_1m_tokens_usd=econ["net_savings_per_1m_tokens_usd"],
            peak_memory_kb=round(peak_memory_kb, 2),
        )

    def build_tradeoff_matrix(
        self, hit_rates: list[float] | None = None
    ) -> list[dict[str, object]]:
        """Generate unit-economics rows across all enforcement profiles and cache hit rates."""
        rates = hit_rates or [0.0, 0.25, 0.45, 0.65]
        rows: list[dict[str, object]] = []
        for mode in (
            EnforcementMode.MONITOR_ONLY,
            EnforcementMode.SAMPLED_MODERATION,
            EnforcementMode.STRICT_INLINE,
        ):
            profile = self._profiles[mode]
            for rate in rates:
                econ = self.compute_unit_economics(mode, rate)
                rows.append(
                    {
                        "profile": mode.value,
                        "cache_hit_rate": rate,
                        "added_ttft_ms": profile.pre_check_compute_ms,
                        "post_check_ms": profile.post_check_compute_ms,
                        **econ,
                    }
                )
        return rows
