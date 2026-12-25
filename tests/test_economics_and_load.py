"""Tests for unit-economics BOM calculations and asyncio load generator profiling."""

from __future__ import annotations

import asyncio

from cache_shield.application.economics import EconomicsConfig, EconomicsTradeoffUseCase
from cache_shield.domain.entities import EnforcementMode
from cache_shield.infrastructure.load_generator import AsyncLoadGenerator


def test_economics_cache_offload_reduces_unit_cost() -> None:
    econ = EconomicsTradeoffUseCase(
        config=EconomicsConfig(cluster_hourly_usd=16.0, cluster_tokens_per_sec=2200.0)
    )
    low_hit = econ.compute_unit_economics(EnforcementMode.SAMPLED_MODERATION, 0.0)
    high_hit = econ.compute_unit_economics(EnforcementMode.SAMPLED_MODERATION, 0.55)

    assert econ.baseline_cost_per_1m_tokens_usd > 1.5
    assert high_hit["gpu_cost_per_1m_tokens_usd"] < low_hit["gpu_cost_per_1m_tokens_usd"]
    assert high_hit["net_savings_per_1m_tokens_usd"] > 0.5


def test_economics_security_overhead_orders_tiers_monotonically() -> None:
    econ = EconomicsTradeoffUseCase()
    m = econ.compute_unit_economics(EnforcementMode.MONITOR_ONLY, 0.4)
    s = econ.compute_unit_economics(EnforcementMode.SAMPLED_MODERATION, 0.4)
    st = econ.compute_unit_economics(EnforcementMode.STRICT_INLINE, 0.4)

    assert (
        m["security_overhead_per_1m_tokens_usd"]
        < s["security_overhead_per_1m_tokens_usd"]
        < st["security_overhead_per_1m_tokens_usd"]
    )


def test_async_load_generator_benchmarks_profiles_and_profiles_memory() -> None:
    gen = AsyncLoadGenerator(seed=99)
    reports = asyncio.run(gen.benchmark_all_profiles(total_requests=36, concurrency=8))
    assert len(reports) == 3

    by_mode = {r.profile_mode: r for r in reports}
    mon = by_mode[EnforcementMode.MONITOR_ONLY]
    samp = by_mode[EnforcementMode.SAMPLED_MODERATION]
    strict = by_mode[EnforcementMode.STRICT_INLINE]

    assert mon.added_ttft_ms == 0.0
    assert mon.added_ttft_ms < samp.added_ttft_ms < strict.added_ttft_ms
    assert strict.blocked_rate >= samp.blocked_rate >= mon.blocked_rate
    for r in reports:
        assert r.total_requests == 36
        assert r.cache_hit_rate > 0.2
        assert r.throughput_rps > 0.0
        assert r.peak_memory_kb > 0.0
        assert r.ttft_p50_ms <= r.ttft_p95_ms <= r.ttft_p99_ms
