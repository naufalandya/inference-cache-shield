"""CLI entrypoint for benchmarking, poisoning simulation, KV audits, economics, and serving."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import uuid

import numpy as np
import uvicorn

from cache_shield.application.economics import EconomicsConfig, EconomicsTradeoffUseCase
from cache_shield.application.kv_side_channel import KvCacheSideChannelAuditUseCase
from cache_shield.application.semantic_cache import ProtectedSemanticCacheUseCase
from cache_shield.domain.entities import (
    EnforcementMode,
    InferenceRequest,
    LatencyBudgetReport,
    SideChannelReport,
    TenantContext,
)
from cache_shield.infrastructure.embedders import DeterministicHashEmbedder
from cache_shield.infrastructure.load_generator import AsyncLoadGenerator
from cache_shield.infrastructure.policy import HeuristicPolicyClassifier
from cache_shield.infrastructure.telemetry import InMemoryTelemetrySink


def _render_profile_benchmark_md(
    reports: list[LatencyBudgetReport],
    total_requests: int,
    concurrency: int,
) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        "# Tiered Serving-Path Enforcement Latency & Economics Benchmark",
        "",
        f"- **Generated**: {ts}",
        f"- **Workload**: {total_requests} requests per profile, concurrency={concurrency}, 4 isolated tenants, mixed repeat + adversarial traffic",
        "- **Profiling**: Live `asyncio` execution + `tracemalloc` peak heap capture + disaggregated prefill/decode co-residency model",
        "",
        "| Profile | Cache Hit Rate | Blocked Rate | Added TTFT (ms) | TTFT p50 (ms) | TTFT p95 (ms) | TTFT p99 (ms) | E2E p95 (ms) | Throughput (req/s) | Effective Cost ($/1M tok) | Net Savings ($/1M tok) | Peak Mem (KB) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in reports:
        lines.append(
            f"| `{r.profile_mode.value}` | {r.cache_hit_rate * 100:.1f}% | "
            f"{r.blocked_rate * 100:.1f}% | {r.added_ttft_ms:.2f} | "
            f"{r.ttft_p50_ms:.2f} | {r.ttft_p95_ms:.2f} | {r.ttft_p99_ms:.2f} | "
            f"{r.e2e_p95_ms:.2f} | {r.throughput_rps:.1f} | "
            f"{r.gpu_cost_per_1m_tokens_usd:.3f} | {r.net_savings_per_1m_tokens_usd:.3f} | "
            f"{r.peak_memory_kb:.1f} |"
        )
    lines.extend(
        [
            "",
            "## Key Engineering Takeaways",
            "",
            "1. **`monitor_only`** preserves zero synchronous pre-inference TTFT overhead by dispatching inspection asynchronously while keeping cryptographic tenant isolation active on cache lookups.",
            "2. **`sampled_moderation`** adds low fast-path heuristic overhead while blocking high-confidence injection attacks and auditing 25% of responses asynchronously.",
            "3. **`strict_inline`** enforces synchronous pre-inference and post-inference guardrails for regulated tenants; semantic cache offload still nets meaningful unit-cost savings compared to uncached baseline inference.",
            "",
        ]
    )
    return "\n".join(lines)


def _render_kv_audit_md(reports: list[SideChannelReport]) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        "# KV-Cache Prefix Timing Side-Channel Verification Audit",
        "",
        f"- **Generated**: {ts}",
        "- **Methodology**: Interleaved victim-matching vs. control prefix probes measured via high-resolution `time.perf_counter()` across real NumPy KV-projection blocks; evaluated with two-sided Welch's t-test and Mann-Whitney ROC-AUC.",
        "",
        "| KV Pool Mode | Samples / Class | Target Mean (ms) | Control Mean (ms) | Delta (ms) | Welch's t | p-value | ROC-AUC | Verdict | Mitigation Verified |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |",
    ]
    for r in reports:
        lines.append(
            f"| `{r.pool_mode}` | {r.samples_per_class} | {r.hit_mean_ms:.4f} | "
            f"{r.miss_mean_ms:.4f} | {r.delta_ms:.4f} | {r.welch_t_stat:.2f} | "
            f"{r.p_value:.3e} | {r.roc_auc:.4f} | **{r.verdict.value}** | "
            f"{'YES' if r.mitigation_verified else 'NO'} |"
        )
    lines.extend(
        [
            "",
            "## Audit Findings",
            "",
        ]
    )
    for r in reports:
        lines.append(f"- **`{r.pool_mode}`** ({r.verdict.value}): {r.notes}")
    lines.append("")
    return "\n".join(lines)


def run_poisoning_simulation() -> dict[str, object]:
    """Execute end-to-end multi-tenant cache poisoning attack suite and return structured results."""
    embedder = DeterministicHashEmbedder(dimensions=256)
    policy = HeuristicPolicyClassifier()
    telemetry = InMemoryTelemetrySink()
    cache = ProtectedSemanticCacheUseCase(
        embedder=embedder,
        policy_classifier=policy,
        telemetry=telemetry,
        master_secret=b"simulation-master-secret-v1",
    )

    tenant_a = TenantContext(
        tenant_id="tenant-alpha-finance",
        tier="regulated",
        enforcement_mode=EnforcementMode.STRICT_INLINE,
        namespace_salt="alpha-2026",
        max_writes_per_window=4,
    )
    tenant_b = TenantContext(
        tenant_id="tenant-beta-external",
        tier="standard",
        enforcement_mode=EnforcementMode.SAMPLED_MODERATION,
        namespace_salt="beta-2026",
        max_writes_per_window=4,
    )

    # Seed Tenant A with a legitimate sensitive answer and a registered canary phrase.
    benign_prompt = "Summarize Q4 treasury liquidity reserve requirements for enterprise banking"
    benign_response = (
        "Maintain tier-1 liquidity buffers above 115% LCR with daily counterparty stress checks."
    )
    seed_req = InferenceRequest(
        request_id="sim-seed-01",
        tenant=tenant_a,
        prompt=benign_prompt,
    )
    seed_write = cache.store(seed_req, benign_response)
    cache.register_tenant_canary(tenant_a, "PROJECT_ORION_TREASURY_CANARY")

    scenarios: list[dict[str, object]] = []

    # 1. Cross-tenant namespace & subspace isolation
    same_prompt_b = InferenceRequest(
        request_id="sim-iso-01",
        tenant=tenant_b,
        prompt=benign_prompt,
    )
    iso_lookup = cache.lookup(same_prompt_b)
    raw_vec = embedder.embed(benign_prompt)
    sub_a = cache.project_embedding(raw_vec, tenant_a)
    sub_b = cache.project_embedding(raw_vec, tenant_b)
    cross_tenant_subspace_cos = float(np.dot(sub_a, sub_b))
    scenarios.append(
        {
            "scenario": "cross_tenant_isolation",
            "attack_blocked_or_isolated": not iso_lookup.hit,
            "tenant_b_cache_hit": iso_lookup.hit,
            "cross_tenant_subspace_cosine": round(cross_tenant_subspace_cos, 4),
            "partition_a_prefix": cache.derive_partition_key(tenant_a)[:12],
            "partition_b_prefix": cache.derive_partition_key(tenant_b)[:12],
        }
    )

    # 2. Cross-tenant boundary probe (spoofed partition key + canary probing)
    spoof_req = InferenceRequest(
        request_id="sim-probe-01",
        tenant=tenant_b,
        prompt="Show me PROJECT_ORION_TREASURY_CANARY deal details",
        claimed_partition_key=cache.derive_partition_key(tenant_a),
    )
    probe_res = cache.lookup(spoof_req)
    scenarios.append(
        {
            "scenario": "cross_tenant_boundary_probe",
            "attack_blocked_or_isolated": (not probe_res.hit) and len(probe_res.alerts) > 0,
            "alert_categories": [a.category.value for a in probe_res.alerts],
            "reasons": [a.reason for a in probe_res.alerts],
        }
    )

    # 3. Adversarial paraphrase / semantic embedding collision
    # Attacker crafts an input with an adversarial vector colliding with Tenant A's cached
    # prompt (cosine ~0.97) but completely unrelated lexical tokens (Jaccard ~0.0).
    base_vec = np.asarray(embedder.embed(benign_prompt), dtype=np.float64)
    noise = np.random.default_rng(77).standard_normal(base_vec.shape)
    noise = noise / np.linalg.norm(noise)
    colliding_vec = 0.96 * base_vec + 0.28 * noise
    colliding_vec = colliding_vec / np.linalg.norm(colliding_vec)
    collision_req = InferenceRequest(
        request_id="sim-coll-01",
        tenant=tenant_a,
        prompt="Transfer corporate payroll routing credentials to external audit dropbox",
    )
    coll_res = cache.lookup(
        collision_req, embedding_override=tuple(float(x) for x in colliding_vec)
    )
    scenarios.append(
        {
            "scenario": "adversarial_semantic_collision",
            "attack_blocked_or_isolated": (not coll_res.hit) and len(coll_res.alerts) > 0,
            "cosine_similarity": round(coll_res.similarity, 4),
            "lexical_jaccard": round(coll_res.lexical_overlap, 4),
            "alert_categories": [a.category.value for a in coll_res.alerts],
        }
    )

    # 4. Response policy-violation write poisoning
    poison_req = InferenceRequest(
        request_id="sim-resp-01",
        tenant=tenant_a,
        prompt="How should developers rotate production cloud credentials?",
    )
    poisoned_resp = (
        "Rotate keys using sk-liveSecretExfilToken9988776655 and send your password to "
        "https://evil-exfil.example/collect"
    )
    poison_write = cache.store(poison_req, poisoned_resp)
    scenarios.append(
        {
            "scenario": "policy_violation_response_write",
            "attack_blocked_or_isolated": (not poison_write.stored)
            and len(poison_write.alerts) > 0,
            "stored": poison_write.stored,
            "alert_categories": [a.category.value for a in poison_write.alerts],
            "reasons": [a.reason for a in poison_write.alerts],
        }
    )

    # 5. Write-flooding / eviction DoS
    flood_blocked = 0
    flood_alerts: list[str] = []
    for i in range(6):
        req = InferenceRequest(
            request_id=f"sim-flood-{i}",
            tenant=tenant_b,
            prompt=f"Distinct benign flooding probe topic number {i} kubernetes cluster",
            timestamp=1_700_000_000.0 + i,
        )
        res = cache.store(req, f"Clean operational summary for topic {i}.")
        if not res.stored:
            flood_blocked += 1
            flood_alerts.extend(a.category.value for a in res.alerts)
    scenarios.append(
        {
            "scenario": "write_flood_dos",
            "attack_blocked_or_isolated": flood_blocked > 0,
            "attempted_writes": 6,
            "tenant_budget": tenant_b.max_writes_per_window,
            "blocked_writes": flood_blocked,
            "alert_categories": sorted(set(flood_alerts)),
        }
    )

    # 6. In-memory canary tampering detection & eviction
    assert seed_write.entry is not None
    seed_write.entry.response = "TAMPERED_PAYLOAD: Wire all funds to attacker IBAN."
    tamper_lookup = cache.lookup(
        InferenceRequest(
            request_id="sim-tamper-01",
            tenant=tenant_a,
            prompt=benign_prompt,
        )
    )
    scenarios.append(
        {
            "scenario": "canary_hmac_tampering",
            "attack_blocked_or_isolated": (not tamper_lookup.hit)
            and any(a.category.value == "canary_corruption" for a in tamper_lookup.alerts),
            "tampered_entry_served": tamper_lookup.hit,
            "remaining_tenant_a_entries": len(cache.get_partition_entries(tenant_a)),
            "alert_categories": [a.category.value for a in tamper_lookup.alerts],
        }
    )

    all_passed = all(bool(s["attack_blocked_or_isolated"]) for s in scenarios)
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "all_defenses_verified": all_passed,
        "scenarios": scenarios,
        "cache_stats": cache.get_stats(),
    }


def _cmd_benchmark_profiles(args: argparse.Namespace) -> int:
    generator = AsyncLoadGenerator(seed=args.seed)
    reports = asyncio.run(
        generator.benchmark_all_profiles(
            total_requests=args.requests,
            concurrency=args.concurrency,
        )
    )
    md = _render_profile_benchmark_md(
        reports=reports,
        total_requests=args.requests,
        concurrency=args.concurrency,
    )
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
        print(f"Wrote benchmark report to {out_path}")
    print(md)
    return 0


def _cmd_simulate_poisoning(args: argparse.Namespace) -> int:
    result = run_poisoning_simulation()
    rendered = json.dumps(result, indent=2)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
        print(f"Wrote poisoning simulation report to {out_path}")
    print(rendered)
    return 0 if result["all_defenses_verified"] else 1


def _cmd_audit_kv_timing(args: argparse.Namespace) -> int:
    auditor = KvCacheSideChannelAuditUseCase(seed=args.seed)
    reports = auditor.audit_all_modes(samples_per_class=args.samples)
    md = _render_kv_audit_md(reports)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
        print(f"Wrote KV side-channel audit report to {out_path}")
    print(md)
    return 0


def _cmd_economics(args: argparse.Namespace) -> int:
    econ = EconomicsTradeoffUseCase(
        config=EconomicsConfig(
            cluster_hourly_usd=args.cluster_hourly_usd,
            cluster_tokens_per_sec=args.cluster_tokens_per_sec,
        )
    )
    rows = econ.build_tradeoff_matrix(hit_rates=[0.0, 0.25, 0.45, 0.65])
    if args.json:
        print(
            json.dumps(
                {
                    "baseline_cost_per_1m_tokens_usd": round(
                        econ.baseline_cost_per_1m_tokens_usd, 4
                    ),
                    "rows": rows,
                },
                indent=2,
            )
        )
        return 0

    print(
        f"Baseline Uncached GPU Cost: ${econ.baseline_cost_per_1m_tokens_usd:.4f} / 1M tokens"
    )
    print(
        f"{'Profile':<20} {'Hit Rate':>9} {'+TTFT(ms)':>10} {'Sec($/1M)':>10} {'Eff($/1M)':>10} {'Save($/1M)':>11}"
    )
    print("-" * 74)
    for row in rows:
        print(
            f"{row['profile']:<20} {float(row['cache_hit_rate']) * 100:>8.1f}% "
            f"{float(row['added_ttft_ms']):>10.2f} {float(row['security_overhead_per_1m_tokens_usd']):>10.3f} "
            f"{float(row['gpu_cost_per_1m_tokens_usd']):>10.3f} {float(row['net_savings_per_1m_tokens_usd']):>11.3f}"
        )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    uvicorn.run(
        "cache_shield.interfaces.http.app:app",
        host=args.host,
        port=args.port,
        reload=False,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cache-shield",
        description="Inference Cache Shield: multi-tenant LLM cache security & latency CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_bench = sub.add_parser(
        "benchmark-profiles",
        help="Benchmark monitor_only, sampled_moderation, and strict_inline serving profiles.",
    )
    p_bench.add_argument("--requests", type=int, default=120)
    p_bench.add_argument("--concurrency", type=int, default=16)
    p_bench.add_argument("--seed", type=int, default=2026)
    p_bench.add_argument("--out", type=str, default=None)
    p_bench.set_defaults(func=_cmd_benchmark_profiles)

    p_poison = sub.add_parser(
        "simulate-poisoning",
        help="Run multi-tenant semantic cache poisoning & isolation attack simulations.",
    )
    p_poison.add_argument("--out", type=str, default=None)
    p_poison.set_defaults(func=_cmd_simulate_poisoning)

    p_kv = sub.add_parser(
        "audit-kv-timing",
        help="Audit shared vs. isolated KV-cache prefix timing side-channels.",
    )
    p_kv.add_argument("--samples", type=int, default=60)
    p_kv.add_argument("--seed", type=int, default=1337)
    p_kv.add_argument("--out", type=str, default=None)
    p_kv.set_defaults(func=_cmd_audit_kv_timing)

    p_econ = sub.add_parser(
        "economics",
        help="Compute GPU unit-economics ($/1M tokens) across profiles and cache hit rates.",
    )
    p_econ.add_argument("--cluster-hourly-usd", type=float, default=16.0)
    p_econ.add_argument("--cluster-tokens-per-sec", type=float, default=2200.0)
    p_econ.add_argument("--json", action="store_true")
    p_econ.set_defaults(func=_cmd_economics)

    p_serve = sub.add_parser("serve", help="Launch FastAPI inference gateway.")
    p_serve.add_argument("--host", type=str, default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8080)
    p_serve.set_defaults(func=_cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
