# Tiered Serving-Path Enforcement Latency & Economics Benchmark

- **Generated**: 2026-12-25 19:24:12 UTC
- **Workload**: 200 requests per profile, concurrency=16, 4 isolated tenants, mixed repeat + adversarial traffic
- **Profiling**: Live `asyncio` execution + `tracemalloc` peak heap capture + disaggregated prefill/decode co-residency model

| Profile | Cache Hit Rate | Blocked Rate | Added TTFT (ms) | TTFT p50 (ms) | TTFT p95 (ms) | TTFT p99 (ms) | E2E p95 (ms) | Throughput (req/s) | Effective Cost ($/1M tok) | Net Savings ($/1M tok) | Peak Mem (KB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `monitor_only` | 82.0% | 0.0% | 0.00 | 3.96 | 44.08 | 50.68 | 67.14 | 235.6 | 0.424 | 1.597 | 549.1 |
| `sampled_moderation` | 82.0% | 2.5% | 1.82 | 5.72 | 50.50 | 56.30 | 74.62 | 235.6 | 0.544 | 1.477 | 434.9 |
| `strict_inline` | 81.5% | 9.0% | 15.60 | 18.96 | 73.44 | 82.28 | 111.01 | 194.9 | 0.894 | 1.127 | 427.6 |

## Key Engineering Takeaways

1. **`monitor_only`** preserves zero synchronous pre-inference TTFT overhead by dispatching inspection asynchronously while keeping cryptographic tenant isolation active on cache lookups.
2. **`sampled_moderation`** adds low fast-path heuristic overhead while blocking high-confidence injection attacks and auditing 25% of responses asynchronously.
3. **`strict_inline`** enforces synchronous pre-inference and post-inference guardrails for regulated tenants; semantic cache offload still nets meaningful unit-cost savings compared to uncached baseline inference.
