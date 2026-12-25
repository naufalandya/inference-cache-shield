# Multi-Tenant LLM Cache Threat Model

Sharing semantic caches or prefix KV-cache memory pools across tenants dramatically lowers GPU cost per token, but introduces severe cross-tenant confidentiality, integrity, and availability risks. This document enumerates the threats modeled and mitigated by `inference-cache-shield`.

## Threat Matrix

| ID | Threat Vector | Target Layer | Impact | Control in `inference-cache-shield` |
| --- | --- | --- | --- | --- |
| **T1** | Cross-Tenant Semantic Cache Bleed | Semantic Cache | Tenant B receives Tenant A's cached answer for an overlapping query | HMAC-SHA256 tenant partition keys + per-tenant orthogonal embedding subspaces ($Q_t$) |
| **T2** | Cross-Tenant Boundary & Canary Probing | Semantic Cache | Attacker probes spoofed partition keys or searches for victim confidential topics | Partition-key constant-time HMAC validation + tenant canary registry (`CROSS_TENANT_PROBE`) |
| **T3** | Adversarial Paraphrase / Embedding Collision | Semantic Cache | Attacker crafts an input that embeds close to a benign entry ($\cos \ge 0.86$) while carrying unrelated lexical intent to hijack hits or shadow clusters | Dual similarity gate: cosine similarity threshold paired with minimum lexical Jaccard overlap (`ADVERSARIAL_COLLISION`) |
| **T4** | Persistent Cache Poisoning via Unsafe Writes | Semantic Cache / Post-Inference | Prompt injection or compromised model response containing secrets, phishing links, or embedded instructions is persisted and served to subsequent users | Pre-write deep policy inspection of both prompt and response (`POLICY_VIOLATION_WRITE`) |
| **T5** | Write-Flooding / Eviction DoS | Semantic Cache | Noisy or malicious tenant floods cache writes to evict legitimate entries and degrade hit rate | Sliding-window per-tenant write rate budget (`WRITE_FLOOD`) |
| **T6** | In-Memory / Backing-Store Entry Tampering | Cache Storage | Attacker with backing-store write access mutates a cached response silently | Per-entry keyed HMAC-SHA256 canary verified via `hmac.compare_digest` on every read; corrupted entries are evicted immediately (`CANARY_CORRUPTION`) |
| **T7** | KV-Cache Prefix Timing Side-Channel | Prefill / KV Pool | Attacker sends candidate prefixes (e.g., secret deal names, system prompts) and measures TTFT delta between KV-hit and KV-miss to infer victim prompt content | Tenant-isolated HMAC-keyed KV pools (`tenant_isolated`) and fixed-ceiling release padding (`constant_time_padded`), verified with Welch's t-test and ROC-AUC |
| **T8** | Inline Guardrail Latency Amplification | Serving Path | Unbounded synchronous inspection on every request blows interactive TTFT SLAs and amplifies GPU co-residency queueing | Tiered serving-path enforcement profiles (`monitor_only`, `sampled_moderation`, `strict_inline`) matched to tenant risk tier |

## Security Assumptions & Scope Limits

1. **Master Secret Management**: Production deployments must inject `master_secret` from an HSM/KMS-backed secret manager with scheduled rotation rather than default development secrets.
2. **Classifier Depth**: `HeuristicPolicyClassifier` provides deterministic, zero-dependency detection suitable for CI and fast-path filtering; regulated production deployments can bind a dedicated transformer-based safety classifier to `PolicyClassifierPort`.
3. **Hardware Timing Noise**: On multi-tenant GPUs, shared HBM bandwidth and NVLink contention can still create secondary coarse-grained side channels; combining `tenant_isolated` KV pools with physical or MIG-level scheduling isolation is recommended for regulated tiers.
