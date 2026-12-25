# Inference Cache Shield

**Multi-Tenant LLM Semantic-Cache Poisoning Defense, KV-Cache Timing Side-Channel Auditor & Tiered Serving-Path Latency Benchmarker.**

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Architecture: Clean](https://img.shields.io/badge/architecture-clean%20%28AST--verified%29-purple.svg)](docs/ARCHITECTURE.md)

---

## The Problem

Semantic response caching and shared prefix KV-caching can cut production LLM GPU inference bills by **60–80%**, turning high-volume serving clusters economically viable. However, deploying naive multi-tenant caches in front of vLLM, TensorRT-LLM, or Triton creates three severe security failures:

1. **Cross-tenant response leakage**: A shared embedding index returns Tenant A's proprietary or PII-bearing response to Tenant B whenever queries fall within the cosine similarity threshold.
2. **Adversarial semantic-collision cache poisoning**: An attacker crafts an embedding-colliding query (`cos >= 0.95` with near-zero lexical overlap), writes a policy-violating completion (phishing link or leaked credential), floods eviction windows, or mutates cached payloads in memory.
3. **KV-cache prefix timing side-channels (`ROC-AUC = 1.0`)**: Shared prefix KV pools leak whether another tenant recently processed a sensitive system prompt or document prefix through sub-millisecond TTFT timing differences (`0.0014 ms` cache hit vs `0.4050 ms` recompute miss, Welch's `t = 20.11`, `p = 4.32e-28`).

## Engineering Solution

`inference-cache-shield` is a lightweight `asyncio` + `NumPy` library and FastAPI serving gateway that preserves cache cost savings while closing all three failure modes:

- **Cryptographic Multi-Tenant Cache Isolation**: Binds every cache partition to an HMAC-SHA256 tenant namespace key and projects tenant vectors through deterministic QR-orthogonal per-tenant subspaces—driving cross-tenant cosine similarity near zero (`0.0451`) and rejecting spoofed partition probes.
- **Multi-Signal Cache Poisoning Defense**: Blocks adversarial semantic collisions (high cosine similarity + low lexical Jaccard overlap), runs pre-write policy classification to block credential/phishing writes, enforces per-tenant sliding-window write-flood quotas, and verifies per-entry HMAC canary MACs on every read with immediate eviction on mutation.
- **Statistical KV-Cache Prefix Timing Side-Channel Auditor**: Runs interleaved victim-matching vs. control prefix probes over real NumPy KV-projection blocks, evaluating leakage with two-sided Welch's t-test and Mann-Whitney `ROC-AUC` across `shared_vulnerable`, `tenant_isolated`, and `constant_time_padded` modes.
- **Tiered Serving-Path Enforcement & Unit-Economics Engine**: Exposes three runtime profiles (`monitor_only`, `sampled_moderation`, `strict_inline`) over a disaggregated prefill/decode latency model, measuring exact added TTFT, `p95`/`p99` latency, peak heap memory, and effective `$/1M tokens` net savings.

---

## Architecture

```text
+-------------------------------------------------------------------------+
|                           interfaces/                                   |
|    FastAPI Gateway (/v1/infer, /v1/cache/stats, /v1/audit/side-channel) |
|    CLI (benchmark-profiles | simulate-poisoning | audit-kv-timing | ...) |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
|                           application/                                  |
|  - ProtectedSemanticCacheUseCase   (HMAC namespaces, QR subspaces,      |
|                                     collision/policy/flood/canary guard)|
|  - TieredGatewayPipelineUseCase    (monitor_only | sampled | strict,    |
|                                     disaggregated prefill/decode model) |
|  - KvCacheSideChannelAuditUseCase  (shared vs isolated vs padded audit) |
|  - EconomicsTradeoffUseCase        ($/1M tokens & net savings BOM)      |
+------------------------------------+------------------------------------+
                                     |  (depends only on domain ports)
                                     v
+-------------------------------------------------------------------------+
|                             domain/                                     |
|  Pure Python entities, Protocols, Welch's t-test, Mann-Whitney ROC-AUC  |
|  Zero framework, NumPy, asyncio, or I/O imports (AST-enforced in CI)    |
+------------------------------------+------------------------------------+
                                     ^
                                     |  (implements domain ports)
+-------------------------------------------------------------------------+
|                         infrastructure/                                 |
|  DeterministicHashEmbedder (NumPy) | OllamaEmbedder (httpx, optional)   |
|  HeuristicPolicyClassifier | AsyncLoadGenerator (+ tracemalloc)         |
+-------------------------------------------------------------------------+
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/CACHE_THREAT_MODEL.md](docs/CACHE_THREAT_MODEL.md) for full design and threat analysis.

---

## Verified Benchmarks

All tables below are generated directly from local runs stored in `reports/`.

### 1. Tiered Serving-Path Latency & Unit-Economics Trade-Off

Measured via `cache-shield benchmark-profiles --requests 200 --concurrency 16` across 4 isolated tenants with mixed repeated and adversarial traffic (baseline uncached cluster cost: `2.020 USD / 1M tokens`, full report in [reports/profile_latency_benchmark.md](reports/profile_latency_benchmark.md)):

| Profile | Cache Hit Rate | Blocked Rate | Added TTFT (ms) | TTFT p50 (ms) | TTFT p95 (ms) | TTFT p99 (ms) | E2E p95 (ms) | Throughput (req/s) | Effective Cost ($/1M tok) | Net Savings ($/1M tok) | Peak Mem (KB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `monitor_only` | 82.0% | 0.0% | 0.00 | 3.96 | 44.08 | 50.68 | 67.14 | 235.6 | 0.424 | 1.597 | 549.1 |
| `sampled_moderation` | 82.0% | 2.5% | 1.82 | 5.72 | 50.50 | 56.30 | 74.62 | 235.6 | 0.544 | 1.477 | 434.9 |
| `strict_inline` | 81.5% | 9.0% | 15.60 | 18.96 | 73.44 | 82.28 | 111.01 | 194.9 | 0.894 | 1.127 | 427.6 |

### 2. KV-Cache Prefix Timing Side-Channel Audit

Measured via `cache-shield audit-kv-timing --samples 60` using interleaved victim-matching vs. control prefix probes over real NumPy KV-projection blocks (full report in [reports/kv_side_channel_audit.md](reports/kv_side_channel_audit.md)):

| KV Pool Mode | Samples / Class | Target Mean (ms) | Control Mean (ms) | Delta (ms) | Welch's t | p-value | ROC-AUC | Verdict | Mitigation Verified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `shared_vulnerable` | 60 | 0.0014 | 0.4050 | 0.4036 | 20.11 | 4.323e-28 | 1.0000 | **LEAKY** | NO |
| `tenant_isolated` | 60 | 0.4296 | 0.4964 | 0.0668 | 1.24 | 2.181e-01 | 0.5596 | **SAFE** | YES |
| `constant_time_padded` | 60 | 1.1050 | 1.1046 | -0.0004 | -1.16 | 2.510e-01 | 0.4897 | **SAFE** | YES |

### 3. Semantic Cache Poisoning Defense Suite

Measured via `cache-shield simulate-poisoning` ([reports/cache_poisoning_simulation.json](reports/cache_poisoning_simulation.json)): **6 / 6 attack vectors verified blocked or isolated**:
- **Cross-Tenant Namespace & Subspace Isolation**: Tenant B misses Tenant A's cached query; cross-tenant orthogonal subspace cosine = `0.0451`.
- **Cross-Tenant Boundary Probe**: Spoofed partition key / canary probe rejected (`cross_tenant_probe`).
- **Adversarial Semantic Collision**: Crafted vector with `cos = 0.958` and lexical Jaccard `0.000` rejected (`adversarial_collision`).
- **Policy-Violating Response Write**: Exfiltrated API key + phishing URL blocked before insertion (`policy_violation_write`).
- **Write-Flood DoS**: Excess writes throttled beyond sliding-window tenant budget (`write_flood`).
- **Canary HMAC Tampering**: In-memory response mutation detected on read and immediately evicted (`canary_corruption`).

---

## Real-World Serving-Path Integration

### 1. Drop-In NGINX / Kong / LiteLLM Gateway Routing Pattern

Terminate JWT/API-key auth at the edge gateway (NGINX, Kong, or LiteLLM), map the authenticated caller to a trusted tenant ID and compliance tier, and inject `X-Tenant-ID` and `X-Enforcement-Profile` headers before forwarding to `inference-cache-shield` in front of `vLLM` / `TensorRT-LLM` / `Triton`. Gateway-injected headers take strict precedence over untrusted JSON body fields so clients cannot spoof another tenant's cache namespace or downgrade their enforcement tier.

```text
Client -> [Auth Edge: Kong / NGINX / LiteLLM]
            ├─ strips client-supplied X-Tenant-ID / X-Enforcement-Profile
            ├─ injects verified X-Tenant-ID & X-Enforcement-Profile from JWT/API-Key claims
            └─ routes -> [inference-cache-shield :8080]
                            ├─ Cache HIT (HMAC namespace + canary valid) -> sub-10ms response
                            └─ Cache MISS (policy passed) -> [vLLM / TensorRT-LLM / Triton]
```

**NGINX Reverse Proxy Snippet (`nginx.conf`):**

```nginx
upstream cache_shield_gateway {
    server 10.20.0.15:8080;
    keepalive 64;
}

# Map authenticated JWT claim / API-key tier to serving enforcement profile
map $http_x_auth_tier $enforcement_profile {
    default          "sampled_moderation";
    "builder"        "monitor_only";
    "enterprise"     "sampled_moderation";
    "regulated_fsi"  "strict_inline";
}

server {
    listen 443 ssl http2;

    location /v1/infer {
        # Strip untrusted client headers and overwrite with auth-verified identity
        proxy_set_header X-Tenant-ID           $http_x_verified_tenant_id;
        proxy_set_header X-Enforcement-Profile $enforcement_profile;
        proxy_set_header Connection            "";
        proxy_http_version 1.1;
        proxy_pass http://cache_shield_gateway/v1/infer;
    }
}
```

**Kong Declarative Route (`kong.yaml`):**

```yaml
services:
  - name: inference-cache-shield
    url: http://cache-shield.ml-serving.svc.cluster.local:8080
    routes:
      - name: protected-llm-infer
        paths: ["/v1/infer"]
        strip_path: false
    plugins:
      - name: request-transformer
        config:
          replace:
            headers:
              - "X-Tenant-ID:$(headers.x-consumer-custom-id)"
              - "X-Enforcement-Profile:strict_inline"
```

**LiteLLM Pre-Call Hook Pattern (Python):**

```python
import httpx

async def call_protected_cache_gateway(
    prompt: str,
    tenant_id: str,
    profile: str = "sampled_moderation",
) -> dict:
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.post(
            "http://cache-shield.ml-serving.svc:8080/v1/infer",
            headers={
                "X-Tenant-ID": tenant_id,
                "X-Enforcement-Profile": profile,
            },
            json={"prompt": prompt, "max_tokens": 256},
        )
        resp.raise_for_status()
        return resp.json()
```

### 2. Choosing an Enforcement Profile: Latency vs. Compliance vs. Unit Economics

Use the measured benchmark matrix below (baseline uncached cluster cost: **`$2.020 / 1M tokens`**) to assign each tenant tier to the right serving profile:

| Profile | Added TTFT | TTFT p95 | Effective Cost (`$/1M tok`) | Net Savings (`$/1M tok`) | Security Behavior | Best Fit / Compliance Tier |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| **`monitor_only`** | **`+0.00 ms`** | `44.08 ms` | **`$0.424`** | **`$1.597` (79.1%)** | Synchronous HMAC tenant isolation & canary checks; async non-blocking policy telemetry | Internal developer copilots, ultra-low-latency streaming (`<50 ms` TTFT SLO), shadow rollout |
| **`sampled_moderation`** | **`+1.82 ms`** | `50.50 ms` | **`$0.544`** | **`$1.477` (73.1%)** | Fast-path heuristic injection blocking + 25% async output moderation + cache poisoning guards | Multi-tenant B2B SaaS & Enterprise tiers balancing strong protection with `<60 ms` TTFT |
| **`strict_inline`** | **`+15.60 ms`** | `73.44 ms` | **`$0.894`** | **`$1.127` (55.8%)** | Synchronous pre-inference AND post-inference policy enforcement + full cache write/read guards | Regulated FSI, banking, healthcare, and public-sector workloads requiring deterministic blocking |

---

## Quickstart & CLI Usage

```bash
pip install -e ".[dev]"

# Run the full test suite (AST clean-architecture boundary, poisoning, KV timing, economics, HTTP E2E)
python -m pytest -v
```

```bash
# Benchmark all 3 serving-path enforcement profiles (asyncio + tracemalloc)
python -m cache_shield.interfaces.cli benchmark-profiles --requests 200 --concurrency 16 --out reports/profile_latency_benchmark.md

# Audit shared vs. isolated vs. constant-time padded KV-cache pools
python -m cache_shield.interfaces.cli audit-kv-timing --samples 60 --out reports/kv_side_channel_audit.md

# Run 6-vector multi-tenant semantic cache poisoning simulation
python -m cache_shield.interfaces.cli simulate-poisoning --out reports/cache_poisoning_simulation.json

# Compute GPU unit-economics across hit rates and enforcement tiers
python -m cache_shield.interfaces.cli economics

# Launch the FastAPI gateway
python -m cache_shield.interfaces.cli serve --host 127.0.0.1 --port 8080
```

*(When installed via `pip install -e .`, the `cache-shield` console script can be used directly in place of `python -m cache_shield.interfaces.cli`.)*

---

## HTTP Gateway API

| Endpoint | Method | Description |
| --- | :---: | --- |
| `/health` | `GET` | Service readiness, version, and embedder dimensions |
| `/v1/infer` | `POST` | Protected multi-tenant inference; accepts `X-Tenant-ID` & `X-Enforcement-Profile` headers (precedence over JSON body) |
| `/v1/cache/stats` | `GET` | Partition count, hit/miss telemetry, blocked writes, canary failures, and recent alerts |
| `/v1/audit/side-channel` | `POST` | Live KV-cache prefix timing side-channel audit returning Welch's t, p-value, ROC-AUC, and verdict |
| `/v1/economics/analyze` | `POST` | Serving-path GPU unit-economics trade-off matrix (`$/1M tokens`) |

Example gateway-forwarded inference request:

```bash
curl -X POST http://127.0.0.1:8080/v1/infer \
  -H "Content-Type: application/json" \
  -H "X-Tenant-ID: tenant-alpha" \
  -H "X-Enforcement-Profile: strict_inline" \
  -d '{
    "prompt": "How do HMAC partition keys isolate multi-tenant semantic caches?"
  }'
```

## Optional Live Embeddings (Ollama)

By default, `inference-cache-shield` uses `DeterministicHashEmbedder` (pure NumPy, sub-millisecond, zero external dependencies). To use live neural embeddings from a local Ollama daemon, inject `OllamaEmbedder(model="nomic-embed-text", fallback=DeterministicHashEmbedder())` wherever `EmbedderPort` is accepted.

---

## Part of the Modular AI Security Suite

| Repository | Lifecycle Stage | Security Control |
| :--- | :--- | :--- |
| [`dataset-poison-sentinel`](https://github.com/naufalandya/dataset-poison-sentinel) | Pre-Training / Fine-Tuning | SFT/DPO corpus poisoning forensics (Unicode stego, sleeper PMI, refusal/DPO flips, SVD spectral outliers) + Ed25519 Dataset-BOM |
| [`weights-attestation-gate`](https://github.com/naufalandya/weights-attestation-gate) | Build / Pre-Deployment | Zero-execution Pickle/ONNX/SafeTensors scanner, LoRA spectral backdoor & INT8/INT4 tamper verifier, Ed25519 + Merkle admission gate |
| [`llm-redteam-bench`](https://github.com/naufalandya/llm-redteam-bench) | Pre-Release Evaluation | Automated multilingual adversarial red-teaming, jailbreak/exfiltration benchmarking, and regression gating |
| [`llm-security-proxy`](https://github.com/naufalandya/llm-security-proxy) | Runtime Gateway | Two-tier async guardrail proxy (deterministic + semantic), checkpoint auditor, hash-chained SOC/SIEM (`CEF`/`ECS`), and cost BOM |
| **[`inference-cache-shield`](https://github.com/naufalandya/inference-cache-shield)** *(this repo)* | Runtime Serving & Caching | Multi-tenant HMAC-isolated semantic cache, poisoning/collision guards, KV-cache timing side-channel auditor, and tiered latency profiles |
| [`id-privacy-vault`](https://github.com/naufalandya/id-privacy-vault) | Runtime Privacy Boundary | High-precision Indonesian PII validators (NIK, NPWP, MSISDN, bank/card), AES-256-GCM reversible tokenization, and WORM audit ledger |

## License

MIT License — see [LICENSE](LICENSE). For vulnerability disclosures, see [SECURITY.md](SECURITY.md).
