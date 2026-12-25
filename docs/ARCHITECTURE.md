# Architecture — `inference-cache-shield`

`inference-cache-shield` follows **Clean Architecture** (Hexagonal / Ports & Adapters) with strict compile-time/AST-enforced dependency direction:

```text
+-------------------------------------------------------------------------+
|                          interfaces/                                    |
|   FastAPI Gateway (http/app.py)   |   CLI Runner (cli.py)               |
+-----------------------------------+-------------------------------------+
                                    |
                                    v
+-------------------------------------------------------------------------+
|                          application/                                   |
|  - ProtectedSemanticCacheUseCase  - TieredGatewayPipelineUseCase        |
|  - KvCacheSideChannelAuditUseCase - EconomicsTradeoffUseCase            |
+-----------------------------------+-------------------------------------+
                                    |  (depends only on domain ports)
                                    v
+-------------------------------------------------------------------------+
|                            domain/                                      |
|  Entities: TenantContext, InferenceRequest, CacheEntry, PoisoningAlert, |
|            EnforcementProfile, SideChannelReport, LatencyBudgetReport   |
|  Ports:    EmbedderPort, PolicyClassifierPort, InferenceBackendPort,    |
|            TelemetrySinkPort                                            |
|  Services: Welch's t-test, Mann-Whitney ROC-AUC, Jaccard, Profiles      |
|  ** ZERO framework, NumPy, asyncio, or I/O imports (AST-verified) **    |
+-------------------------------------------------------------------------+
                                    ^
                                    |  (implements domain ports)
+-------------------------------------------------------------------------+
|                        infrastructure/                                  |
|  - DeterministicHashEmbedder (NumPy) & OllamaEmbedder (httpx)           |
|  - HeuristicPolicyClassifier  - SimulatedInferenceBackend               |
|  - InMemoryTelemetrySink      - AsyncLoadGenerator (+ tracemalloc)      |
+-------------------------------------------------------------------------+
```

## Layer Responsibilities & Boundaries

### 1. Domain Layer (`src/cache_shield/domain/`)
- Contains pure Python value objects, entities, statistical primitives (Welch's t-test via continued-fraction regularized incomplete beta function, tie-aware Mann-Whitney U ROC-AUC), and typing `Protocol` ports.
- `tests/test_clean_architecture.py` parses every file in `domain/` with Python's `ast` module and fails CI if any external framework (`fastapi`, `pydantic`, `numpy`, `httpx`, `uvicorn`), concurrency runtime (`asyncio`), or OS/network I/O module is imported.

### 2. Application Layer (`src/cache_shield/application/`)
- **`ProtectedSemanticCacheUseCase`**:
  - **HMAC-SHA256 Partition Keys**: `HMAC(master_secret, f"{tenant_id}:{namespace_salt}")` partitions storage buckets per tenant.
  - **Per-Tenant Orthogonal Subspace Projection**: Derives a deterministic Haar-distributed orthogonal matrix $Q_t$ ($Q_t^T Q_t = I$) via QR decomposition seeded by `HMAC(master_secret, f"subspace:{partition_key}")`. Intra-tenant cosine similarity is preserved exactly ($\cos(Q_t u, Q_t v) = \cos(u, v)$), while identical prompts from different tenants map to near-orthogonal vectors ($\cos(Q_A u, Q_B u) \approx 0$).
  - **Collision, Policy, Rate & Canary Guards**: Rejects high-cosine / low-Jaccard adversarial collisions, blocks policy-violating writes, enforces sliding-window write budgets, and verifies entry HMAC canaries before serving.
- **`TieredGatewayPipelineUseCase`**:
  - Orchestrates `monitor_only`, `sampled_moderation`, and `strict_inline` serving paths.
  - Models disaggregated prefill and decode stages with live `asyncio` concurrency tracking for GPU co-residency contention.
- **`KvCacheSideChannelAuditUseCase`**:
  - Executes interleaved victim-matching vs. control prefix probes across real NumPy KV-projection compute workloads in three pool configurations (`shared_vulnerable`, `tenant_isolated`, `constant_time_padded`) and classifies timing distinguishability.
- **`EconomicsTradeoffUseCase`**:
  - Converts cluster GPU hourly pricing, throughput, cache hit rates, and profile security costs into effective `$/1M tokens` and net savings.

### 3. Infrastructure Layer (`src/cache_shield/infrastructure/`)
- Implements domain ports with fast local adapters (`DeterministicHashEmbedder` in pure NumPy, optional `OllamaEmbedder` via `httpx`, `HeuristicPolicyClassifier`, `SimulatedInferenceBackend`, `InMemoryTelemetrySink`) plus `AsyncLoadGenerator` with `tracemalloc` peak heap capture.

### 4. Interfaces Layer (`src/cache_shield/interfaces/`)
- **HTTP Gateway**: FastAPI application with Pydantic v2 schemas exposing `/health`, `/v1/infer`, `/v1/cache/stats`, `/v1/audit/side-channel`, and `/v1/economics/analyze`.
- **CLI**: `cache-shield` commands (`benchmark-profiles`, `simulate-poisoning`, `audit-kv-timing`, `economics`, `serve`).
