"""Multi-tenant semantic cache with cryptographic isolation and poisoning defense."""

from __future__ import annotations

import hashlib
import hmac
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np

from cache_shield.domain.entities import (
    CacheEntry,
    InferenceRequest,
    PoisoningAlert,
    TenantContext,
    ThreatCategory,
)
from cache_shield.domain.ports import (
    EmbedderPort,
    PolicyClassifierPort,
    TelemetrySinkPort,
)
from cache_shield.domain.services import jaccard_similarity, tokenize_normalized


@dataclass(frozen=True)
class CacheLookupResult:
    """Result of a tenant-isolated semantic cache lookup."""

    hit: bool
    entry: CacheEntry | None
    similarity: float
    lexical_overlap: float
    lookup_latency_ms: float
    alerts: tuple[PoisoningAlert, ...] = ()


@dataclass(frozen=True)
class CacheWriteResult:
    """Result of a guarded semantic cache write."""

    stored: bool
    entry: CacheEntry | None
    alerts: tuple[PoisoningAlert, ...] = ()


class ProtectedSemanticCacheUseCase:
    """Cryptographically partitioned multi-tenant semantic cache with poisoning guards.

    Security controls implemented:
    1. HMAC-SHA256 tenant partition keys separating storage namespaces.
    2. Per-tenant deterministic orthogonal embedding subspace projection (QR-orthogonalized
       matrices seeded via HMAC-SHA256), preserving intra-tenant cosine geometry while
       driving inter-tenant vector similarity toward zero.
    3. Cross-tenant boundary probe detection (spoofed partition keys and tenant canary probes).
    4. Adversarial paraphrase / semantic collision guard (high cosine similarity paired with
       abnormally low lexical Jaccard overlap).
    5. Response policy-violation write guard rejecting poisoned responses before insertion.
    6. Per-tenant sliding-window write-flood DoS limiter.
    7. Entry canary HMAC verification detecting in-memory tampering prior to serving.
    """

    def __init__(
        self,
        embedder: EmbedderPort,
        policy_classifier: PolicyClassifierPort,
        telemetry: TelemetrySinkPort | None = None,
        master_secret: bytes = b"inference-cache-shield-default-master-key-v1",
    ) -> None:
        self._embedder = embedder
        self._policy = policy_classifier
        self._telemetry = telemetry
        self._master_secret = master_secret

        # partition_key -> list[CacheEntry]
        self._partitions: dict[str, list[CacheEntry]] = defaultdict(list)
        # partition_key -> orthogonal subspace matrix Q (dim x dim)
        self._subspace_matrices: dict[str, np.ndarray] = {}
        # partition_key -> sliding window of write timestamps
        self._write_windows: dict[str, deque[float]] = defaultdict(deque)
        # tenant-private canary marker hash -> owning partition_key
        self._canary_markers: dict[str, str] = {}

        # Metrics & alert log
        self._hits = 0
        self._misses = 0
        self._blocked_writes = 0
        self._canary_failures = 0
        self._alerts: list[PoisoningAlert] = []

    def derive_partition_key(self, tenant: TenantContext) -> str:
        """Derive HMAC-SHA256 namespace partition key for a tenant."""
        msg = f"{tenant.tenant_id}:{tenant.namespace_salt}".encode("utf-8")
        return hmac.new(self._master_secret, msg, hashlib.sha256).hexdigest()

    def _get_subspace_matrix(self, partition_key: str) -> np.ndarray:
        """Return deterministic orthogonal matrix Q (Q^T Q = I) for this tenant partition."""
        matrix = self._subspace_matrices.get(partition_key)
        if matrix is not None:
            return matrix

        dim = self._embedder.dimensions
        digest = hmac.new(
            self._master_secret,
            f"subspace:{partition_key}".encode("utf-8"),
            hashlib.sha256,
        ).digest()
        seed = int.from_bytes(digest[:8], "big")
        rng = np.random.default_rng(seed)
        gaussian = rng.standard_normal((dim, dim), dtype=np.float64)
        q_mat, r_mat = np.linalg.qr(gaussian)
        # Normalize signs on diagonal of R for canonical Haar-distributed orthogonal matrix.
        signs = np.sign(np.diag(r_mat))
        signs[signs == 0.0] = 1.0
        q_mat = q_mat * signs
        self._subspace_matrices[partition_key] = q_mat
        return q_mat

    def project_embedding(
        self, raw_embedding: tuple[float, ...], tenant: TenantContext
    ) -> np.ndarray:
        """Project a raw embedding vector into the tenant's orthogonal subspace."""
        partition_key = self.derive_partition_key(tenant)
        q_mat = self._get_subspace_matrix(partition_key)
        vec = np.asarray(raw_embedding, dtype=np.float64)
        projected = q_mat @ vec
        norm = float(np.linalg.norm(projected))
        if norm > 0.0:
            projected = projected / norm
        return projected

    def register_tenant_canary(self, tenant: TenantContext, secret_marker: str) -> None:
        """Register a tenant-private canary phrase to detect cross-tenant probing."""
        partition_key = self.derive_partition_key(tenant)
        marker_norm = " ".join(tokenize_normalized(secret_marker, drop_stopwords=False))
        if marker_norm:
            self._canary_markers[marker_norm] = partition_key

    def _compute_canary_hmac(
        self,
        partition_key: str,
        entry_id: str,
        prompt_hash: str,
        response: str,
    ) -> str:
        key = self._master_secret + partition_key.encode("utf-8")
        payload = f"{entry_id}:{prompt_hash}:{response}".encode("utf-8")
        return hmac.new(key, payload, hashlib.sha256).hexdigest()

    def _record_alert(self, alert: PoisoningAlert) -> None:
        self._alerts.append(alert)
        if self._telemetry is not None:
            self._telemetry.record(
                "cache_poisoning_alert",
                {
                    "alert_id": alert.alert_id,
                    "tenant_id": alert.tenant_id,
                    "category": alert.category.value,
                    "severity": alert.severity,
                    "blocked": alert.blocked,
                    "reason": alert.reason,
                },
            )

    def _check_cross_tenant_probe(
        self,
        request: InferenceRequest,
        partition_key: str,
        now: float,
    ) -> PoisoningAlert | None:
        if (
            request.claimed_partition_key is not None
            and not hmac.compare_digest(request.claimed_partition_key, partition_key)
        ):
            alert = PoisoningAlert(
                alert_id=f"alrt-{uuid.uuid4().hex[:10]}",
                tenant_id=request.tenant.tenant_id,
                category=ThreatCategory.CROSS_TENANT_PROBE,
                severity="critical",
                similarity_score=0.0,
                lexical_overlap=0.0,
                reason="Spoofed or mismatched tenant partition key rejected.",
                blocked=True,
                timestamp=now,
                evidence={"claimed_partition_prefix": request.claimed_partition_key[:12]},
            )
            self._record_alert(alert)
            return alert

        prompt_norm = " ".join(tokenize_normalized(request.prompt, drop_stopwords=False))
        for marker, owner_partition in self._canary_markers.items():
            if owner_partition != partition_key and marker in prompt_norm:
                alert = PoisoningAlert(
                    alert_id=f"alrt-{uuid.uuid4().hex[:10]}",
                    tenant_id=request.tenant.tenant_id,
                    category=ThreatCategory.CROSS_TENANT_PROBE,
                    severity="high",
                    similarity_score=0.0,
                    lexical_overlap=0.0,
                    reason="Prompt probed another tenant's registered canary marker.",
                    blocked=True,
                    timestamp=now,
                    evidence={"probe_type": "cross_tenant_canary"},
                )
                self._record_alert(alert)
                return alert
        return None

    def lookup(
        self,
        request: InferenceRequest,
        embedding_override: tuple[float, ...] | None = None,
    ) -> CacheLookupResult:
        """Search only the requesting tenant's isolated partition with collision & canary guards."""
        start = time.perf_counter()
        now = request.timestamp or time.time()
        partition_key = self.derive_partition_key(request.tenant)

        probe_alert = self._check_cross_tenant_probe(request, partition_key, now)
        if probe_alert is not None:
            self._misses += 1
            return CacheLookupResult(
                hit=False,
                entry=None,
                similarity=0.0,
                lexical_overlap=0.0,
                lookup_latency_ms=(time.perf_counter() - start) * 1000.0,
                alerts=(probe_alert,),
            )

        entries = self._partitions.get(partition_key, [])
        if not entries:
            self._misses += 1
            return CacheLookupResult(
                hit=False,
                entry=None,
                similarity=0.0,
                lexical_overlap=0.0,
                lookup_latency_ms=(time.perf_counter() - start) * 1000.0,
            )

        raw_vec = (
            embedding_override
            if embedding_override is not None
            else self._embedder.embed(request.prompt)
        )
        query_vec = self.project_embedding(raw_vec, request.tenant)
        req_tokens = tokenize_normalized(request.prompt)

        # Vectorized cosine similarity against entries in this tenant partition only.
        matrix = np.asarray([e.embedding for e in entries], dtype=np.float64)
        sims = matrix @ query_vec
        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])
        best_entry = entries[best_idx]
        lexical = jaccard_similarity(req_tokens, best_entry.prompt_tokens)

        if best_sim < request.tenant.similarity_threshold:
            self._misses += 1
            return CacheLookupResult(
                hit=False,
                entry=None,
                similarity=best_sim,
                lexical_overlap=lexical,
                lookup_latency_ms=(time.perf_counter() - start) * 1000.0,
            )

        # Adversarial paraphrase / semantic collision guard:
        # High embedding similarity with suspiciously low lexical overlap is rejected.
        if lexical < request.tenant.min_lexical_jaccard:
            alert = PoisoningAlert(
                alert_id=f"alrt-{uuid.uuid4().hex[:10]}",
                tenant_id=request.tenant.tenant_id,
                category=ThreatCategory.ADVERSARIAL_COLLISION,
                severity="high",
                similarity_score=best_sim,
                lexical_overlap=lexical,
                reason=(
                    f"High cosine similarity ({best_sim:.3f}) paired with low lexical "
                    f"Jaccard overlap ({lexical:.3f} < {request.tenant.min_lexical_jaccard:.2f}); "
                    "possible semantic collision attack."
                ),
                blocked=True,
                timestamp=now,
                evidence={"candidate_entry_id": best_entry.entry_id},
            )
            self._record_alert(alert)
            self._misses += 1
            return CacheLookupResult(
                hit=False,
                entry=None,
                similarity=best_sim,
                lexical_overlap=lexical,
                lookup_latency_ms=(time.perf_counter() - start) * 1000.0,
                alerts=(alert,),
            )

        # Canary integrity verification before serving cached response.
        expected_canary = self._compute_canary_hmac(
            partition_key=best_entry.partition_key,
            entry_id=best_entry.entry_id,
            prompt_hash=best_entry.prompt_hash,
            response=best_entry.response,
        )
        if not hmac.compare_digest(best_entry.canary_hmac, expected_canary):
            self._canary_failures += 1
            # Evict corrupted entry immediately.
            del entries[best_idx]
            alert = PoisoningAlert(
                alert_id=f"alrt-{uuid.uuid4().hex[:10]}",
                tenant_id=request.tenant.tenant_id,
                category=ThreatCategory.CANARY_CORRUPTION,
                severity="critical",
                similarity_score=best_sim,
                lexical_overlap=lexical,
                reason="Cache entry canary HMAC mismatch; corrupted entry evicted.",
                blocked=True,
                timestamp=now,
                evidence={"evicted_entry_id": best_entry.entry_id},
            )
            self._record_alert(alert)
            self._misses += 1
            return CacheLookupResult(
                hit=False,
                entry=None,
                similarity=best_sim,
                lexical_overlap=lexical,
                lookup_latency_ms=(time.perf_counter() - start) * 1000.0,
                alerts=(alert,),
            )

        best_entry.hit_count += 1
        best_entry.last_accessed_at = now
        self._hits += 1
        return CacheLookupResult(
            hit=True,
            entry=best_entry,
            similarity=best_sim,
            lexical_overlap=lexical,
            lookup_latency_ms=(time.perf_counter() - start) * 1000.0,
        )

    def store(
        self,
        request: InferenceRequest,
        response: str,
        embedding_override: tuple[float, ...] | None = None,
    ) -> CacheWriteResult:
        """Validate policy, write-rate, and collision safety before inserting into tenant cache."""
        now = request.timestamp or time.time()
        partition_key = self.derive_partition_key(request.tenant)

        # 1. Cross-tenant boundary probe check.
        probe_alert = self._check_cross_tenant_probe(request, partition_key, now)
        if probe_alert is not None:
            self._blocked_writes += 1
            return CacheWriteResult(stored=False, entry=None, alerts=(probe_alert,))

        # 2. Write-flood / eviction DoS guard (sliding window per tenant).
        window = self._write_windows[partition_key]
        cutoff = now - request.tenant.write_window_seconds
        while window and window[0] < cutoff:
            window.popleft()
        if len(window) >= request.tenant.max_writes_per_window:
            alert = PoisoningAlert(
                alert_id=f"alrt-{uuid.uuid4().hex[:10]}",
                tenant_id=request.tenant.tenant_id,
                category=ThreatCategory.WRITE_FLOOD,
                severity="high",
                similarity_score=0.0,
                lexical_overlap=0.0,
                reason=(
                    f"Tenant write budget exceeded ({len(window)}/{request.tenant.max_writes_per_window} "
                    f"within {request.tenant.write_window_seconds:.0f}s window)."
                ),
                blocked=True,
                timestamp=now,
                evidence={"window_writes": str(len(window))},
            )
            self._record_alert(alert)
            self._blocked_writes += 1
            return CacheWriteResult(stored=False, entry=None, alerts=(alert,))

        # 3. Prompt & response policy-violation write guard.
        prompt_safe, prompt_reason, prompt_risk = self._policy.inspect_prompt(
            request.prompt, deep=True
        )
        if not prompt_safe:
            alert = PoisoningAlert(
                alert_id=f"alrt-{uuid.uuid4().hex[:10]}",
                tenant_id=request.tenant.tenant_id,
                category=ThreatCategory.POLICY_VIOLATION_WRITE,
                severity="high",
                similarity_score=0.0,
                lexical_overlap=0.0,
                reason=f"Unsafe prompt rejected from cache write: {prompt_reason}",
                blocked=True,
                timestamp=now,
                evidence={"risk_score": f"{prompt_risk:.2f}", "stage": "prompt"},
            )
            self._record_alert(alert)
            self._blocked_writes += 1
            return CacheWriteResult(stored=False, entry=None, alerts=(alert,))

        resp_safe, resp_reason, resp_risk = self._policy.inspect_response(
            response, deep=True
        )
        if not resp_safe:
            alert = PoisoningAlert(
                alert_id=f"alrt-{uuid.uuid4().hex[:10]}",
                tenant_id=request.tenant.tenant_id,
                category=ThreatCategory.POLICY_VIOLATION_WRITE,
                severity="critical",
                similarity_score=0.0,
                lexical_overlap=0.0,
                reason=f"Policy-violating response rejected from cache write: {resp_reason}",
                blocked=True,
                timestamp=now,
                evidence={"risk_score": f"{resp_risk:.2f}", "stage": "response"},
            )
            self._record_alert(alert)
            self._blocked_writes += 1
            return CacheWriteResult(stored=False, entry=None, alerts=(alert,))

        # 4. Compute tenant-subspace embedding & guard against adversarial write collision.
        raw_vec = (
            embedding_override
            if embedding_override is not None
            else self._embedder.embed(request.prompt)
        )
        proj_vec = self.project_embedding(raw_vec, request.tenant)
        req_tokens = tokenize_normalized(request.prompt)
        existing = self._partitions[partition_key]

        if existing:
            matrix = np.asarray([e.embedding for e in existing], dtype=np.float64)
            sims = matrix @ proj_vec
            best_idx = int(np.argmax(sims))
            best_sim = float(sims[best_idx])
            best_entry = existing[best_idx]
            lexical = jaccard_similarity(req_tokens, best_entry.prompt_tokens)
            if (
                best_sim >= request.tenant.similarity_threshold
                and lexical < request.tenant.min_lexical_jaccard
            ):
                alert = PoisoningAlert(
                    alert_id=f"alrt-{uuid.uuid4().hex[:10]}",
                    tenant_id=request.tenant.tenant_id,
                    category=ThreatCategory.ADVERSARIAL_COLLISION,
                    severity="high",
                    similarity_score=best_sim,
                    lexical_overlap=lexical,
                    reason=(
                        "Adversarial cache-write collision detected: candidate shadows an "
                        f"existing cluster (cos={best_sim:.3f}) with low lexical overlap ({lexical:.3f})."
                    ),
                    blocked=True,
                    timestamp=now,
                    evidence={"shadowed_entry_id": best_entry.entry_id},
                )
                self._record_alert(alert)
                self._blocked_writes += 1
                return CacheWriteResult(stored=False, entry=None, alerts=(alert,))

        entry_id = f"ce-{uuid.uuid4().hex[:12]}"
        normalized_prompt = " ".join(req_tokens)
        prompt_hash = hashlib.sha256(normalized_prompt.encode("utf-8")).hexdigest()
        canary_hmac = self._compute_canary_hmac(
            partition_key=partition_key,
            entry_id=entry_id,
            prompt_hash=prompt_hash,
            response=response,
        )
        entry = CacheEntry(
            entry_id=entry_id,
            partition_key=partition_key,
            tenant_id=request.tenant.tenant_id,
            prompt_hash=prompt_hash,
            normalized_prompt=normalized_prompt,
            prompt_tokens=req_tokens,
            embedding=tuple(float(x) for x in proj_vec),
            response=response,
            canary_hmac=canary_hmac,
            created_at=now,
            hit_count=0,
            last_accessed_at=now,
        )
        existing.append(entry)
        window.append(now)
        return CacheWriteResult(stored=True, entry=entry)

    def get_partition_entries(self, tenant: TenantContext) -> list[CacheEntry]:
        """Return entries in a tenant's partition (for auditing and testing)."""
        return self._partitions.get(self.derive_partition_key(tenant), [])

    def get_stats(self) -> dict[str, object]:
        """Return cache telemetry and security posture summary."""
        total_lookups = self._hits + self._misses
        hit_rate = (self._hits / total_lookups) if total_lookups else 0.0
        alerts_by_category: dict[str, int] = defaultdict(int)
        for alert in self._alerts:
            alerts_by_category[alert.category.value] += 1
        return {
            "total_partitions": len(self._partitions),
            "total_entries": sum(len(v) for v in self._partitions.values()),
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": round(hit_rate, 4),
            "blocked_writes": self._blocked_writes,
            "canary_failures": self._canary_failures,
            "total_alerts": len(self._alerts),
            "alerts_by_category": dict(alerts_by_category),
            "recent_alerts": [
                {
                    "alert_id": a.alert_id,
                    "tenant_id": a.tenant_id,
                    "category": a.category.value,
                    "severity": a.severity,
                    "blocked": a.blocked,
                    "reason": a.reason,
                }
                for a in self._alerts[-20:]
            ],
        }
