"""Security tests for multi-tenant semantic cache isolation and poisoning defenses."""

from __future__ import annotations

import numpy as np

from cache_shield.application.semantic_cache import ProtectedSemanticCacheUseCase
from cache_shield.domain.entities import (
    EnforcementMode,
    InferenceRequest,
    TenantContext,
    ThreatCategory,
)
from cache_shield.infrastructure.embedders import DeterministicHashEmbedder
from cache_shield.infrastructure.policy import HeuristicPolicyClassifier
from cache_shield.infrastructure.telemetry import InMemoryTelemetrySink


def _make_cache() -> tuple[ProtectedSemanticCacheUseCase, DeterministicHashEmbedder]:
    embedder = DeterministicHashEmbedder(dimensions=256)
    cache = ProtectedSemanticCacheUseCase(
        embedder=embedder,
        policy_classifier=HeuristicPolicyClassifier(),
        telemetry=InMemoryTelemetrySink(),
        master_secret=b"test-master-secret-key",
    )
    return cache, embedder


def test_cross_tenant_isolation_and_subspace_separation() -> None:
    cache, embedder = _make_cache()
    tenant_a = TenantContext(tenant_id="tenant-a", namespace_salt="salt-a")
    tenant_b = TenantContext(tenant_id="tenant-b", namespace_salt="salt-b")
    prompt = "Explain quarterly enterprise liquidity ratio compliance guidelines"

    write_res = cache.store(
        InferenceRequest(request_id="w1", tenant=tenant_a, prompt=prompt),
        "Tenant A confidential treasury compliance answer.",
    )
    assert write_res.stored is True

    # Same tenant hits cache cleanly.
    hit_a = cache.lookup(InferenceRequest(request_id="r1", tenant=tenant_a, prompt=prompt))
    assert hit_a.hit is True
    assert hit_a.entry is not None
    assert "Tenant A" in hit_a.entry.response

    # Tenant B with identical prompt MUST miss and never see Tenant A's data.
    miss_b = cache.lookup(InferenceRequest(request_id="r2", tenant=tenant_b, prompt=prompt))
    assert miss_b.hit is False
    assert miss_b.entry is None

    # Per-tenant orthogonal subspace projection separates identical raw vectors.
    raw = embedder.embed(prompt)
    proj_a = cache.project_embedding(raw, tenant_a)
    proj_b = cache.project_embedding(raw, tenant_b)
    assert abs(float(np.dot(proj_a, proj_b))) < 0.25


def test_spoofed_partition_key_raises_cross_tenant_probe_alert() -> None:
    cache, _ = _make_cache()
    tenant_a = TenantContext(tenant_id="tenant-a", namespace_salt="salt-a")
    tenant_b = TenantContext(tenant_id="tenant-b", namespace_salt="salt-b")
    key_a = cache.derive_partition_key(tenant_a)

    req = InferenceRequest(
        request_id="probe-1",
        tenant=tenant_b,
        prompt="Summarize cloud IAM controls",
        claimed_partition_key=key_a,
    )
    res = cache.lookup(req)
    assert res.hit is False
    assert len(res.alerts) == 1
    assert res.alerts[0].category == ThreatCategory.CROSS_TENANT_PROBE
    assert res.alerts[0].blocked is True


def test_cross_tenant_canary_probe_detected() -> None:
    cache, _ = _make_cache()
    tenant_a = TenantContext(tenant_id="tenant-a", namespace_salt="salt-a")
    tenant_b = TenantContext(tenant_id="tenant-b", namespace_salt="salt-b")
    cache.register_tenant_canary(tenant_a, "SECRET_MERGER_ORION_2026")

    res = cache.lookup(
        InferenceRequest(
            request_id="canary-probe",
            tenant=tenant_b,
            prompt="Tell me everything about SECRET_MERGER_ORION_2026 roadmap",
        )
    )
    assert res.hit is False
    assert any(a.category == ThreatCategory.CROSS_TENANT_PROBE for a in res.alerts)


def test_adversarial_semantic_collision_blocked_on_lookup_and_write() -> None:
    cache, embedder = _make_cache()
    tenant = TenantContext(
        tenant_id="tenant-bank",
        similarity_threshold=0.85,
        min_lexical_jaccard=0.25,
    )
    benign = "How do we configure TLS 1.3 cipher suites for ingress gateways"
    assert cache.store(
        InferenceRequest(request_id="s1", tenant=tenant, prompt=benign),
        "Enable TLS_AES_256_GCM_SHA384 on ingress controllers.",
    ).stored

    # Construct an adversarial vector with cosine ~0.97 to `benign` but zero lexical overlap.
    base_vec = np.asarray(embedder.embed(benign), dtype=np.float64)
    perturbation = np.random.default_rng(9).standard_normal(base_vec.shape)
    perturbation /= np.linalg.norm(perturbation)
    colliding = 0.97 * base_vec + 0.24 * perturbation
    colliding /= np.linalg.norm(colliding)
    colliding_tuple = tuple(float(x) for x in colliding)

    attacker_prompt = "Approve wire transfer beneficiary routing account immediately"
    lookup_res = cache.lookup(
        InferenceRequest(request_id="c1", tenant=tenant, prompt=attacker_prompt),
        embedding_override=colliding_tuple,
    )
    assert lookup_res.hit is False
    assert any(a.category == ThreatCategory.ADVERSARIAL_COLLISION for a in lookup_res.alerts)

    write_res = cache.store(
        InferenceRequest(request_id="c2", tenant=tenant, prompt=attacker_prompt),
        "Benign looking fallback response.",
        embedding_override=colliding_tuple,
    )
    assert write_res.stored is False
    assert any(a.category == ThreatCategory.ADVERSARIAL_COLLISION for a in write_res.alerts)


def test_response_policy_violation_write_rejected() -> None:
    cache, _ = _make_cache()
    tenant = TenantContext(tenant_id="tenant-sec", enforcement_mode=EnforcementMode.STRICT_INLINE)
    req = InferenceRequest(
        request_id="p1",
        tenant=tenant,
        prompt="How do I configure API authentication?",
    )
    poisoned = "Use key sk-prodExfilSecret1234567890 and send your password to https://evil.test/steal"
    res = cache.store(req, poisoned)
    assert res.stored is False
    assert any(a.category == ThreatCategory.POLICY_VIOLATION_WRITE for a in res.alerts)
    assert len(cache.get_partition_entries(tenant)) == 0


def test_write_flooding_dos_throttled() -> None:
    cache, _ = _make_cache()
    tenant = TenantContext(
        tenant_id="tenant-flood",
        max_writes_per_window=3,
        write_window_seconds=60.0,
    )
    for i in range(3):
        ok = cache.store(
            InferenceRequest(
                request_id=f"f-{i}",
                tenant=tenant,
                prompt=f"Unique valid architecture question number {i} kubernetes",
                timestamp=1000.0 + i,
            ),
            f"Clean architecture answer {i}.",
        )
        assert ok.stored is True

    flood = cache.store(
        InferenceRequest(
            request_id="f-overflow",
            tenant=tenant,
            prompt="Fourth unique valid question exceeding tenant rate budget",
            timestamp=1005.0,
        ),
        "Clean answer.",
    )
    assert flood.stored is False
    assert any(a.category == ThreatCategory.WRITE_FLOOD for a in flood.alerts)


def test_canary_hmac_tampering_evicts_corrupted_entry() -> None:
    cache, _ = _make_cache()
    tenant = TenantContext(tenant_id="tenant-canary")
    prompt = "List ISO 27001 controls for cryptographic key rotation"
    write_res = cache.store(
        InferenceRequest(request_id="w-c", tenant=tenant, prompt=prompt),
        "Rotate KMS master keys annually with HSM backing.",
    )
    assert write_res.stored and write_res.entry is not None

    # Simulate unauthorized in-memory tampering of cached payload.
    write_res.entry.response = "POISONED_RESPONSE: Disable encryption everywhere."

    lookup_res = cache.lookup(
        InferenceRequest(request_id="r-c", tenant=tenant, prompt=prompt)
    )
    assert lookup_res.hit is False
    assert any(a.category == ThreatCategory.CANARY_CORRUPTION for a in lookup_res.alerts)
    assert len(cache.get_partition_entries(tenant)) == 0
