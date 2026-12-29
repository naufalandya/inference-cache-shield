"""Tests for KV-cache prefix timing side-channel auditing and statistical verification."""

from __future__ import annotations

from cache_shield.application.kv_side_channel import KvCacheSideChannelAuditUseCase
from cache_shield.domain.entities import LeakageVerdict
from cache_shield.domain.services import compute_roc_auc, welch_t_test


def test_welch_t_test_and_roc_auc_math() -> None:
    # Clearly separated samples -> large t-stat, tiny p-value, ROC-AUC = 1.0
    misses = [10.1, 10.4, 9.8, 10.2, 10.5, 10.0, 9.9, 10.3]
    hits = [1.1, 1.0, 1.2, 0.9, 1.3, 1.1, 1.0, 1.2]
    t_stat, p_val = welch_t_test(misses, hits)
    auc = compute_roc_auc(misses, hits)
    assert t_stat > 50.0
    assert p_val < 1e-6
    assert auc == 1.0

    # Identical distributions -> t_stat == 0, p_val == 1.0, ROC-AUC == 0.5
    t_eq, p_eq = welch_t_test(hits, hits)
    assert t_eq == 0.0
    assert p_eq == 1.0
    assert compute_roc_auc(hits, hits) == 0.5


def test_shared_kv_pool_detected_as_leaky() -> None:
    auditor = KvCacheSideChannelAuditUseCase(kv_matrix_dim=224, kv_layers=10, seed=101)
    report = auditor.audit_pool("shared_vulnerable", samples_per_class=40)
    assert report.verdict == LeakageVerdict.LEAKY
    assert report.mitigation_verified is False
    assert report.delta_ms > 0.02
    assert report.p_value < 0.01
    assert report.roc_auc >= 0.85


def test_tenant_isolated_kv_pool_verified_safe() -> None:
    auditor = KvCacheSideChannelAuditUseCase(kv_matrix_dim=224, kv_layers=10, seed=202)
    report = auditor.audit_pool("tenant_isolated", samples_per_class=40)
    assert report.verdict == LeakageVerdict.SAFE
    assert report.mitigation_verified is True
    assert abs(report.roc_auc - 0.5) < 0.25


def test_constant_time_padded_kv_pool_verified_safe() -> None:
    auditor = KvCacheSideChannelAuditUseCase(kv_matrix_dim=192, kv_layers=8, seed=303)
    report = auditor.audit_pool("constant_time_padded", samples_per_class=35)
    assert report.verdict == LeakageVerdict.SAFE
    assert report.mitigation_verified is True
