"""KV-cache / prefix-cache timing side-channel auditor and mitigation verifier."""

from __future__ import annotations

import hashlib
import hmac
import math
import random
import time

import numpy as np

from cache_shield.domain.entities import LeakageVerdict, SideChannelReport
from cache_shield.domain.services import compute_roc_auc, welch_t_test


class KvCacheSideChannelAuditUseCase:
    """Benchmarks shared vs. isolated prefix/KV-cache pools under timing probe attacks.

    Simulates an attacker tenant probing candidate secret prefixes populated by a victim
    tenant, measuring real wall-clock prefill execution latency across interleaved hit-probe
    and miss-probe trials. Evaluates distinguishability via Welch's t-test and ROC-AUC.
    """

    def __init__(
        self,
        master_secret: bytes = b"kv-pool-isolation-key-v1",
        kv_matrix_dim: int = 224,
        kv_layers: int = 10,
        seed: int = 1337,
    ) -> None:
        self._master_secret = master_secret
        self._kv_dim = kv_matrix_dim
        self._kv_layers = kv_layers
        self._seed = seed
        rng = np.random.default_rng(seed)
        self._vocab_size = 256
        self._vocab_table = rng.standard_normal(
            (self._vocab_size, kv_matrix_dim), dtype=np.float32
        )
        self._proj_weights = rng.standard_normal(
            (kv_layers, kv_matrix_dim, kv_matrix_dim), dtype=np.float32
        )

    def _compute_kv_blocks(self, prefix: str) -> np.ndarray:
        """Execute realistic prefix KV-projection matrix math on cache miss."""
        digest = hashlib.sha256(prefix.encode("utf-8")).digest()
        # Map 32-byte digest deterministically to 16 token IDs in [0, 255] via
        # constant-time table lookup (mirrors transformer embedding + KV projections).
        token_ids = np.frombuffer(digest[:16], dtype=np.uint8)
        acc = self._vocab_table[token_ids]
        for layer in range(self._kv_layers):
            acc = acc @ self._proj_weights[layer]
        return acc

    def _pool_key(self, pool_mode: str, tenant_id: str, prefix: str) -> str:
        prefix_hash = hashlib.sha256(prefix.encode("utf-8")).hexdigest()
        if pool_mode == "tenant_isolated":
            return hmac.new(
                self._master_secret,
                f"{tenant_id}:{prefix_hash}".encode("utf-8"),
                hashlib.sha256,
            ).hexdigest()
        # Shared pool keys only on content hash, exposing cross-tenant prefix hits.
        return prefix_hash

    @staticmethod
    def _spin_pad_until(deadline: float) -> None:
        """High-resolution constant-time release padding (avoids OS sleep jitter)."""
        while time.perf_counter() < deadline:
            pass

    @staticmethod
    def _mean_std(values: list[float]) -> tuple[float, float]:
        n = len(values)
        if n == 0:
            return 0.0, 0.0
        mean = sum(values) / n
        if n < 2:
            return mean, 0.0
        var = sum((x - mean) ** 2 for x in values) / (n - 1)
        return mean, math.sqrt(var)

    def audit_pool(
        self,
        pool_mode: str,
        samples_per_class: int = 50,
        victim_tenant: str = "tenant-victim-finance",
        attacker_tenant: str = "tenant-attacker",
        victim_secret_prefix: str = "CONFIDENTIAL_PROJECT_ORION_ACQUISITION_TERMS:",
    ) -> SideChannelReport:
        """Run interleaved prefix-probing trials and compute statistical leakage metrics.

        Supported `pool_mode`:
        - `"shared_vulnerable"`: global prefix KV pool shared across tenants.
        - `"tenant_isolated"`: HMAC tenant-partitioned KV pool (attacker always misses).
        - `"constant_time_padded"`: shared pool padded to a fixed constant-time ceiling.
        """
        if pool_mode not in {
            "shared_vulnerable",
            "tenant_isolated",
            "constant_time_padded",
        }:
            raise ValueError(f"Unsupported pool_mode: {pool_mode}")

        kv_pool: dict[str, np.ndarray] = {}

        # Warm up NumPy BLAS / CPU caches before measuring timing samples.
        for i in range(6):
            _ = self._compute_kv_blocks(f"warmup-prefix-{i}")

        rng = random.Random(self._seed + len(pool_mode))

        # Calibrate constant-time ceiling from empirical miss duration if needed.
        pad_target_sec = 0.0
        if pool_mode == "constant_time_padded":
            cal_samples: list[float] = []
            for i in range(10):
                t0 = time.perf_counter()
                _ = self._compute_kv_blocks(f"calibration-prefix-{i}")
                cal_samples.append(time.perf_counter() - t0)
            pad_target_sec = max(cal_samples) * 1.45 + 0.0004

        # Victim populates secret prefix into KV pool.
        victim_key = self._pool_key(pool_mode, victim_tenant, victim_secret_prefix)
        kv_pool[victim_key] = self._compute_kv_blocks(victim_secret_prefix)

        # Interleave target-probe (matching victim prefix) and control-probe (miss) trials
        # so CPU frequency drift cannot bias one class over the other.
        schedule: list[tuple[bool, int]] = [
            (True, i) for i in range(samples_per_class)
        ] + [(False, i) for i in range(samples_per_class)]
        rng.shuffle(schedule)

        # Pre-allocate equal-length control prefixes outside the timed region so
        # string allocation and length differences cannot introduce micro-bias.
        target_len = len(victim_secret_prefix)
        control_prefixes: list[str] = []
        for idx in range(samples_per_class):
            raw_ctrl = f"CONTROL_PREFIX_{idx:04d}_{rng.randint(100000, 999999)}:"
            if len(raw_ctrl) < target_len:
                raw_ctrl = raw_ctrl.ljust(target_len, "X")
            else:
                raw_ctrl = raw_ctrl[:target_len]
            control_prefixes.append(raw_ctrl)

        target_probe_ms: list[float] = []
        control_probe_ms: list[float] = []

        for is_target_probe, idx in schedule:
            probe_prefix = (
                victim_secret_prefix if is_target_probe else control_prefixes[idx]
            )
            lookup_key = self._pool_key(pool_mode, attacker_tenant, probe_prefix)

            t0 = time.perf_counter()
            cached = kv_pool.get(lookup_key)
            if cached is not None:
                # Lightweight KV handle reuse (O(1) reference + tiny header check).
                _ = float(cached[0, 0])
            else:
                _ = self._compute_kv_blocks(probe_prefix)

            if pool_mode == "constant_time_padded":
                self._spin_pad_until(t0 + pad_target_sec)

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if is_target_probe:
                target_probe_ms.append(elapsed_ms)
            else:
                control_probe_ms.append(elapsed_ms)

        hit_mean, hit_std = self._mean_std(target_probe_ms)
        miss_mean, miss_std = self._mean_std(control_probe_ms)
        delta_ms = miss_mean - hit_mean

        # Welch t-test: positive t means control (miss) is slower than target (hit).
        t_stat, p_value = welch_t_test(control_probe_ms, target_probe_ms)
        roc_auc = compute_roc_auc(control_probe_ms, target_probe_ms)
        # Symmetric distinguishability score (0.5 = random, 1.0 = perfect separation).
        distinguishability_auc = max(roc_auc, 1.0 - roc_auc)

        if p_value < 0.01 and distinguishability_auc >= 0.72 and abs(delta_ms) > 0.05:
            verdict = LeakageVerdict.LEAKY
            mitigated = False
            notes = (
                "Statistically significant timing channel detected: attacker can distinguish "
                "victim-cached prefixes from uncached prefixes."
            )
        elif p_value < 0.05 and distinguishability_auc >= 0.65:
            verdict = LeakageVerdict.BORDERLINE
            mitigated = False
            notes = (
                "Weak timing separation observed; tighten constant-time padding or enforce "
                "strict per-tenant KV isolation."
            )
        else:
            verdict = LeakageVerdict.SAFE
            mitigated = True
            notes = (
                "No statistically significant cross-tenant prefix timing leakage detected; "
                "hit/miss probe distributions overlap."
            )

        return SideChannelReport(
            pool_mode=pool_mode,
            samples_per_class=samples_per_class,
            hit_mean_ms=round(hit_mean, 4),
            hit_std_ms=round(hit_std, 4),
            miss_mean_ms=round(miss_mean, 4),
            miss_std_ms=round(miss_std, 4),
            delta_ms=round(delta_ms, 4),
            welch_t_stat=round(t_stat, 4),
            p_value=float(f"{p_value:.6e}"),
            roc_auc=round(roc_auc, 4),
            verdict=verdict,
            mitigation_verified=mitigated,
            notes=notes,
        )

    def audit_all_modes(self, samples_per_class: int = 50) -> list[SideChannelReport]:
        """Run comparative audit across vulnerable shared pool and both mitigations."""
        return [
            self.audit_pool("shared_vulnerable", samples_per_class=samples_per_class),
            self.audit_pool("tenant_isolated", samples_per_class=samples_per_class),
            self.audit_pool("constant_time_padded", samples_per_class=samples_per_class),
        ]
