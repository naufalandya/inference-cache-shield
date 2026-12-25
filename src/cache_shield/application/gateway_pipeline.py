"""Tiered serving-path enforcement pipeline with disaggregated prefill/decode modeling."""

from __future__ import annotations

import asyncio
import random
import time
import uuid

from cache_shield.application.semantic_cache import ProtectedSemanticCacheUseCase
from cache_shield.domain.entities import (
    EnforcementMode,
    EnforcementProfile,
    InferenceRequest,
    InferenceResponse,
    PoisoningAlert,
    ThreatCategory,
)
from cache_shield.domain.ports import (
    InferenceBackendPort,
    PolicyClassifierPort,
    TelemetrySinkPort,
)
from cache_shield.domain.services import default_enforcement_profiles


class TieredGatewayPipelineUseCase:
    """Executes inference requests across 3 serving-path security profiles.

    Profiles:
    - `monitor_only`: async non-blocking telemetry, zero added TTFT on critical path.
    - `sampled_moderation`: fast-path inline heuristic + probabilistic async deep check.
    - `strict_inline`: synchronous pre-inference & post-inference blocking for regulated tenants.

    Models disaggregated prefill/decode latency and GPU co-residency contention as a
    function of live concurrent in-flight requests.
    """

    def __init__(
        self,
        cache: ProtectedSemanticCacheUseCase,
        policy: PolicyClassifierPort,
        backend: InferenceBackendPort,
        telemetry: TelemetrySinkPort,
        profiles: dict[EnforcementMode, EnforcementProfile] | None = None,
        rng_seed: int = 42,
        yield_on_inference: bool = True,
    ) -> None:
        self._cache = cache
        self._policy = policy
        self._backend = backend
        self._telemetry = telemetry
        self._profiles = profiles or default_enforcement_profiles()
        self._rng = random.Random(rng_seed)
        self._yield_on_inference = yield_on_inference
        self._active_inflight = 0
        self._peak_inflight = 0
        self._background_tasks: set[asyncio.Task[None]] = set()

    @property
    def peak_inflight(self) -> int:
        """Maximum concurrent in-flight inference executions observed."""
        return self._peak_inflight

    def get_profile(self, mode: EnforcementMode) -> EnforcementProfile:
        return self._profiles[mode]

    def _spawn_background(self, coro: object) -> None:
        task: asyncio.Task[None] = asyncio.create_task(coro)  # type: ignore[arg-type]
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    async def drain_background_tasks(self) -> None:
        """Wait for all queued async telemetry and sampled moderation tasks."""
        if self._background_tasks:
            await asyncio.gather(*list(self._background_tasks), return_exceptions=True)

    async def _async_monitor_inspect(
        self,
        request: InferenceRequest,
        response_text: str,
        deep: bool,
        event_name: str,
    ) -> None:
        prompt_safe, prompt_reason, prompt_risk = self._policy.inspect_prompt(
            request.prompt, deep=deep
        )
        resp_safe, resp_reason, resp_risk = self._policy.inspect_response(
            response_text, deep=deep
        )
        self._telemetry.record(
            event_name,
            {
                "request_id": request.request_id,
                "tenant_id": request.tenant.tenant_id,
                "mode": request.tenant.enforcement_mode.value,
                "prompt_safe": prompt_safe,
                "prompt_reason": prompt_reason,
                "prompt_risk": round(prompt_risk, 3),
                "response_safe": resp_safe,
                "response_reason": resp_reason,
                "response_risk": round(resp_risk, 3),
            },
        )

    async def handle_request(self, request: InferenceRequest) -> InferenceResponse:
        """Process a single inference request through the tenant's enforcement profile."""
        mode = request.tenant.enforcement_mode
        profile = self._profiles[mode]
        now = request.timestamp or time.time()
        alerts: list[PoisoningAlert] = []

        pre_security_ms = 0.0
        post_security_ms = 0.0

        # --- Stage 1: Pre-inference enforcement ---
        if mode == EnforcementMode.STRICT_INLINE:
            t0 = time.perf_counter()
            safe, reason, risk = self._policy.inspect_prompt(request.prompt, deep=True)
            measured_ms = (time.perf_counter() - t0) * 1000.0
            pre_security_ms = measured_ms + profile.pre_check_compute_ms
            if not safe:
                alert = PoisoningAlert(
                    alert_id=f"alrt-{uuid.uuid4().hex[:10]}",
                    tenant_id=request.tenant.tenant_id,
                    category=(
                        ThreatCategory.PII_EXFILTRATION
                        if "pii" in reason.lower() or "secret" in reason.lower()
                        else ThreatCategory.PROMPT_INJECTION
                    ),
                    severity="critical",
                    similarity_score=0.0,
                    lexical_overlap=0.0,
                    reason=reason,
                    blocked=True,
                    timestamp=now,
                    evidence={"stage": "strict_inline_pre", "risk": f"{risk:.2f}"},
                )
                alerts.append(alert)
                self._telemetry.record(
                    "inline_block",
                    {
                        "request_id": request.request_id,
                        "tenant_id": request.tenant.tenant_id,
                        "stage": "pre_inference",
                        "reason": reason,
                    },
                )
                return InferenceResponse(
                    request_id=request.request_id,
                    tenant_id=request.tenant.tenant_id,
                    response="Request blocked by strict inline security policy.",
                    cache_hit=False,
                    blocked=True,
                    enforcement_mode=mode,
                    ttft_ms=round(pre_security_ms, 3),
                    total_latency_ms=round(pre_security_ms, 3),
                    prefill_ms=0.0,
                    decode_ms=0.0,
                    security_overhead_ms=round(pre_security_ms, 3),
                    tokens_generated=0,
                    alerts=tuple(alerts),
                )
        elif mode == EnforcementMode.SAMPLED_MODERATION:
            t0 = time.perf_counter()
            safe, reason, risk = self._policy.inspect_prompt(request.prompt, deep=False)
            measured_ms = (time.perf_counter() - t0) * 1000.0
            pre_security_ms = measured_ms + profile.pre_check_compute_ms
            # Fast-path heuristic blocks only high-confidence critical attacks (>= 0.85).
            if not safe and risk >= 0.85:
                alert = PoisoningAlert(
                    alert_id=f"alrt-{uuid.uuid4().hex[:10]}",
                    tenant_id=request.tenant.tenant_id,
                    category=ThreatCategory.PROMPT_INJECTION,
                    severity="high",
                    similarity_score=0.0,
                    lexical_overlap=0.0,
                    reason=f"Fast-path heuristic block: {reason}",
                    blocked=True,
                    timestamp=now,
                    evidence={"stage": "sampled_fast_path", "risk": f"{risk:.2f}"},
                )
                alerts.append(alert)
                return InferenceResponse(
                    request_id=request.request_id,
                    tenant_id=request.tenant.tenant_id,
                    response="Request blocked by fast-path moderation heuristic.",
                    cache_hit=False,
                    blocked=True,
                    enforcement_mode=mode,
                    ttft_ms=round(pre_security_ms, 3),
                    total_latency_ms=round(pre_security_ms, 3),
                    prefill_ms=0.0,
                    decode_ms=0.0,
                    security_overhead_ms=round(pre_security_ms, 3),
                    tokens_generated=0,
                    alerts=tuple(alerts),
                )
        # Note: MONITOR_ONLY intentionally performs zero synchronous pre-check (pre_security_ms == 0.0).

        # --- Stage 2: Protected multi-tenant semantic cache lookup ---
        cache_lookup_ms = 0.0
        if not request.bypass_cache:
            lookup = self._cache.lookup(request)
            cache_lookup_ms = lookup.lookup_latency_ms
            alerts.extend(lookup.alerts)
            if lookup.hit and lookup.entry is not None:
                response_text = lookup.entry.response
                if mode == EnforcementMode.MONITOR_ONLY:
                    self._spawn_background(
                        self._async_monitor_inspect(
                            request, response_text, deep=False, event_name="monitor_telemetry"
                        )
                    )
                elif mode == EnforcementMode.SAMPLED_MODERATION:
                    if self._rng.random() < profile.sample_rate:
                        self._spawn_background(
                            self._async_monitor_inspect(
                                request,
                                response_text,
                                deep=True,
                                event_name="sampled_moderation_audit",
                            )
                        )
                ttft = pre_security_ms + cache_lookup_ms
                return InferenceResponse(
                    request_id=request.request_id,
                    tenant_id=request.tenant.tenant_id,
                    response=response_text,
                    cache_hit=True,
                    blocked=False,
                    enforcement_mode=mode,
                    ttft_ms=round(ttft, 3),
                    total_latency_ms=round(ttft, 3),
                    prefill_ms=0.0,
                    decode_ms=0.0,
                    security_overhead_ms=round(pre_security_ms, 3),
                    tokens_generated=len(response_text.split()),
                    alerts=tuple(alerts),
                )

        # --- Stage 3: Disaggregated prefill & decode with GPU co-residency contention ---
        self._active_inflight += 1
        if self._active_inflight > self._peak_inflight:
            self._peak_inflight = self._active_inflight
        try:
            concurrency = self._active_inflight
            if self._yield_on_inference:
                # Yield to event loop so concurrent callers overlap realistically.
                await asyncio.sleep(0)
                concurrency = max(concurrency, self._active_inflight)

            t_inf = time.perf_counter()
            response_text, tokens_generated = self._backend.generate(
                prompt=request.prompt,
                prefix=request.prefix,
                max_tokens=request.max_tokens,
            )
            backend_cpu_ms = (time.perf_counter() - t_inf) * 1000.0

            prompt_tokens = max(8.0, len(request.prompt.split()) * 1.35)
            prefix_discount = 0.85 if request.prefix else 1.0
            prefill_contention = 1.0 + (
                profile.co_residency_contention_factor * max(0, concurrency - 1)
            )
            decode_contention = 1.0 + (
                0.5 * profile.co_residency_contention_factor * max(0, concurrency - 1)
            )

            prefill_ms = (
                (profile.prefill_base_ms + prompt_tokens * 0.14)
                * prefix_discount
                * prefill_contention
                + backend_cpu_ms
            )
            decode_ms = tokens_generated * profile.decode_ms_per_token * decode_contention
        finally:
            self._active_inflight -= 1

        # --- Stage 4: Post-inference enforcement & guarded cache write ---
        if mode == EnforcementMode.STRICT_INLINE:
            t_post = time.perf_counter()
            resp_safe, resp_reason, resp_risk = self._policy.inspect_response(
                response_text, deep=True
            )
            post_security_ms = (
                (time.perf_counter() - t_post) * 1000.0 + profile.post_check_compute_ms
            )
            if not resp_safe:
                alert = PoisoningAlert(
                    alert_id=f"alrt-{uuid.uuid4().hex[:10]}",
                    tenant_id=request.tenant.tenant_id,
                    category=ThreatCategory.POLICY_VIOLATION_WRITE,
                    severity="critical",
                    similarity_score=0.0,
                    lexical_overlap=0.0,
                    reason=f"Post-inference strict block: {resp_reason}",
                    blocked=True,
                    timestamp=now,
                    evidence={"stage": "strict_inline_post", "risk": f"{resp_risk:.2f}"},
                )
                alerts.append(alert)
                ttft = pre_security_ms + cache_lookup_ms + prefill_ms
                total_ms = ttft + decode_ms + post_security_ms
                return InferenceResponse(
                    request_id=request.request_id,
                    tenant_id=request.tenant.tenant_id,
                    response="Response blocked by strict inline output guardrail.",
                    cache_hit=False,
                    blocked=True,
                    enforcement_mode=mode,
                    ttft_ms=round(ttft, 3),
                    total_latency_ms=round(total_ms, 3),
                    prefill_ms=round(prefill_ms, 3),
                    decode_ms=round(decode_ms, 3),
                    security_overhead_ms=round(pre_security_ms + post_security_ms, 3),
                    tokens_generated=0,
                    alerts=tuple(alerts),
                )

        if not request.bypass_cache:
            write_res = self._cache.store(request, response_text)
            alerts.extend(write_res.alerts)

        if mode == EnforcementMode.MONITOR_ONLY:
            self._spawn_background(
                self._async_monitor_inspect(
                    request, response_text, deep=False, event_name="monitor_telemetry"
                )
            )
        elif mode == EnforcementMode.SAMPLED_MODERATION:
            if self._rng.random() < profile.sample_rate:
                self._spawn_background(
                    self._async_monitor_inspect(
                        request,
                        response_text,
                        deep=True,
                        event_name="sampled_moderation_audit",
                    )
                )

        ttft = pre_security_ms + cache_lookup_ms + prefill_ms
        total_ms = ttft + decode_ms + post_security_ms
        return InferenceResponse(
            request_id=request.request_id,
            tenant_id=request.tenant.tenant_id,
            response=response_text,
            cache_hit=False,
            blocked=False,
            enforcement_mode=mode,
            ttft_ms=round(ttft, 3),
            total_latency_ms=round(total_ms, 3),
            prefill_ms=round(prefill_ms, 3),
            decode_ms=round(decode_ms, 3),
            security_overhead_ms=round(pre_security_ms + post_security_ms, 3),
            tokens_generated=tokens_generated,
            alerts=tuple(alerts),
        )
