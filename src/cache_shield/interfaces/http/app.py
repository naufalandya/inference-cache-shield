"""FastAPI gateway exposing protected multi-tenant inference, cache telemetry, and audits."""

from __future__ import annotations

import uuid
from dataclasses import asdict

from fastapi import FastAPI, Header, HTTPException

from cache_shield import __version__
from cache_shield.application.economics import EconomicsConfig, EconomicsTradeoffUseCase
from cache_shield.application.gateway_pipeline import TieredGatewayPipelineUseCase
from cache_shield.application.kv_side_channel import KvCacheSideChannelAuditUseCase
from cache_shield.application.semantic_cache import ProtectedSemanticCacheUseCase
from cache_shield.domain.entities import (
    EnforcementMode,
    InferenceRequest,
    TenantContext,
)
from cache_shield.infrastructure.backend import SimulatedInferenceBackend
from cache_shield.infrastructure.embedders import DeterministicHashEmbedder
from cache_shield.infrastructure.policy import HeuristicPolicyClassifier
from cache_shield.infrastructure.telemetry import InMemoryTelemetrySink
from cache_shield.interfaces.http.schemas import (
    AlertSchema,
    EconomicsRequestSchema,
    InferRequestSchema,
    InferResponseSchema,
    SideChannelAuditRequestSchema,
    SideChannelAuditResponseSchema,
    SideChannelReportSchema,
)


def create_app(
    master_secret: bytes = b"inference-cache-shield-http-secret-v1",
) -> FastAPI:
    """Create a wired FastAPI application with clean-architecture dependency injection."""
    embedder = DeterministicHashEmbedder(dimensions=256)
    policy = HeuristicPolicyClassifier()
    telemetry = InMemoryTelemetrySink()
    backend = SimulatedInferenceBackend()
    cache = ProtectedSemanticCacheUseCase(
        embedder=embedder,
        policy_classifier=policy,
        telemetry=telemetry,
        master_secret=master_secret,
    )
    pipeline = TieredGatewayPipelineUseCase(
        cache=cache,
        policy=policy,
        backend=backend,
        telemetry=telemetry,
    )
    kv_auditor = KvCacheSideChannelAuditUseCase(master_secret=master_secret)

    application = FastAPI(
        title="Inference Cache Shield Gateway",
        version=__version__,
        description=(
            "Multi-tenant LLM semantic-cache poisoning defense, KV-cache timing side-channel "
            "auditor, and tiered serving-path enforcement gateway."
        ),
    )

    # Expose wired components on app.state for programmatic inspection and testing.
    application.state.cache = cache
    application.state.pipeline = pipeline
    application.state.telemetry = telemetry
    application.state.backend = backend
    application.state.kv_auditor = kv_auditor

    @application.get("/health")
    async def health() -> dict[str, object]:
        return {
            "status": "ok",
            "service": "inference-cache-shield",
            "version": __version__,
            "embedder_dimensions": embedder.dimensions,
        }

    @application.post("/v1/infer", response_model=InferResponseSchema)
    async def infer(
        payload: InferRequestSchema,
        x_tenant_id: str | None = Header(default=None, alias="X-Tenant-ID"),
        x_enforcement_profile: EnforcementMode | None = Header(
            default=None, alias="X-Enforcement-Profile"
        ),
    ) -> InferResponseSchema:
        # Gateway-injected headers take precedence over untrusted request body fields.
        resolved_tenant_id = (x_tenant_id or payload.tenant_id or "").strip()
        if not resolved_tenant_id:
            raise HTTPException(
                status_code=422,
                detail="tenant_id is required via X-Tenant-ID header or request body.",
            )
        resolved_mode = x_enforcement_profile or payload.enforcement_mode

        tenant = TenantContext(
            tenant_id=resolved_tenant_id,
            tier=payload.tier,
            enforcement_mode=resolved_mode,
            namespace_salt=payload.namespace_salt,
        )
        req = InferenceRequest(
            request_id=f"req-{uuid.uuid4().hex[:12]}",
            tenant=tenant,
            prompt=payload.prompt,
            prefix=payload.prefix,
            max_tokens=payload.max_tokens,
            bypass_cache=payload.bypass_cache,
            claimed_partition_key=payload.claimed_partition_key,
        )
        res = await pipeline.handle_request(req)
        return InferResponseSchema(
            request_id=res.request_id,
            tenant_id=res.tenant_id,
            response=res.response,
            cache_hit=res.cache_hit,
            blocked=res.blocked,
            enforcement_mode=res.enforcement_mode,
            ttft_ms=res.ttft_ms,
            total_latency_ms=res.total_latency_ms,
            prefill_ms=res.prefill_ms,
            decode_ms=res.decode_ms,
            security_overhead_ms=res.security_overhead_ms,
            tokens_generated=res.tokens_generated,
            alerts=[
                AlertSchema(
                    alert_id=a.alert_id,
                    tenant_id=a.tenant_id,
                    category=a.category.value,
                    severity=a.severity,
                    similarity_score=round(a.similarity_score, 4),
                    lexical_overlap=round(a.lexical_overlap, 4),
                    reason=a.reason,
                    blocked=a.blocked,
                )
                for a in res.alerts
            ],
        )

    @application.get("/v1/cache/stats")
    async def cache_stats() -> dict[str, object]:
        stats = cache.get_stats()
        stats["telemetry_events"] = len(telemetry.events)
        stats["peak_inflight"] = pipeline.peak_inflight
        return stats

    @application.post(
        "/v1/audit/side-channel", response_model=SideChannelAuditResponseSchema
    )
    async def audit_side_channel(
        payload: SideChannelAuditRequestSchema | None = None,
    ) -> SideChannelAuditResponseSchema:
        req = payload or SideChannelAuditRequestSchema()
        if req.pool_mode is not None:
            try:
                reports = [
                    kv_auditor.audit_pool(
                        pool_mode=req.pool_mode,
                        samples_per_class=req.samples_per_class,
                    )
                ]
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        else:
            reports = kv_auditor.audit_all_modes(
                samples_per_class=req.samples_per_class
            )

        return SideChannelAuditResponseSchema(
            reports=[
                SideChannelReportSchema(
                    **{
                        **asdict(r),
                        "verdict": r.verdict.value,
                    }
                )
                for r in reports
            ]
        )

    @application.post("/v1/economics/analyze")
    async def analyze_economics(
        payload: EconomicsRequestSchema | None = None,
    ) -> dict[str, object]:
        req = payload or EconomicsRequestSchema()
        econ = EconomicsTradeoffUseCase(
            config=EconomicsConfig(
                cluster_hourly_usd=req.cluster_hourly_usd,
                cluster_tokens_per_sec=req.cluster_tokens_per_sec,
            )
        )
        return {
            "baseline_cost_per_1m_tokens_usd": round(
                econ.baseline_cost_per_1m_tokens_usd, 4
            ),
            "matrix": econ.build_tradeoff_matrix(hit_rates=req.cache_hit_rates),
        }

    return application


app = create_app()
