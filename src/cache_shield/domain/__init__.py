"""Pure domain layer with zero external framework or I/O dependencies."""

from cache_shield.domain.entities import (
    CacheEntry,
    EnforcementMode,
    EnforcementProfile,
    InferenceRequest,
    InferenceResponse,
    LatencyBudgetReport,
    LeakageVerdict,
    PoisoningAlert,
    SideChannelReport,
    TenantContext,
    ThreatCategory,
)
from cache_shield.domain.ports import (
    EmbedderPort,
    InferenceBackendPort,
    PolicyClassifierPort,
    TelemetrySinkPort,
)
from cache_shield.domain.services import (
    compute_roc_auc,
    cosine_similarity_pure,
    default_enforcement_profiles,
    jaccard_similarity,
    percentile,
    tokenize_normalized,
    welch_t_test,
)

__all__ = [
    "CacheEntry",
    "EmbedderPort",
    "EnforcementMode",
    "EnforcementProfile",
    "InferenceBackendPort",
    "InferenceRequest",
    "InferenceResponse",
    "LatencyBudgetReport",
    "LeakageVerdict",
    "PoisoningAlert",
    "PolicyClassifierPort",
    "SideChannelReport",
    "TelemetrySinkPort",
    "TenantContext",
    "ThreatCategory",
    "compute_roc_auc",
    "cosine_similarity_pure",
    "default_enforcement_profiles",
    "jaccard_similarity",
    "percentile",
    "tokenize_normalized",
    "welch_t_test",
]
