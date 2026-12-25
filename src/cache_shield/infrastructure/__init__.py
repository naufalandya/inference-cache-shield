"""Infrastructure adapters: embedders, policy classifiers, backends, telemetry, load testing."""

from cache_shield.infrastructure.backend import SimulatedInferenceBackend
from cache_shield.infrastructure.embedders import (
    DeterministicHashEmbedder,
    OllamaEmbedder,
)
from cache_shield.infrastructure.load_generator import AsyncLoadGenerator
from cache_shield.infrastructure.policy import HeuristicPolicyClassifier
from cache_shield.infrastructure.telemetry import InMemoryTelemetrySink

__all__ = [
    "AsyncLoadGenerator",
    "DeterministicHashEmbedder",
    "HeuristicPolicyClassifier",
    "InMemoryTelemetrySink",
    "OllamaEmbedder",
    "SimulatedInferenceBackend",
]
