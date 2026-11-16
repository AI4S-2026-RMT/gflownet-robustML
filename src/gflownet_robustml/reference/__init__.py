"""Exact (ground-truth) quantities obtained by enumerating all perturbations.

Evaluation-only: sampler code must never import from this package.
"""

from gflownet_robustml.reference.enumeration import (
    ConditionalDistribution,
    ExactReference,
    conditional_distribution,
    enumerate_reference,
)

__all__ = [
    "ConditionalDistribution",
    "ExactReference",
    "conditional_distribution",
    "enumerate_reference",
]
