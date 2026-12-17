"""Samplers for the adversarial conditional distributions.

Samplers are instantiated from hydra configs (``configs/sampler/*.yaml``) through their
``_target_`` class path, so adding a method means one new module and one new yaml.
"""

from gflownet_robustml.samplers.base import Sampler, Samples
from gflownet_robustml.samplers.categorical import (
    CategoricalImportanceSampler,
    CategoricalMetropolisSampler,
    LegalProposal,
    UniformLegalProposal,
)
from gflownet_robustml.samplers.categorical_gflownet import CategoricalGFlowNetSampler
from gflownet_robustml.samplers.estimation import estimate_gradients
from gflownet_robustml.samplers.exact_independent import ExactIndependentSampler
from gflownet_robustml.samplers.gflownet import GFlowNetSampler
from gflownet_robustml.samplers.importance import ImportanceSampler
from gflownet_robustml.samplers.mcmc import MetropolisSampler

__all__ = [
    "CategoricalGFlowNetSampler",
    "CategoricalImportanceSampler",
    "CategoricalMetropolisSampler",
    "ExactIndependentSampler",
    "GFlowNetSampler",
    "ImportanceSampler",
    "LegalProposal",
    "MetropolisSampler",
    "Sampler",
    "Samples",
    "UniformLegalProposal",
    "estimate_gradients",
]
