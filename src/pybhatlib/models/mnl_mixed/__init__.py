"""Mixed (random-coefficient / panel) MNL model — MSL over Halton draws.

Ports Bhat's ``MIXMNL.gss`` (Bhat 2001 mixed logit with normal / log-normal /
Yeo-Johnson mixing, cross-sectional or panel). Built on the shared MSL engine in
:mod:`pybhatlib.mixed`; see ``docs/plans/MIXED_PANEL_MODELS_PLAN.md``.
"""

from pybhatlib.models.mnl_mixed._mnl_mixed_control import MNLMixedControl
from pybhatlib.models.mnl_mixed._mnl_mixed_results import MNLMixedResults
from pybhatlib.models.mnl_mixed._mnl_mixed_model import MNLMixedModel
from pybhatlib.models.mnl_mixed._mnl_mixed_kernel import SoftmaxKernel
from pybhatlib.models.mnl_mixed._mnl_mixed_ate import (
    MixedATEResult,
    mnl_mixed_ate,
    mnl_mixed_ate_from_params,
)
from pybhatlib.models.mnl_mixed._mnl_mixed_forecast import (
    mnl_mixed_predict,
    mnl_mixed_predict_choice,
)

__all__ = [
    "MNLMixedControl",
    "MNLMixedResults",
    "MNLMixedModel",
    "SoftmaxKernel",
    "MixedATEResult",
    "mnl_mixed_ate",
    "mnl_mixed_ate_from_params",
    "mnl_mixed_predict",
    "mnl_mixed_predict_choice",
]
