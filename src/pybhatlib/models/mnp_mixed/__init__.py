"""Mixed (random-coefficient / panel) MNP with rc<->kernel correlation — MSL over Halton draws.

Ports Bhat's ``MNPKERCP.gss`` (cross-sectional or panel MNP with Yeo-Johnson random
coefficients and, cross-sectionally, correlation between the random coefficients and the
kernel errors). Built on the shared MSL engine in :mod:`pybhatlib.mixed`; the MVNCD kernel
uses :func:`pybhatlib.gradmvn.mvncd` (OVUS) and the copula uses
:mod:`pybhatlib.mixed._copula`. See ``docs/plans/MIXED_PANEL_MODELS_PLAN.md``.

STATUS (2026-07-16): log-likelihood matches GAUSS value-for-value (rel 2.9e-9); the
mean/scale/kernel/lambda gradients are exact. Two follow-ups remain before the joint
correlation is fully estimable and the copula-active path is GAUSS-validated — see the
package NOTES and the plan.
"""

from pybhatlib.models.mnp_mixed._mnp_mixed_ate import (
    MixedATEResult,
    mnp_mixed_ate,
    mnp_mixed_ate_from_params,
)
from pybhatlib.models.mnp_mixed._mnp_mixed_control import MNPMixedControl
from pybhatlib.models.mnp_mixed._mnp_mixed_forecast import (
    mnp_mixed_forecast,
    mnp_mixed_predict,
    mnp_mixed_predict_choice,
)
from pybhatlib.models.mnp_mixed._mnp_mixed_kernel import MvncdKernel
from pybhatlib.models.mnp_mixed._mnp_mixed_model import MNPMixedModel
from pybhatlib.models.mnp_mixed._mnp_mixed_results import MNPMixedResults

__all__ = [
    "MNPMixedControl",
    "MNPMixedResults",
    "MNPMixedModel",
    "MvncdKernel",
    "MixedATEResult",
    "mnp_mixed_ate",
    "mnp_mixed_ate_from_params",
    "mnp_mixed_predict",
    "mnp_mixed_predict_choice",
    "mnp_mixed_forecast",
]
