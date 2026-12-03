"""Mixed (random-coefficient / panel) MORP with flexible Yeo-Johnson kernel errors.

Ports Bhat's "Joint Ordered YJ with Cross-Sectional or Panel Random Coefficients"
driver (multivariate ordered-response probit with YJ/normal/log-normal random
coefficients, optional YJ kernel errors, and cross-sectional rc<->kernel correlation).
Built on the shared MSL engine in :mod:`pybhatlib.mixed`; the rectangle-MVNCD kernel
uses :func:`pybhatlib.gradmvn._pdfrectn.pdfrectn` and reuses the copula seam from
:mod:`pybhatlib.mixed._copula`. See ``docs/plans/MIXED_PANEL_MODELS_PLAN.md``.
"""

from pybhatlib.models.morp_mixed._morp_mixed_control import MORPMixedControl
from pybhatlib.models.morp_mixed._morp_mixed_results import MORPMixedResults
from pybhatlib.models.morp_mixed._morp_mixed_model import MORPMixedModel
from pybhatlib.models.morp_mixed._morp_mixed_kernel import RectMvncdKernel
from pybhatlib.models.morp_mixed._morp_mixed_ate import (
    MORPMixedATEResult,
    morp_mixed_ate,
    morp_mixed_ate_from_params,
)
from pybhatlib.models.morp_mixed._morp_mixed_forecast import (
    morp_mixed_predict,
    morp_mixed_predict_category,
)

__all__ = [
    "MORPMixedControl",
    "MORPMixedResults",
    "MORPMixedModel",
    "RectMvncdKernel",
    "MORPMixedATEResult",
    "morp_mixed_ate",
    "morp_mixed_ate_from_params",
    "morp_mixed_predict",
    "morp_mixed_predict_category",
]
