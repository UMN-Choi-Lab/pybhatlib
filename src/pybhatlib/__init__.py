"""pybhatlib: matrix-based econometric inference in Python.

Analytic multivariate normal CDF evaluation with gradients, plus maximum-likelihood
estimation of discrete-choice models. The numerical core follows the GAUSS BHATLIB
library by Chandra Bhat and colleagues (UT Austin / Aptech Systems).
"""

from pybhatlib._version import __version__
from pybhatlib.models.lr import (
    LRATEResult, LRControl, LRModel, LRResults,
    lr_ate, lr_ate_from_params, lr_predict,
)
from pybhatlib.models.mdcev import (
    MDCEVATEResult,
    MDCEVControl,
    MDCEVModel,
    MDCEVResults,
    mdcev_ate,
)
from pybhatlib.models.mnp import (
    ATEResult,
    MNPControl,
    MNPModel,
    MNPResults,
    mnp_ate,
    mnp_predict,
    mnp_predict_choice,
)
from pybhatlib.models.morp import (
    MORPATEResult,
    MORPControl,
    MORPModel,
    MORPResults,
    morp_ate,
    morp_predict,
    morp_predict_category,
)
from pybhatlib.models.mnl_mixed import MNLMixedControl, MNLMixedModel, MNLMixedResults
from pybhatlib.models.mnp_mixed import (
    MNPMixedControl,
    MNPMixedModel,
    MNPMixedResults,
)
from pybhatlib.models.morp_mixed import (
    MORPMixedControl,
    MORPMixedModel,
    MORPMixedResults,
)
from pybhatlib.models.mdcev_mixed import (
    MDCEVMixedControl,
    MDCEVMixedModel,
    MDCEVMixedResults,
)

# Keep the original convenience imports for existing scripts and notebooks.
MixMNLControl = MNLMixedControl
MixMNLModel = MNLMixedModel
MixMNLResults = MNLMixedResults
MNPKerCPControl = MNPMixedControl
MNPKerCPModel = MNPMixedModel
MNPKerCPResults = MNPMixedResults
MORPFlexControl = MORPMixedControl
MORPFlexModel = MORPMixedModel
MORPFlexResults = MORPMixedResults

__all__ = [
    "__version__",
    # Linear regression
    "LRControl",
    "LRModel",
    "LRResults",
    "LRATEResult",
    "lr_ate",
    "lr_ate_from_params",
    "lr_predict",
    # MDCEV
    "MDCEVControl",
    "MDCEVModel",
    "MDCEVResults",
    "MDCEVATEResult",
    "mdcev_ate",
    # MNP
    "MNPControl",
    "MNPModel",
    "MNPResults",
    "ATEResult",
    "mnp_ate",
    "mnp_predict",
    "mnp_predict_choice",
    # MORP
    "MORPControl",
    "MORPModel",
    "MORPResults",
    "MORPATEResult",
    "morp_ate",
    "morp_predict",
    "morp_predict_category",
    # Mixed / panel families (random coefficients, MSL over Halton draws)
    "MNLMixedControl",
    "MNLMixedModel",
    "MNLMixedResults",
    "MNPMixedControl",
    "MNPMixedModel",
    "MNPMixedResults",
    "MORPMixedControl",
    "MORPMixedModel",
    "MORPMixedResults",
    "MDCEVMixedControl",
    "MDCEVMixedModel",
    "MDCEVMixedResults",
    # Legacy mixed-model aliases
    "MixMNLControl",
    "MixMNLModel",
    "MixMNLResults",
    "MNPKerCPControl",
    "MNPKerCPModel",
    "MNPKerCPResults",
    "MORPFlexControl",
    "MORPFlexModel",
    "MORPFlexResults",
]
