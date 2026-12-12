"""MNP model control structure.

Equivalent to BHATLIB's mnpControl struct, this dataclass configures
the estimation procedure for the Multinomial Probit model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from pybhatlib.models._mnp_scaling import validate_scaling


@dataclass
class MNPControl:
    """Control structure for MNP model estimation.

    Attributes
    ----------
    iid : bool
        If True, assume IID error terms (homoscedastic, uncorrelated).
        If False, estimate flexible covariance structure.
    mix : bool
        If True, include random coefficients (mixed MNP).
    correst : NDArray or None
        Correlation restriction matrix (GAUSS ``correst``) for the
        ``(I-1) x (I-1)`` differenced kernel-error correlation matrix.
        Off-diagonal 1 = correlation estimated, 0 = correlation fixed at
        exactly zero; the diagonal must be ones. GAUSS's upper-triangular form
        (zeros below the diagonal) and a symmetric matrix are both accepted.
        Only the active correlations are parameters: the matrix is built with
        the restricted Cholesky (GAUSS ``restcholconst``), so it stays positive
        definite and the masked correlations are exactly zero. ``None``
        (default) estimates every correlation. Cannot be combined with
        ``iid=True`` or ``heteronly=True``.
    heteronly : bool
        If True, estimate only heteroscedastic errors (no correlations).
    randdiag : bool
        If True, random coefficients covariance is diagonal (uncorrelated).
    nseg : int
        Number of mixture-of-normals segments. 1 = single normal,
        >1 = discrete mixture of normals.
    method : str
        MVNCD approximation method: "me", "ovus", "tvbs", "bme", "ovbs",
        "ssj", "scipy".
    scaling : {"first", "sumsq"}
        Differenced kernel-error identification: sum of squared scales fixed
        at 1 (default), or first scale fixed at 1. Both use I-2 free
        coordinates. In ``startb`` these are log scales for ``first`` and
        logits of squared scales relative to the first for ``sumsq``.
        Natural covariance inputs and reported scales use this normalization.
        The ``sumsq`` default intentionally differs from the earlier implicit
        GAUSS BHATLIB normalization. Use ``scaling="first"`` to reproduce
        GAUSS's first-differenced-scale-equals-one coefficients and standard
        errors. Changing identification rescales coefficients/covariances;
        it does not change probabilities when parameters are converted
        consistently. Optimizer ``startb`` must use the selected coordinates.
    spherical : bool
        If True, use spherical parameterization for the kernel-error
        correlation matrix. Random-coefficient covariance blocks use scaled
        radial correlation coordinates independently of this flag.
    scal : float
        Scaling factor for starting values.
    IID_first : bool
        If True, run IID model first to obtain starting values.
    want_covariance : bool
        If True, compute parameter covariance matrix at convergence.
    seed10 : int
        Secondary seed for QMC sequences.
    perms : int
        Number of permutations for MVNCD variable reordering.
    maxiter : int
        Maximum number of optimizer iterations.
    tol : float
        Convergence tolerance (gradient norm).
    optimizer : str
        Optimization method: "bfgs", "lbfgsb", "torch_adam", "torch_lbfgs".
    se_method : str
        Standard-error method: "bhhh" (default, matches GAUSS _max_CovPar=2),
        "hessian" (inverse observed information), or "sandwich" (robust).
        Per-observation scores are computed by finite differencing the
        per-observation log-likelihood in UNPARAMETERIZED space (the GAUSS
        lpr1/lgd1 convention) at the converged estimate. The only
        Jacobian step that survives is the BHATLIB sigma_1 normalization
        (one scalar per block). There is no delta-method projection through
        the spherical-Cholesky parameterization. See MNP-002b for the
        plan-fidelity rationale.

        BHHH is the default to match GAUSS BHATLIB output (which uses
        ``_max_CovPar = 2`` = cross-product of first derivatives). On
        BHATLIB Table 1 Model (a)(i), BHHH matches the published GAUSS
        s.e. to ~0.05 % on every parameter. Set ``se_method="hessian"``
        to use the inverse observed Hessian instead, or
        ``se_method="sandwich"`` for the robust estimator that does not
        assume the information-matrix equality.

        The estimator named here is the one wired to ``.se`` / ``.t_stat`` /
        ``.p_value``. The other two are computed only when
        ``se_diagnostic=True`` (see below).
    se_diagnostic : bool
        If True, compute all three SE estimators (BHHH, Hessian, sandwich)
        at the converged MLE and print the side-by-side diagnostic block in
        ``summary()``; ``se_bhhh`` / ``se_hessian`` / ``se_sandwich`` are then
        populated for the comparison (large divergence is a misspecification
        signal). Default ``False``: only the primary ``se_method`` estimator
        is computed, which skips the observed-Hessian pass (``2 * n_params``
        extra full gradient evaluations) when the primary is BHHH — the same
        post-convergence slowdown reported for MORP (UTA report, 2026-06).
    verbose : int
        Verbosity: 0=silent, 1=summary, 2=per-iteration NLL,
        3=per-iteration NLL + parameter/gradient/rel-gradient table.
    seed : int or None
        Random seed for reproducibility.
    startb : NDArray or None
        User-supplied optimizer-space starting values. The kernel scale block
        follows ``scaling``; changing kernel identification alone leaves its
        parameter count unchanged. Random-coefficient covariance blocks use
        ``[radial correlation coordinates | log SDs]`` in every segment;
        ``randdiag=True`` omits correlations and retains log SDs. This replaces
        the old full-covariance lower-Cholesky coordinates, so old full vectors
        must not be reused just because their lengths match.
        Segment weights use unconstrained logits relative to segment 1;
        final reporting transforms these into probabilities.
        With no supplied start, each random-coefficient SD starts at ``0.1``
        (log SD ``log(0.1)``), correlations at zero, and segment logits at zero
        (equal probabilities). Reported ``b_original`` is not an optimizer
        starting vector and is not converted automatically.
    active_mask : NDArray of bool or None
        Boolean mask of shape ``(n_params,)``.  ``True`` = parameter is
        estimated; ``False`` = parameter is frozen at its ``startb`` value
        (or default starting value when ``startb`` is None).  ``None``
        (default) estimates all parameters with no overhead.  A
        ``ValueError`` is raised if the length does not match ``n_params``
        or if all entries are ``False``.  SE/t-stat/p-value are set to
        ``np.nan`` for frozen parameters in the results.
    """

    iid: bool = False
    mix: bool = False
    correst: NDArray | None = None
    heteronly: bool = False
    randdiag: bool = False
    nseg: int = 1
    method: str = "ovus"
    spherical: bool = True
    scal: float = 1.0
    IID_first: bool = True
    want_covariance: bool = True
    seed10: int = 1234
    perms: int = 0
    maxiter: int = 200
    tol: float = 1e-5
    optimizer: Literal["bfgs", "lbfgsb", "torch_adam", "torch_lbfgs"] = "bfgs"
    se_method: Literal["bhhh", "hessian", "sandwich"] = "bhhh"
    se_diagnostic: bool = False
    verbose: int = 1
    seed: int | None = 14287
    analytic_grad: bool = True
    startb: NDArray | None = None
    active_mask: NDArray | None = None
    """Boolean mask of shape (n_params,).  True = parameter is estimated,
    False = parameter is frozen at its ``startb`` value (or at the default
    starting value when ``startb`` is None).  ``None`` (default) means all
    parameters are estimated — the fast path with no overhead.

    If provided, ``len(active_mask)`` must equal ``n_params``; a
    ``ValueError`` is raised at fit-time otherwise.  If all entries are
    False, a ``ValueError`` is raised (nothing to optimize).
    SE/t-stat/p-value are set to ``np.nan`` for frozen parameters.
    """
    device: str = "cpu"
    """Device for computation: "cpu", "cuda", "cuda:0", or "auto".
    "auto" selects GPU when N >= gpu_threshold and CUDA is available."""
    gpu_threshold: int = 5000
    """Minimum N for automatic GPU dispatch when device="auto"."""
    torch_compile: bool = False
    """If True, use torch.compile on GPU MVNCD kernels (requires device != "cpu").
    Adds ~5s one-time compilation cost, then 2-20x faster per iteration."""

    scaling: Literal["first", "sumsq"] = "sumsq"

    def __post_init__(self):
        validate_scaling(self.scaling)
        if self.correst is not None:
            from pybhatlib.matgradient._restricted import (
                _check_combination,
                validate_correst,
            )

            _check_combination(self.correst, iid=self.iid, heteronly=self.heteronly)
            validate_correst(self.correst)


def mnp_corr_restriction(n_alts: int, control: MNPControl):
    """The :class:`~pybhatlib.matgradient.CorrRestriction` of ``control.correst``.

    Restricts the ``(I-1) x (I-1)`` differenced kernel correlation matrix, whose
    free correlations use the spherical parameterization
    (:func:`~pybhatlib.matgradient.theta_to_corr`). ``None`` when nothing is
    restricted (``correst`` is ``None`` or all ones).

    Raises
    ------
    ValueError
        If ``correst`` is not a valid ``(I-1) x (I-1)`` restriction matrix, or is
        combined with ``iid=True`` / ``heteronly=True``.
    """
    from pybhatlib.matgradient._restricted import correst_restriction

    return correst_restriction(
        getattr(control, "correst", None),
        n_alts - 1,
        param="spherical",
        iid=bool(control.iid),
        heteronly=bool(control.heteronly),
    )


def n_mnp_corr_params(n_alts: int, control: MNPControl) -> int:
    """Number of kernel correlation parameters (0 for ``iid`` / ``heteronly``)."""
    if control.iid or control.heteronly:
        return 0
    restriction = mnp_corr_restriction(n_alts, control)
    if restriction is not None:
        return restriction.n_free
    dim = n_alts - 1
    return dim * (dim - 1) // 2


def mnp_corr_pairs(n_alts: int, control: MNPControl) -> list[tuple[int, int]]:
    """Estimated kernel correlation pairs ``(i, j)``, ``i < j``, row-based order.

    The order of the direct (unparameterized / reported) correlation entries;
    restricted pairs are omitted.
    """
    if control.iid or control.heteronly:
        return []
    dim = n_alts - 1
    pairs = [(i, j) for i in range(dim) for j in range(i + 1, dim)]
    restriction = mnp_corr_restriction(n_alts, control)
    if restriction is None:
        return pairs
    return [p for p in pairs if restriction.mask[p]]
