"""MNPMixed model control structure.

Configures estimation of the mixed-panel Multinomial Probit with a kernel-error
copula (GAUSS ``MNPKERCP.gss``) — an MVNCD (OVUS) kernel mixed over random
coefficients via the shared MSL engine (:mod:`pybhatlib.mixed`).  The
random-coefficient specification is given as lists of variable names (mirroring
:class:`~pybhatlib.models.mnl_mixed._mnl_mixed_control.MNLMixedControl` and the GAUSS
globals ``normvar`` / ``logvar`` / ``yjvar`` / ``varneg`` / ``varpos``); the
extra kernel-side knobs are the ``copula`` flag (the inverse of GAUSS
``_nocorrrcker``) and the kernel-scale reparameterization ``scaling``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Sequence

from numpy.typing import NDArray


@dataclass
class MNPMixedControl:
    """Control structure for MNPMixed (mixed-panel MNP) model estimation.

    Attributes
    ----------
    normvar : sequence of str
        Variables carrying a normal random coefficient (GAUSS ``normvar``).
    logvar : sequence of str
        Variables carrying a log-normal random coefficient (GAUSS ``logvar``).
        Each must also appear in ``varneg`` or ``varpos``.
    yjvar : sequence of str
        Variables carrying a Yeo-Johnson-transformed random coefficient
        (GAUSS ``yjvar``).
    varneg, varpos : sequence of str
        Fixed components constrained to a strictly negative / positive sign
        (GAUSS ``varneg`` / ``varpos``).
    person_id : str or None
        Column holding the panel person identifier.  ``None`` (default) treats
        every observation as its own person (cross-sectional; ``Dmask = I``),
        matching the TRAVELMODE benchmark (``persid = CASE``).
    copula : bool
        If ``True`` (GAUSS ``_nocorrrcker = 0``) condition the kernel error on
        the drawn random coefficients (the rc<->kernel copula, cross-sectional).
        If ``False`` (GAUSS ``_nocorrrcker = 1``; **required for panel data**)
        the kernel covariance is the unconditional differenced-kernel block and
        the copula gradient path vanishes.  Default ``False``.
    scaling : {"sumsq", "first"}
        Differenced kernel-error identification. ``sumsq`` (default) uses
        ``sqrt(logitmod([0, xscalker]))``, whose squared scales sum to 1.
        ``first`` fixes the first scale to 1 and exponentiates the remaining
        log scales. Both have nc-2 free coordinates. ``startb`` uses these
        optimizer coordinates; reported/external ``kern`` entries are natural
        scales for errors 2..nc-1. The first is implicit: sqrt(1-sum(free^2))
        for ``sumsq``, or 1 for ``first``. IID uses equal normalized scales.
    correst : array-like or None
        GAUSS ``correst`` for the joint random-coefficient + differenced-kernel
        correlation matrix: ``1`` estimates a correlation, ``0`` fixes it at
        exactly zero through the restricted Cholesky (GAUSS ``restcholconst``).
        Shape ``(k + nc - 1, k + nc - 1)``, ``k = len(normvar) + len(logvar) +
        len(yjvar)``: the random coefficients in that order, then the kernel
        errors of alternatives 2..nc differenced against the first (labelled
        ``ker[alt-alt1]``); or ``(nc - 1, nc - 1)`` for the kernel block only.
        Restricted pairs are removed from the parameter vector and reported as
        0. Upper-triangular (GAUSS) or symmetric; the strict upper triangle
        defines the restriction and the diagonal must be ones. ``None``
        (default) restricts nothing. Restricting a pair that ``randdiag`` or
        ``copula=False`` already holds is harmless; kernel pairs cannot be
        restricted with ``iid=True``. If a restriction cannot be met at the
        estimate it is released (GAUSS clip) and a ``RuntimeWarning`` is
        issued.
    n_rep : int
        Number of MSL replications (GAUSS ``nrep``), default 125.
    intordn1 : int
        Gauss-Hermite node count for ``meanyj`` (GAUSS ``_intordn1``), default 92.
    spher : bool
        Spherical (True) vs radial (False) correlation-Cholesky
        parameterization.  Only the radial path is implemented downstream.
    scal : float
        Scaling constant in ``newcholparmscaled`` (GAUSS ``scal``).
    floor_pcomp : float
        Per-observation kernel-probability floor applied before the log
        (GAUSS ``w5`` / kernel prob floor), default ``1e-10``.
    floor_z : float
        Per-person simulated-probability floor after averaging over draws
        (GAUSS ``w2``), default ``1e-100``.
    draw_method : {"scipy", "explicit"}
        Halton source; defaults to "scipy". Both sources always automatically
        skip the first 10 Halton points once per generated sequence, before
        assigning draws to individuals.
        "explicit" uses the deterministic
        GAUSS-style digit-permutation source up to 16 dimensions; above that it
        warns and falls back to SciPy using draw_seed. Within the
        explicit dimension limit, draw_seed is ignored: with the default corbreak=1, rantuff=0, rancolumn=0 the draws are fully deterministic (identical for every run and every draw_seed); randomized options would seed from the GAUSS formula 9_836_506 + (run-1)*40_000, not draw_seed. With no random coefficients a zero-width fixture is used.
    draw_seed : int or None
        Seed for the runtime scrambled-Halton draw source (default 13811).
    maxiter : int
        Maximum number of optimizer iterations.
    optimizer : str
        Optimization method: "bfgs" (default), "lbfgsb", or "newton".
    tol : float
        GAUSS MaxLik ``gradtol``: stop once the relative gradient
        ``max_k |g_k| * max(|x_k|, 1) / max(|f|, 1)`` of the per-individual
        mean -LL falls below this (default 1e-5, the GAUSS default).
    tol_check : float
        Gradient-norm threshold used to flag convergence after the fit.
    reset_collapsed_sd : bool
        If a random-coefficient SD collapses to ~0 (log SD < -5), reset it to
        its start value and refit, keeping the better optimum (default True).
    want_covariance : bool
        If True, compute the parameter covariance at convergence via the
        reporting-space BHHH pass.
    se_method : str
        Standard-error method.  Only "bhhh" is implemented.
    verbose : int
        Verbosity: 0 = silent, 1 = optimizer summary, 2 = per-iteration
        objective values, 3 = per-iteration parameter / gradient table.
    seed : int or None
        Random seed kept for cross-model symmetry (the draw source uses
        ``draw_seed``).
    startb : NDArray or None
        User-supplied starting values (full ``theta`` in estimation space).
        If None, defaults to zeros.

    Notes
    -----
    Panel parity note (GAUSS): for genuine panel data GAUSS requires
    ``_nocorrrcker = 1`` (``copula = False``); the copula path is cross-sectional
    only.  The shipped TRAVELMODE benchmark is cross-sectional but the LL fixture
    was dumped with ``copula = False``.
    """

    # --- random-coefficient specification (GAUSS name lists) ----------------
    normvar: Sequence[str] = field(default_factory=tuple)
    logvar: Sequence[str] = field(default_factory=tuple)
    yjvar: Sequence[str] = field(default_factory=tuple)
    varneg: Sequence[str] = field(default_factory=tuple)
    varpos: Sequence[str] = field(default_factory=tuple)
    fix_location_zero: Sequence[str] = field(default_factory=tuple)

    # --- panel / weights -----------------------------------------------------
    person_id: str | None = None
    weight_var: str | None = None

    # --- kernel / copula -----------------------------------------------------
    iid: bool = False
    copula: bool = False
    scaling: Literal["sumsq", "first"] = "sumsq"
    method: str = "ovus"

    # --- MSL / reparameterization -------------------------------------------
    randdiag: bool = False
    correst: NDArray | None = None
    n_rep: int = 125
    intordn1: int = 92
    spher: bool = False
    scal: float = 1.0
    floor_pcomp: float = 1e-10
    floor_z: float = 1e-100
    draw_seed: int | None = 13811

    # --- optimizer -----------------------------------------------------------
    maxiter: int = 2000
    optimizer: Literal["bfgs", "lbfgsb", "newton"] = "bfgs"
    tol: float = 1e-5
    tol_check: float = 1e-5
    reset_collapsed_sd: bool = True
    want_covariance: bool = True
    se_method: Literal["bhhh"] = "bhhh"
    verbose: int = 1
    seed: int | None = 14287
    startb: NDArray | None = None
    start_from_shares: bool = False
    draw_method: Literal["scipy", "explicit"] = "scipy"

    def __post_init__(self) -> None:
        from pybhatlib.mixed._draws import _validate_draw_method
        from pybhatlib.models._mnp_scaling import validate_scaling

        validate_scaling(self.scaling)
        _validate_draw_method(self.draw_method)
        if self.correst is not None:
            # Format only: the shape and the iid check need the model's
            # dimensions (MixingSpec.from_var_names, at model construction).
            from pybhatlib.matgradient._restricted import validate_correst

            validate_correst(self.correst)
