"""MNLMixed model control structure.

Configures estimation of the Mixed Multinomial Logit (MNLMixed) model — an MNL
softmax kernel mixed over random coefficients via the shared MSL engine
(``pybhatlib.mixed``).  The random-coefficient specification is given as lists
of variable names (mirroring the GAUSS ``MIXMNL.gss`` globals ``normvar`` /
``logvar`` / ``yjvar`` / ``varneg`` / ``varpos``); the MSL / reparameterization
knobs (``n_rep`` / ``intordn1`` / ``spher`` / ``scal``) and the panel person-id
column mirror the corresponding ``MNPControl`` fields.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Sequence

from numpy.typing import NDArray


@dataclass
class MNLMixedControl:
    """Control structure for MNLMixed model estimation.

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
    fix_location_zero : sequence of str
        Additive random-coefficient variables whose fixed/location means are
        pinned to zero while their random components remain estimable.
    person_id : str or None
        Column holding the panel person identifier.  ``None`` (default) treats
        every observation as its own person (cross-sectional; ``Dmask = I``).
    weight_var : str or None
        Column holding observation weights. ``None`` assigns unit weight to
        every observation. Panel weights are averaged within each person.
    randdiag : bool
        If True, fix the random-coefficient correlation matrix to the identity
        (GAUSS ``_randdiag``) instead of estimating a full correlation matrix.
    correst : array-like (k, k) or None
        GAUSS ``correst`` for the random-coefficient correlation matrix, with
        ``k = len(normvar) + len(logvar) + len(yjvar)`` rows/columns in that
        order: ``1`` estimates a correlation, ``0`` fixes it at exactly zero
        through the restricted Cholesky (GAUSS ``restcholconst``). Restricted
        pairs are removed from the parameter vector and reported as 0.
        Upper-triangular (GAUSS) or symmetric; the strict upper triangle defines
        the restriction and the diagonal must be ones. ``None`` (default)
        restricts nothing; redundant with ``randdiag=True``. If a restriction
        cannot be met at the estimate it is released (GAUSS clip) and a
        ``RuntimeWarning`` is issued.
    n_rep : int
        Number of MSL replications (GAUSS ``nrep``, default 125).
    intordn1 : int
        Gauss-Hermite node count for ``meanyj`` (GAUSS ``intordn1``), default 92.
    spher : bool
        Spherical (True) vs radial (False) correlation-Cholesky
        parameterization.  Only the radial path is implemented downstream.
    scal : float
        Scaling constant in ``newcholparmscaled`` (GAUSS ``scal``).
    floor_pcomp : float
        Per-observation kernel-probability floor applied before the log
        (GAUSS ``w1``), default ``1e-10``.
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
        Optimization method: "bfgs" (default), "lbfgsb", or "newton" (Newton-CG,
        gradient only).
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
        If True, compute the parameter covariance matrix at convergence via the
        reporting-space BHHH pass.
    se_method : str
        Standard-error method.  Only "bhhh" (cross-product of the
        per-individual score, matching GAUSS ``_max_CovPar = 2``) is currently
        implemented.
    verbose : int
        Verbosity: 0 = silent, 1 = optimizer summary, 2 = per-iteration
        objective values, 3 = per-iteration parameter / gradient table.
    seed : int or None
        Random seed for reproducibility (alias kept for cross-model symmetry;
        the draw source uses ``draw_seed``).
    startb : NDArray or None
        User-supplied starting values (full ``theta`` in estimation space).
        If None, defaults to zeros.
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
    draw_method: Literal["scipy", "explicit"] = "scipy"

    def __post_init__(self) -> None:
        from pybhatlib.mixed._draws import _validate_draw_method

        _validate_draw_method(self.draw_method)
        if self.correst is not None:
            # Format only: the shape and the iid check need the model's
            # dimensions (MixingSpec.from_var_names, at model construction).
            from pybhatlib.matgradient._restricted import validate_correst

            validate_correst(self.correst)
