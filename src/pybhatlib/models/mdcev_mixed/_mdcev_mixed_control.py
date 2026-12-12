"""Mixed MDCEV model control structure.

Configures estimation of the mixed / panel Multiple Discrete-Continuous Extreme
Value (MDCEV) model — an MDCEV logit-Jacobian kernel mixed over random
*baseline-utility* coefficients via the shared MSL engine (:mod:`pybhatlib.mixed`).

The random-coefficient specification is given as lists of baseline-utility
variable names (mirroring the GAUSS ``Mixed Traditional MDCEV.gss`` globals
``normvar`` / ``logvar`` / ``yjvar`` / ``varneg`` / ``varpos``); the MSL /
reparameterization knobs (``n_rep`` / ``intordn1`` / ``spher`` / ``scal``) and the
panel person-id column mirror :class:`~pybhatlib.models.mnl_mixed._mnl_mixed_control.MNLMixedControl`.
The MDCEV-specific fields (``utility`` / ``outside_good_gamma`` / ``weight_var``)
mirror :class:`~pybhatlib.models.mdcev._mdcev_control.MDCEVControl`.

The translation (``gamma``) parameters and the MDCEV kernel error scale are
kernel-owned, **non-mixed** parameters; only the baseline-utility coefficients
are mixed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Sequence

from numpy.typing import NDArray


@dataclass
class MDCEVMixedControl:
    """Control structure for mixed MDCEV model estimation.

    Attributes
    ----------
    utility : {"trad", "linear"}
        Outside-good utility specification passed through to the shipped MDCEV
        likelihood (:class:`~pybhatlib.models.mdcev._mdcev_control.MDCEVControl`):
        ``"trad"`` (Bhat 2008) or ``"linear"`` (Bhat 2018).
    normvar : sequence of str
        Baseline-utility variables carrying a normal random coefficient (GAUSS
        ``normvar``).
    logvar : sequence of str
        Baseline-utility variables carrying a log-normal random coefficient
        (GAUSS ``logvar``). Each must also appear in ``varneg`` or ``varpos``.
    yjvar : sequence of str
        Baseline-utility variables carrying a Yeo-Johnson-transformed random
        coefficient (GAUSS ``yjvar``).
    varneg, varpos : sequence of str
        Fixed components constrained to a strictly negative / positive sign
        (GAUSS ``varneg`` / ``varpos``).
    person_id : str or None
        Column holding the panel person identifier. ``None`` (default) treats
        every observation as its own person (cross-sectional; ``Dmask = I``).
        When set to a column name the model reads that column for panel grouping.
    weight_var : str or None
        Column name for observation weights. ``None`` defaults to the ``"uno"``
        column of ones (GAUSS ``{ weight, wtind } = indices(dataset, "uno")``).
    outside_good_gamma : float
        Fixed satiation value forced on the outside good (GAUSS
        ``u[.,1] = -1000``); passed through to the kernel's MDCEV control.
        It is excluded from ``gamma_spec``, optimization, and reported parameters.
    gauss_zero_floor : bool
        Defaults to ``False`` for estimation. Use log densities and their
        scores even when the corresponding densities round to zero. Set to
        ``True`` only for legacy GAUSS likelihood comparisons. Replacing each
        underflowed density with ``1e-4`` and a zero score can outweigh valid
        draws and cause premature convergence.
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
        Number of MSL replications (GAUSS ``nrep``), default 125.
    intordn1 : int
        Gauss-Hermite node count for ``meanyj`` (GAUSS ``_intordn1``), default 92.
    spher : bool
        Spherical (True) vs radial (False) correlation-Cholesky parameterization.
        Only the radial path is implemented downstream.
    scal : float
        Scaling constant in ``newcholparmscaled`` (GAUSS ``scal``).
    floor_pcomp : float
        Per-observation kernel-probability floor applied before the log (GAUSS
        ``w1``). Defaults to ``0.0`` to match the GAUSS mixed MDCEV driver, which
        sets ``w1 = 0`` (the MDCEV logit likelihood is strictly positive).
    floor_z : float
        Per-person simulated-probability floor after averaging over draws (GAUSS
        ``w2``). Defaults to ``0.0`` (GAUSS ``w2 = 0``).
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
    optimizer : {"bfgs", "lbfgsb"}
        Optimization method.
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
        Standard-error method. Only "bhhh" (cross-product of the per-individual
        score, matching GAUSS ``_max_CovPar = 2``) is currently implemented.
    verbose : int
        Verbosity: 0 = silent, 1 = optimizer summary, 2 = per-iteration
        objective values, 3 = per-iteration parameter / gradient table.
    seed : int or None
        Random seed for reproducibility (kept for cross-model symmetry; the draw
        source uses ``draw_seed``).
    startb : NDArray or None
        User-supplied starting values (full ``theta`` in estimation space,
        ``[beta | gamma | rcor | kern | scal | lam]`` order). If None, defaults
        to zeros. The outside-good gamma is supplied by ``outside_good_gamma``
        and is not part of the parameter vector.
        The ``kern`` entry is ``log(sigma)``, not the natural ``sigma`` stored
        in ``MDCEVMixedResults.params`` and accepted by
        ``mdcev_mixed_ate_from_params``. A zero kernel start therefore means
        ``sigma = 1``. Do not pass the reported vector directly as ``startb``:
        the other transformed blocks also require optimizer-space values.
    """

    utility: Literal["trad", "linear"] = "trad"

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
    outside_good_gamma: float = -1000.0

    # --- MSL / reparameterization -------------------------------------------
    randdiag: bool = False
    correst: NDArray | None = None
    n_rep: int = 125
    intordn1: int = 92
    spher: bool = False
    scal: float = 1.0
    floor_pcomp: float = 0.0
    floor_z: float = 0.0
    gauss_zero_floor: bool = False
    draw_seed: int | None = 13811

    # --- optimizer -----------------------------------------------------------
    maxiter: int = 2000
    optimizer: Literal["bfgs", "lbfgsb"] = "bfgs"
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
