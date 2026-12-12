"""MORP model control structure.

Configures the estimation procedure for the Multivariate Ordered Response
Probit (MORP) model, analogous to BHATLIB's morpControl struct.
"""

from __future__ import annotations

import warnings
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

__all__ = ["MORPControl", "morp_control_replace", "morp_control_asdict"]

# Canonical field names for MORPControl (used by shims below).
#
# IMPORTANT — when adding/removing a field on ``MORPControl.__init__``,
# update this tuple in lock-step.  A missed update is *silent*:
# ``morp_control_replace`` will reject the field as "unknown" while
# ``morp_control_asdict`` will simply omit it, which may then surface as
# a NotImplementedError or a missing attribute deep inside ``morp_loglik``.
_MORP_CONTROL_FIELDS = (
    "iid",
    "correst",
    "heteronly",
    "fix_scales",
    "method",
    "spherical",
    "maxiter",
    "tol",
    "optimizer",
    "se_method",
    "se_diagnostic",
    "verbose",
    "seed",
    "startb",
    "analytic_grad",
)


class MORPControl:
    """Control structure for MORP model estimation.

    Attributes
    ----------
    iid : bool
        If True, assume independent errors across dimensions.
    correst : NDArray or None
        Correlation restriction matrix (GAUSS ``correst``), ``D x D`` over the
        ordinal outcomes. Off-diagonal 1 = correlation estimated, 0 =
        correlation fixed at exactly zero; the diagonal must be ones. GAUSS's
        upper-triangular form (zeros below the diagonal) and a symmetric
        matrix are both accepted. Only the active correlations are parameters:
        the matrix is built with the restricted Cholesky (GAUSS
        ``restcholconst``), so it stays positive definite and the masked
        correlations are exactly zero. ``None`` (default) estimates every
        correlation. Cannot be combined with ``iid=True`` or
        ``heteronly=True``.
    heteronly : bool
        If True, estimate only heteroscedastic errors (no correlations).
    fix_scales : bool
        If True (default), fix all latent-utility scales at 1 and estimate
        only the correlation parameters (matches GAUSS BHATLIB MORP's
        unit-variance identification convention). Only applies when
        ``iid=False`` and ``heteronly=False``.

        This is the *correct* identification for a multivariate ordered-
        response probit: each dimension's latent-utility variance is not
        separately identified from its threshold spacing, so the (D-1)
        free heteroscedastic scales of the legacy ``fix_scales=False`` path
        are unidentified and make the full-covariance model fail to
        converge (see UTA report, 2026-06). The default was flipped to
        ``True`` so that ``MORPControl(iid=False)`` matches GAUSS BHATLIB
        MORP out of the box. Set ``fix_scales=False`` only to deliberately
        reproduce the legacy (unidentified) free-scale layout, e.g. for
        gradient-path testing.
    method : str
        MVNCD method: "me", "ovus", "tvbs", "bme", "ovbs", "ssj", "scipy".
    spherical : bool
        If True, use spherical parameterization for correlation matrix.
    maxiter : int
        Maximum optimizer iterations.
    tol : float
        Convergence tolerance (gradient norm).
    optimizer : str
        Optimization method: "bfgs" or "lbfgsb".
    se_method : str
        Standard-error method: "bhhh" (default, matches GAUSS BHATLIB
        ``_max_CovPar=2``), "hessian" (inverse observed information),
        or "sandwich" (robust). The estimator named here is the one wired
        to ``.se`` / ``.t_stat`` / ``.p_value``.
    se_diagnostic : bool
        If True, compute *all three* SE estimators (BHHH, Hessian,
        sandwich) at the converged MLE and print the side-by-side
        diagnostic block in ``summary()``. Large divergence between the
        three is a misspecification signal — under correct specification
        they converge asymptotically via the information-matrix equality.
        Default ``False``: only the primary ``se_method`` estimator is
        computed, which roughly halves post-convergence time (the
        observed-Hessian estimator needs ``2 * n_params`` extra full
        gradient evaluations). Turn it on when you actually want the
        comparison. ``se_bhhh`` / ``se_hessian`` / ``se_sandwich`` on the
        result are populated only for the estimator(s) actually computed.
    verbose : int
        Verbosity: 0=silent, 1=summary, 2=per-iteration.
    seed : int or None
        Random seed for reproducibility.
    startb : NDArray or None
        User-supplied starting values.
    analytic_grad : bool
        If True (default), use the analytic log-likelihood gradient when
        ``method`` is one of ``{"me", "ovus"}``. Otherwise, or when
        ``method`` selects an unsupported MVNCD approximation, fall back
        silently to central finite differences.

    Notes
    -----
    The ``indep`` parameter and attribute are deprecated. Use ``iid`` instead.
    Passing ``indep=True`` at construction emits a :class:`DeprecationWarning`
    and sets ``iid`` accordingly.

    Examples
    --------
    >>> MORPControl(iid=True)         # canonical
    >>> MORPControl(indep=True)       # deprecated, emits DeprecationWarning
    """

    def __init__(
        self,
        iid: bool = False,
        correst: NDArray | None = None,
        heteronly: bool = False,
        fix_scales: bool = True,
        method: str = "ovus",
        spherical: bool = True,
        maxiter: int = 200,
        tol: float = 1e-5,
        optimizer: Literal["bfgs", "lbfgsb"] = "bfgs",
        se_method: Literal["bhhh", "hessian", "sandwich"] = "bhhh",
        se_diagnostic: bool = False,
        verbose: int = 1,
        seed: int | None = 14287,
        startb: NDArray | None = None,
        analytic_grad: bool = True,
        *,
        # Deprecated alias — must be keyword-only to avoid position conflicts
        indep: bool | None = None,
    ) -> None:
        if indep is not None:
            warnings.warn(
                "MORPControl(indep=...) is deprecated; use MORPControl(iid=...) instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            iid = bool(indep)

        if correst is not None:
            from pybhatlib.matgradient._restricted import (
                _check_combination,
                validate_correst,
            )

            _check_combination(correst, iid=iid, heteronly=heteronly)
            validate_correst(correst)

        self.iid = iid
        self.correst = correst
        self.heteronly = heteronly
        self.fix_scales = fix_scales
        self.method = method
        self.spherical = spherical
        self.maxiter = maxiter
        self.tol = tol
        self.optimizer = optimizer
        self.se_method = se_method
        self.se_diagnostic = se_diagnostic
        self.verbose = verbose
        self.seed = seed
        self.startb = startb
        self.analytic_grad = analytic_grad

    # ------------------------------------------------------------------
    # Backward-compat property for ctrl.indep / ctrl.indep = v
    # ------------------------------------------------------------------

    @property
    def indep(self) -> bool:
        """Deprecated alias for :attr:`iid`.

        .. deprecated::
            Use :attr:`iid` instead.
        """
        warnings.warn(
            "MORPControl.indep is deprecated; use MORPControl.iid instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.iid

    @indep.setter
    def indep(self, value: bool) -> None:
        warnings.warn(
            "MORPControl.indep is deprecated; use MORPControl.iid instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.iid = bool(value)

    def __repr__(self) -> str:
        correst = (
            None if self.correst is None else np.asarray(self.correst).tolist()
        )
        return (
            f"MORPControl(iid={self.iid!r}, correst={correst!r}, "
            f"heteronly={self.heteronly!r}, "
            f"fix_scales={self.fix_scales!r}, method={self.method!r}, "
            f"spherical={self.spherical!r}, maxiter={self.maxiter!r}, "
            f"tol={self.tol!r}, optimizer={self.optimizer!r}, "
            f"se_method={self.se_method!r}, se_diagnostic={self.se_diagnostic!r}, "
            f"verbose={self.verbose!r}, seed={self.seed!r}, "
            f"analytic_grad={self.analytic_grad!r})"
        )


# ---------------------------------------------------------------------------
# dataclasses-compatibility shims
# ---------------------------------------------------------------------------
# MORPControl is a plain class (not a @dataclass) so that it can support the
# ``indep=`` keyword-only deprecation alias.  Code that previously relied on
# ``dataclasses.replace`` / ``dataclasses.asdict`` should use these helpers.


def morp_control_replace(ctrl: "MORPControl", **changes: Any) -> "MORPControl":
    """Return a new :class:`MORPControl` with selected fields replaced.

    Drop-in replacement for ``dataclasses.replace(ctrl, ...)`` for callers
    that were using the old ``@dataclass``-based ``MORPControl``.

    Parameters
    ----------
    ctrl : MORPControl
        The control instance to copy.
    **changes
        Fields to override.  Only canonical field names are accepted;
        the deprecated ``indep`` alias is intentionally *not* supported here.

    Returns
    -------
    MORPControl
        A fresh instance with ``changes`` applied on top of ``ctrl``'s values.

    Raises
    ------
    TypeError
        If any key in ``changes`` is not a recognised MORPControl field.

    Examples
    --------
    >>> ctrl = MORPControl(maxiter=100)
    >>> ctrl2 = morp_control_replace(ctrl, maxiter=500, verbose=0)
    >>> ctrl2.maxiter
    500
    """
    unknown = set(changes) - set(_MORP_CONTROL_FIELDS)
    if unknown:
        raise TypeError(
            f"morp_control_replace() got unknown field(s): {sorted(unknown)}"
        )
    current: dict[str, Any] = {f: getattr(ctrl, f) for f in _MORP_CONTROL_FIELDS}
    current.update(changes)
    return MORPControl(**current)


def morp_corr_restriction(n_dims: int, control: "MORPControl"):
    """The :class:`~pybhatlib.matgradient.CorrRestriction` of ``control.correst``.

    ``None`` when no correlation is restricted (``correst`` is ``None`` or all
    ones). The free correlations use the model's own parameterization:
    spherical angles (``spherical=True``) or direct ``tanh``.

    Raises
    ------
    ValueError
        If ``correst`` is not a valid ``n_dims x n_dims`` restriction matrix, or
        is combined with ``iid=True`` / ``heteronly=True``.
    """
    from pybhatlib.matgradient._restricted import correst_restriction

    return correst_restriction(
        getattr(control, "correst", None),
        n_dims,
        param="spherical" if getattr(control, "spherical", True) else "tanh",
        iid=bool(control.iid),
        heteronly=bool(getattr(control, "heteronly", False)),
    )


def n_morp_corr_params(n_dims: int, control: "MORPControl") -> int:
    """Number of correlation parameters of the full-covariance MORP block."""
    restriction = morp_corr_restriction(n_dims, control)
    if restriction is not None:
        return restriction.n_free
    return n_dims * (n_dims - 1) // 2


def morp_corr_pairs(n_dims: int, control: "MORPControl") -> list[tuple[int, int]]:
    """Estimated correlation pairs ``(i, j)``, ``i < j``, in reporting order.

    Row-based upper-triangular order (the ``corr_<i>_<j>`` names and the
    reported correlation entries); restricted pairs are omitted.
    """
    restriction = morp_corr_restriction(n_dims, control)
    pairs = [(i, j) for i in range(n_dims) for j in range(i + 1, n_dims)]
    if restriction is None:
        return pairs
    return [p for p in pairs if restriction.mask[p]]


def morp_control_asdict(ctrl: "MORPControl") -> dict[str, Any]:
    """Return a shallow-copy dict of all canonical :class:`MORPControl` fields.

    Drop-in replacement for ``dataclasses.asdict(ctrl)`` for callers that
    were using the old ``@dataclass``-based ``MORPControl``.

    Parameters
    ----------
    ctrl : MORPControl
        The control instance to convert.

    Returns
    -------
    dict
        Mapping of field name → current value for all canonical fields.

    Examples
    --------
    >>> ctrl = MORPControl(iid=True, verbose=0)
    >>> d = morp_control_asdict(ctrl)
    >>> d["iid"]
    True
    """
    return {f: getattr(ctrl, f) for f in _MORP_CONTROL_FIELDS}
