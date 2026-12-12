"""Zero restrictions on correlation matrices (GAUSS ``correst``).

BHATLIB restricts selected correlations of a correlation matrix to zero with a
0/1 matrix ``correst`` (``capomegaindx``): a 1 marks a correlation that is
estimated, a 0 one that is fixed at zero. Only the active correlations carry a
parameter. GAUSS builds the restricted matrix with the *restricted Cholesky*
(``restcholconst`` / ``restcholunconst(scaled)``, matgradient.src): the
correlation matrix is ``U' U`` with the upper Cholesky factor built column by
column from partial correlations ``z_ab`` (``a < b``),

    U[a, b] = z_ab * prod_{k<a} sqrt(1 - z_kb^2),
    U[b, b] = prod_{k<b} sqrt(1 - z_kb^2),

so ``z_ab`` is the partial correlation of ``a`` and ``b`` given ``0, ..., a-1``.
At an active position ``z_ab`` is the link of its parameter; at a restricted
position it is *solved* so that the correlation is exactly zero:

    z_ab = - sum_{k<a} U[k, a] U[k, b] / (U[a, a] * prod_{k<a} sqrt(1 - z_kb^2)).

For the first row this is ``z_0b = 0``. The matrix is positive definite by
construction and the restricted entries are exactly zero, unlike building the
full matrix and zeroing entries afterwards (which can leave an indefinite
matrix whose remaining entries still depend on the masked parameters).

Not every combination of active values is compatible with the zero pattern:
the solved ``|z_ab|`` can reach 1. GAUSS then clips it to ``+/-0.98`` and
releases that restriction (printing a warning); this module does the same
(``clip``) and reports the released pairs so a model can warn at its estimate.

The gradient is the GAUSS chain ``grestcholunconstcor = gnewsdoubstar *
gnewcholcor``: the Jacobian of the full (imputed) parameter vector with respect
to the active parameters times the gradient of the correlation matrix with
respect to the full vector. Here it is computed exactly by forward-mode
differentiation of the column recursion (GAUSS's ``gresttounrestchol`` assumes
feasibility; the forward recursion also differentiates a released position
correctly, as a constant).

Three links from the real line to ``z`` are supported, matching pybhatlib's
correlation parameterizations:

* ``"radial"`` -- GAUSS ``newcholparmscaled``: ``z = tanh(theta / (2 scal))``;
  parameters in ``vecndup`` (row-based upper-triangular) order. Used by the
  mixed models' joint correlation.
* ``"spherical"`` -- pybhatlib :func:`~pybhatlib.matgradient.theta_to_corr`:
  ``z_ab = cos(pi * logistic(theta))``; parameters in that function's angle
  order (column-wise over the upper factor). Used by MORP / MNP kernels.
* ``"tanh"`` -- the direct MORP parameterization ``corr_ab = tanh(theta)`` (not
  a Cholesky map): restricted entries are simply zero.

GAUSS reference: ``restcorindx``, ``restcholconst``, ``restcholunconst``,
``restcholunconstscaled``, ``gresttounrestchol``, ``grestcholunconst``,
``grestcholunconstscaled``, ``grestcholunconstcor``,
``grestcholunconstcorscaled`` (matgradient.src).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
from numpy.typing import NDArray

from pybhatlib.utils._safe_reparam import safe_cholesky

__all__ = [
    "CorrRestriction",
    "validate_correst",
    "restcorindx",
    "restcholunconstscaled",
    "grestcholunconstscaled",
    "grestcholunconstcorscaled",
]

#: GAUSS ``restcholconst`` replaces an infeasible implied partial correlation
#: by ``+/-0.98`` and releases that zero restriction.
DEFAULT_CLIP = 0.98

# pybhatlib ``_newchol_cs`` keeps the radial link strictly inside (-1, 1).
_RADIAL_LIMIT = 1.0 - 1e-12
# pybhatlib ``_build_cholesky_from_angles`` thresholds (GAUSS values).
_COS_THRESH = 6.12324e-17
_SIN_THRESH = 1.22465e-16

Param = Literal["radial", "spherical", "tanh"]


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------


def validate_correst(
    correst, K: Optional[int] = None, *, name: str = "correst"
) -> Optional[NDArray]:
    """Validate a correlation-restriction matrix and return its symmetric mask.

    Parameters
    ----------
    correst : array-like (K, K) or None
        0/1 (or boolean) matrix. Off-diagonal 1 = correlation estimated, 0 =
        correlation fixed at zero. The diagonal must be all ones. The strict
        upper triangle defines the restriction; the lower triangle must be
        either all zero (GAUSS's upper-diagonal ``correst``) or the mirror of
        the upper triangle (a symmetric matrix).
    K : int, optional
        Expected dimension. ``None`` skips the shape check (the dimension is not
        known yet, e.g. in a control object).
    name : str
        Name used in error messages.

    Returns
    -------
    mask : ndarray of bool, shape (K, K), or None
        Symmetric mask (``True`` = estimated) with a true diagonal; ``None`` when
        ``correst`` is ``None``.

    Raises
    ------
    ValueError
        If the matrix is not square (or not ``K x K``), has entries other than
        0/1, has a diagonal entry other than 1, or a lower triangle that is
        neither zero nor the mirror of the upper triangle.
    """
    if correst is None:
        return None
    arr = np.asarray(correst)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"{name} must be a square matrix, got shape {arr.shape}")
    if K is not None and arr.shape != (K, K):
        raise ValueError(
            f"{name} must have shape {(K, K)} (one row/column per dimension of "
            f"the restricted correlation matrix), got {arr.shape}"
        )
    if arr.dtype == bool:
        m = arr.copy()
    else:
        try:
            vals = arr.astype(np.float64)
        except (TypeError, ValueError) as err:
            raise ValueError(f"{name} must contain only 0 and 1") from err
        if not np.all((vals == 0.0) | (vals == 1.0)):
            raise ValueError(f"{name} must contain only 0 and 1")
        m = vals == 1.0
    if not np.all(np.diag(m)):
        raise ValueError(f"{name} must have a diagonal of ones")
    upper = np.triu(m, 1)
    lower = np.tril(m, -1)
    if lower.any() and not np.array_equal(lower, upper.T):
        raise ValueError(
            f"{name} must be upper-triangular (GAUSS convention: zeros below the "
            "diagonal) or symmetric; its lower triangle is neither"
        )
    n = m.shape[0]
    return upper | upper.T | np.eye(n, dtype=bool)


def _check_combination(correst, *, iid: bool = False, heteronly: bool = False,
                       name: str = "correst") -> None:
    if correst is None:
        return
    if iid:
        raise ValueError(
            f"{name} cannot be combined with iid=True: iid already fixes every "
            "correlation at zero"
        )
    if heteronly:
        raise ValueError(
            f"{name} cannot be combined with heteronly=True: heteronly estimates "
            "no correlations"
        )


# ---------------------------------------------------------------------------
# index helpers
# ---------------------------------------------------------------------------


def _vecndup_pairs(K: int) -> list[tuple[int, int]]:
    """Strict upper-triangle pairs in GAUSS ``vecndup`` (row-based) order."""
    return [(a, b) for a in range(K) for b in range(a + 1, K)]


def _angle_index(a: int, b: int) -> int:
    """Position of pair ``(a, b)``, ``a < b``, in the spherical angle order.

    :func:`~pybhatlib.matgradient.theta_to_corr` stores the angle of lower
    element ``(i, j)`` (``j < i``) at ``i*(i-1)/2 + j``; the pair ``(a, b)`` of
    the upper factor is the lower element ``(b, a)``.
    """
    return b * (b - 1) // 2 + a


def restcorindx(capomegaindx) -> tuple[int, NDArray, NDArray]:
    """Active and inactive positions of a restriction matrix (GAUSS ``restcorindx``).

    Parameters
    ----------
    capomegaindx : array-like (K, K)
        Restriction matrix (see :func:`validate_correst`).

    Returns
    -------
    numact : int
        Number of active (estimated) correlations.
    actindx : ndarray of int
        0-based ``vecndup`` positions of the active correlations.
    inactindx : ndarray of int
        0-based ``vecndup`` positions of the correlations fixed at zero (empty
        when there are none; GAUSS returns ``0``).
    """
    mask = validate_correst(capomegaindx, name="capomegaindx")
    K = mask.shape[0]
    flags = np.array([mask[a, b] for a, b in _vecndup_pairs(K)], dtype=bool)
    pos = np.arange(flags.size)
    return int(flags.sum()), pos[flags], pos[~flags]


# ---------------------------------------------------------------------------
# core: restricted Cholesky factor with forward-mode derivatives
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Factor:
    """Restricted upper Cholesky factor and its derivatives (internal)."""

    U: NDArray                    # (K, K), U.T @ U = correlation matrix
    z: NDArray                    # (n,) partial correlations, vecndup order
    released: NDArray             # (n,) bool, vecndup order
    dU: Optional[NDArray] = None  # (n_par, K, K)
    dz: Optional[NDArray] = None  # (n_par, n)


def _restricted_factor(
    z_in: NDArray,
    s_in: NDArray,
    dz_in: NDArray,
    ds_in: NDArray,
    free: NDArray,
    col: NDArray,
    K: int,
    n_par: int,
    clip: float,
    want_grad: bool,
) -> _Factor:
    """Column recursion of GAUSS ``restcholconst`` with exact derivatives.

    ``z_in`` / ``s_in`` (``= sqrt(1 - z^2)``) and their derivatives ``dz_in`` /
    ``ds_in`` with respect to each position's own parameter are read at the free
    positions only (``vecndup`` order). ``col[p]`` is the parameter column of
    free position ``p``. Restricted positions get the partial correlation that
    makes their correlation exactly zero (clipped to ``+/-clip`` and released
    when infeasible).
    """
    n = K * (K - 1) // 2
    pos = np.full((K, K), -1, dtype=np.int64)
    for p, (a, b) in enumerate(_vecndup_pairs(K)):
        pos[a, b] = p
    U = np.zeros((K, K), dtype=np.float64)
    U[0, 0] = 1.0
    z = np.zeros(n, dtype=np.float64)
    released = np.zeros(n, dtype=bool)
    if want_grad:
        dU = np.zeros((n_par, K, K), dtype=np.float64)
        dz = np.zeros((n_par, n), dtype=np.float64)
        zero = np.zeros(n_par, dtype=np.float64)
    for b in range(1, K):
        sq = 1.0  # prod_{k<a} sqrt(1 - z_kb^2)
        dsq = zero.copy() if want_grad else None
        for a in range(b):
            p = pos[a, b]
            if free[p]:
                zab = float(z_in[p])
                sab = float(s_in[p])
                if want_grad:
                    dzab = zero.copy()
                    dzab[col[p]] = dz_in[p]
                    dsab = zero.copy()
                    dsab[col[p]] = ds_in[p]
            else:
                if a == 0:
                    zab = 0.0
                    ok = True
                else:
                    dot = float(U[:a, a] @ U[:a, b])
                    den = float(U[a, a] * sq)
                    zab = -dot / den if den > 0.0 else np.nan
                    ok = bool(np.isfinite(zab)) and abs(zab) < 1.0
                if not ok:
                    # GAUSS restcholconst: clip to +/-0.98, release the restriction.
                    zab = float(np.copysign(clip, zab)) if np.isfinite(zab) else 0.0
                    released[p] = True
                sab = float(np.sqrt(1.0 - zab * zab))
                if want_grad:
                    if ok and a > 0:
                        ddot = dU[:, :a, a] @ U[:a, b] + dU[:, :a, b] @ U[:a, a]
                        dden = dU[:, a, a] * sq + U[a, a] * dsq
                        dzab = -(ddot + zab * dden) / den
                    else:
                        dzab = zero.copy()
                    dsab = -zab * dzab / sab
            z[p] = zab
            U[a, b] = zab * sq
            if want_grad:
                dz[:, p] = dzab
                dU[:, a, b] = dzab * sq + zab * dsq
                dsq = dsq * sab + sq * dsab
            sq = sq * sab
        U[b, b] = sq
        if want_grad:
            dU[:, b, b] = dsq
    if want_grad:
        return _Factor(U=U, z=z, released=released, dU=dU, dz=dz)
    return _Factor(U=U, z=z, released=released)


# ---------------------------------------------------------------------------
# public helper used by the models
# ---------------------------------------------------------------------------


class CorrRestriction:
    """Correlation matrix with selected correlations fixed at zero.

    Parameters
    ----------
    correst : array-like (K, K)
        Restriction matrix (see :func:`validate_correst`).
    param : {"radial", "spherical", "tanh"}
        Parameterization of the free correlations (see the module docstring).
    scal : float
        Radial link scaling (GAUSS ``scal``); ignored by the other links.
    clip : float
        Value an infeasible implied partial correlation is clipped to (GAUSS
        0.98); that restriction is then released.
    name : str
        Name used in error messages.

    Attributes
    ----------
    K : int
    mask : ndarray of bool (K, K)
        Symmetric restriction mask (``True`` = estimated).
    param_pairs : list of (int, int)
        Pairs ``(a, b)``, ``a < b``, of the free correlations, in the order of
        the restricted parameter vector (the parameterization's own order with
        the restricted pairs removed).
    restricted_pairs : list of (int, int)
        Pairs fixed at zero, ``vecndup`` order.
    n_free : int
        Number of free correlation parameters.
    is_restricted : bool
        ``True`` when at least one correlation is fixed at zero.
    """

    def __init__(
        self,
        correst,
        *,
        param: Param = "spherical",
        scal: float = 1.0,
        clip: float = DEFAULT_CLIP,
        name: str = "correst",
    ) -> None:
        mask = validate_correst(correst, name=name)
        if param not in ("radial", "spherical", "tanh"):
            raise ValueError(f"unknown correlation parameterization {param!r}")
        if scal <= 0.0:
            raise ValueError(f"scal must be positive, got {scal}")
        if not 0.0 < clip < 1.0:
            raise ValueError(f"clip must be in (0, 1), got {clip}")
        self.mask: NDArray = mask
        self.K: int = int(mask.shape[0])
        self.param: str = param
        self.scal: float = float(scal)
        self.clip: float = float(clip)
        pairs = _vecndup_pairs(self.K)
        self._pairs = pairs
        self._free = np.array([mask[a, b] for a, b in pairs], dtype=bool)
        if param == "spherical":
            native = sorted(range(len(pairs)), key=lambda p: _angle_index(*pairs[p]))
        else:
            native = list(range(len(pairs)))
        # ``_native[i]``: vecndup position of the i-th entry of the FULL vector.
        self._native = np.array(native, dtype=np.int64)
        free_native = [p for p in native if self._free[p]]
        self.param_pairs: list[tuple[int, int]] = [pairs[p] for p in free_native]
        self.restricted_pairs: list[tuple[int, int]] = [
            pair for p, pair in enumerate(pairs) if not self._free[p]
        ]
        self.n_free: int = len(free_native)
        self._col = np.full(len(pairs), -1, dtype=np.int64)
        for c, p in enumerate(free_native):
            self._col[p] = c
        # vecndup positions of the free parameters, in parameter order.
        self._free_pos = np.array(free_native, dtype=np.int64)
        self.is_restricted: bool = bool((~self._free).any())

    # ------------------------------------------------------------------
    def _check(self, theta) -> NDArray:
        theta = np.asarray(theta, dtype=np.float64).reshape(-1)
        if theta.shape[0] != self.n_free:
            raise ValueError(
                f"expected {self.n_free} free correlation parameter(s), got "
                f"{theta.shape[0]}"
            )
        return theta

    def _link(self, theta: NDArray) -> tuple[NDArray, NDArray, NDArray, NDArray]:
        """``z``, ``s = sqrt(1-z^2)`` and their derivatives, vecndup order."""
        n = len(self._pairs)
        z = np.zeros(n)
        s = np.ones(n)
        dz = np.zeros(n)
        ds = np.zeros(n)
        pos = self._free_pos
        if self.param == "radial":
            c = np.clip(
                np.tanh(theta / (2.0 * self.scal)), -_RADIAL_LIMIT, _RADIAL_LIMIT
            )
            sc = np.sqrt(1.0 - c * c)
            z[pos] = c
            s[pos] = sc
            dz[pos] = sc * sc / (2.0 * self.scal)
            ds[pos] = -c * sc / (2.0 * self.scal)
        else:  # spherical
            sig = 1.0 / (1.0 + np.exp(-theta))
            ang = np.pi * sig
            dang = np.pi * sig * (1.0 - sig)
            cos_v = np.cos(ang)
            sin_v = np.sin(ang)
            cos_v = np.where(np.abs(cos_v) <= _COS_THRESH, 0.0, cos_v)
            sin_v = np.where(np.abs(sin_v) <= _SIN_THRESH, 0.0, sin_v)
            z[pos] = cos_v
            s[pos] = sin_v
            dz[pos] = -sin_v * dang
            ds[pos] = cos_v * dang
        return z, s, dz, ds

    def _factor(self, theta: NDArray, want_grad: bool) -> _Factor:
        z, s, dz, ds = self._link(theta)
        return _restricted_factor(
            z, s, dz, ds, self._free, self._col, self.K, self.n_free,
            self.clip, want_grad,
        )

    def _fix_entries(self, corr: NDArray, released: NDArray) -> NDArray:
        np.fill_diagonal(corr, 1.0)
        for p, (a, b) in enumerate(self._pairs):
            if not self._free[p] and not released[p]:
                corr[a, b] = corr[b, a] = 0.0
        return corr

    # ------------------------------------------------------------------
    def corr(self, theta) -> NDArray:
        """Correlation matrix of the free parameters ``theta``.

        Returns
        -------
        corr : ndarray (K, K)
            Unit diagonal; exactly zero at the restricted pairs (unless a
            restriction had to be released, see :meth:`released_pairs`).
        """
        theta = self._check(theta)
        if self.param == "tanh":
            corr = np.eye(self.K, dtype=np.float64)
            for c, (a, b) in enumerate(self.param_pairs):
                corr[a, b] = corr[b, a] = np.tanh(theta[c])
            return corr
        f = self._factor(theta, want_grad=False)
        return self._fix_entries(f.U.T @ f.U, f.released)

    def corr_jac(self, theta) -> tuple[NDArray, NDArray]:
        """Correlation matrix and its Jacobian with respect to ``theta``.

        Returns
        -------
        corr : ndarray (K, K)
        jac : ndarray (n_free, K*(K+1)//2)
            ``jac[p, c] = d corr_upper[c] / d theta[p]`` over the upper triangle
            including the diagonal, row-based order (the layout of
            :func:`~pybhatlib.matgradient.grad_corr_theta`). Diagonal and
            restricted columns are exactly zero.
        """
        theta = self._check(theta)
        K = self.K
        iu = np.triu_indices(K)
        if self.param == "tanh":
            corr = self.corr(theta)
            jac = np.zeros((self.n_free, K * (K + 1) // 2), dtype=np.float64)
            col_of = {(int(i), int(j)): c for c, (i, j) in enumerate(zip(*iu))}
            for c, (a, b) in enumerate(self.param_pairs):
                jac[c, col_of[(a, b)]] = 1.0 - corr[a, b] ** 2
            return corr, jac
        f = self._factor(theta, want_grad=True)
        corr = self._fix_entries(f.U.T @ f.U, f.released)
        dC = np.einsum("pki,kj->pij", f.dU, f.U)
        dC = dC + np.transpose(dC, (0, 2, 1))
        jac = dC[:, iu[0], iu[1]]
        diag_cols = np.flatnonzero(iu[0] == iu[1])
        jac[:, diag_cols] = 0.0
        col_of = {(int(i), int(j)): c for c, (i, j) in enumerate(zip(*iu))}
        for p, (a, b) in enumerate(self._pairs):
            if not self._free[p] and not f.released[p]:
                jac[:, col_of[(a, b)]] = 0.0
        return corr, jac

    def full_theta(self, theta) -> tuple[NDArray, NDArray]:
        """Full parameter vector with the restricted positions imputed.

        GAUSS ``grestcholunconstscaled`` (``newsdoubstar`` and its Jacobian
        ``gnewsdoubstar``): the restricted positions hold the parameter whose
        link gives the solved partial correlation, so the unrestricted map of
        the full vector reproduces :meth:`corr`.

        Returns
        -------
        theta_full : ndarray (K*(K-1)//2,)
            In the parameterization's own (unrestricted) order.
        jac : ndarray (n_free, K*(K-1)//2)
            ``jac[p, i] = d theta_full[i] / d theta[p]``.
        """
        theta = self._check(theta)
        n = len(self._pairs)
        if self.param == "tanh":
            full = np.zeros(n)
            jac = np.zeros((self.n_free, n))
            for c, p in enumerate(self._free_pos):
                i = int(np.flatnonzero(self._native == p)[0])
                full[i] = theta[c]
                jac[c, i] = 1.0
            return full, jac
        f = self._factor(theta, want_grad=True)
        full_vec = np.zeros(n)        # vecndup order
        jac_vec = np.zeros((self.n_free, n))
        for p in range(n):
            if self._free[p]:
                c = self._col[p]
                full_vec[p] = theta[c]
                jac_vec[c, p] = 1.0
                continue
            zr = f.z[p]
            if self.param == "radial":
                full_vec[p] = self.scal * np.log((1.0 + zr) / (1.0 - zr))
                dzdt = (1.0 - zr * zr) / (2.0 * self.scal)
            else:  # spherical: z = cos(pi * logistic(t))
                ang = float(np.arccos(np.clip(zr, -1.0, 1.0)))
                frac = float(np.clip(ang / np.pi, 1e-12, 1.0 - 1e-12))
                full_vec[p] = np.log(frac / (1.0 - frac))
                dzdt = -np.sin(np.pi * frac) * np.pi * frac * (1.0 - frac)
            jac_vec[:, p] = f.dz[:, p] / dzdt
        return full_vec[self._native], jac_vec[:, self._native]

    def released_pairs(self, theta) -> list[tuple[int, int]]:
        """Restricted pairs whose zero restriction is infeasible at ``theta``.

        GAUSS releases such a restriction (the implied partial correlation is
        clipped to ``+/-0.98``), so the correlation there is not zero.
        """
        theta = self._check(theta)
        if self.param == "tanh":
            return []
        f = self._factor(theta, want_grad=False)
        return [pair for p, pair in enumerate(self._pairs) if f.released[p]]

    def theta_from_corr(self, corr) -> NDArray:
        """Free parameters of a positive-definite correlation matrix.

        Inverse of :meth:`corr` for a matrix that satisfies the restriction
        (zeros at the restricted positions), which it reproduces exactly. Used
        for start values in natural units.
        """
        corr = np.asarray(corr, dtype=np.float64)
        if corr.shape != (self.K, self.K):
            raise ValueError(f"corr must be {self.K}x{self.K}, got {corr.shape}")
        if self.param == "tanh":
            return np.array(
                [np.arctanh(corr[a, b]) for a, b in self.param_pairs], dtype=np.float64
            )
        U = safe_cholesky(corr)[0].T
        out = np.zeros(self.n_free, dtype=np.float64)
        for c, (a, b) in enumerate(self.param_pairs):
            rem = 1.0 - float(np.sum(U[:a, b] ** 2))
            zab = float(np.clip(U[a, b] / np.sqrt(max(rem, 1e-300)), -1.0, 1.0))
            if self.param == "radial":
                zab = float(np.clip(zab, -_RADIAL_LIMIT, _RADIAL_LIMIT))
                out[c] = self.scal * np.log((1.0 + zab) / (1.0 - zab))
            else:
                ang = float(np.arccos(zab))
                frac = float(np.clip(ang / np.pi, 1e-12, 1.0 - 1e-12))
                out[c] = np.log(frac / (1.0 - frac))
        return out


def correst_restriction(
    correst,
    K: int,
    *,
    param: Param,
    scal: float = 1.0,
    iid: bool = False,
    heteronly: bool = False,
    name: str = "correst",
) -> Optional[CorrRestriction]:
    """Validated :class:`CorrRestriction`, or ``None`` when nothing is restricted.

    Raises ``ValueError`` for a malformed ``correst`` or one combined with
    ``iid=True`` / ``heteronly=True``. An all-ones ``correst`` restricts nothing
    and returns ``None`` (the unrestricted code path).
    """
    if correst is None:
        return None
    _check_combination(correst, iid=iid, heteronly=heteronly, name=name)
    mask = validate_correst(correst, K, name=name)
    if mask.all():
        return None
    return CorrRestriction(mask, param=param, scal=scal, name=name)


# ---------------------------------------------------------------------------
# GAUSS-named radial entry points
# ---------------------------------------------------------------------------


def _gauss_index(mask: NDArray, released: list[tuple[int, int]]) -> NDArray:
    K = mask.shape[0]
    out = np.triu(mask.astype(np.float64))
    for a, b in released:
        out[a, b] = 1.0
    out[np.diag_indices(K)] = 1.0
    return out


def restcholunconstscaled(
    sdoubstar, capomegaindx, scal: float = 1.0, *, clip: float = DEFAULT_CLIP
) -> tuple[NDArray, NDArray]:
    """Full radial parameter vector of a restricted correlation matrix.

    Port of GAUSS ``restcholunconstscaled`` (``restcholunconst`` for
    ``scal = 1``).

    Parameters
    ----------
    sdoubstar : array-like (numact,)
        Radial parameters of the active correlations (``vecndup`` order of the
        active positions).
    capomegaindx : array-like (K, K)
        Restriction matrix.
    scal : float
        Radial scaling (``z = tanh(theta / (2 scal))``).
    clip : float
        Value an infeasible implied partial correlation is clipped to.

    Returns
    -------
    newsdoubstar : ndarray (K*(K-1)/2,)
        Full radial vector (``vecndup`` order); ``newcholparmscaled`` of it is
        the Cholesky factor of the restricted correlation matrix.
    newcapomegaindx : ndarray (K, K)
        Upper-triangular 0/1 matrix with a unit diagonal: ``capomegaindx`` with
        released restrictions set to 1.
    """
    r = CorrRestriction(capomegaindx, param="radial", scal=scal, clip=clip,
                        name="capomegaindx")
    full, _ = r.full_theta(sdoubstar)
    return full, _gauss_index(r.mask, r.released_pairs(sdoubstar))


def grestcholunconstscaled(
    sdoubstar, capomegaindx, scal: float = 1.0
) -> tuple[NDArray, NDArray]:
    """Full radial vector and its Jacobian w.r.t. the active parameters.

    Port of GAUSS ``grestcholunconstscaled``.

    Returns
    -------
    newsdoubstar : ndarray (K*(K-1)/2,)
    gnewsdoubstar : ndarray (numact, K*(K-1)/2)
        ``d newsdoubstar[j] / d sdoubstar[i]``.
    """
    r = CorrRestriction(capomegaindx, param="radial", scal=scal, name="capomegaindx")
    return r.full_theta(sdoubstar)


def grestcholunconstcorscaled(
    capomega, capomegaindx, scal: float = 1.0
) -> tuple[NDArray, NDArray]:
    """Gradient of a restricted correlation matrix w.r.t. its active parameters.

    Port of GAUSS ``grestcholunconstcorscaled``: the active radial parameters
    are read off ``capomega`` and the gradient equals GAUSS's composition
    ``gnewsdoubstar @ gnewcholparmcorscaled(capomega)`` (computed here by the
    forward-mode recursion, which gives the same matrix).

    Parameters
    ----------
    capomega : array-like (K, K)
        Restricted correlation matrix.
    capomegaindx : array-like (K, K)
        Restriction matrix.
    scal : float
        Radial scaling.

    Returns
    -------
    newsdoubstar : ndarray (K*(K-1)/2,)
        Full radial vector compatible with the restrictions.
    grad : ndarray (numact, K*(K-1)/2)
        ``grad[i, j] = d corr_offdiag[j] / d sdoubstar_active[i]`` (off-diagonal
        correlations in ``vecndup`` order).
    """
    r = CorrRestriction(capomegaindx, param="radial", scal=scal, name="capomegaindx")
    capomega = np.asarray(capomega, dtype=np.float64)
    theta_act = r.theta_from_corr(capomega)
    full, _ = r.full_theta(theta_act)
    _corr, jac = r.corr_jac(theta_act)
    return full, jac[:, offdiag_columns(r.K)]


def offdiag_columns(K: int) -> list[int]:
    """Columns of the strict upper triangle within the upper-incl.-diagonal
    (row-based) layout of :meth:`CorrRestriction.corr_jac`, ``vecndup`` order."""
    iu = np.triu_indices(K)
    return [c for c, (i, j) in enumerate(zip(*iu)) if i != j]
