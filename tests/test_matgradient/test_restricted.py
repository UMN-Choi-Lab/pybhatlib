"""Tests for the GAUSS restricted correlation Cholesky (``correst``).

Covers :mod:`pybhatlib.matgradient._restricted`:

* ``validate_correst`` -- shape / entries / diagonal / triangle conventions and
  the ``iid`` / ``heteronly`` combination errors;
* :class:`CorrRestriction` -- reduces exactly to the unrestricted radial
  (``newcholparmscaled``) and spherical (``theta_to_corr``) maps when nothing
  is restricted; restricted entries are exactly zero and the matrix stays
  positive definite; analytic Jacobians match central finite differences;
* parity with a verbatim port of GAUSS ``restcholconst`` (``matgradient.src``)
  and with GAUSS's gradient composition
  ``gnewsdoubstar @ gnewcholparmcorscaled``;
* the GAUSS clip-and-release behaviour when a restriction is infeasible.
"""

from __future__ import annotations

import numpy as np
import pytest

from pybhatlib.matgradient import (
    CorrRestriction,
    grestcholunconstcorscaled,
    grestcholunconstscaled,
    restcholunconstscaled,
    restcorindx,
    validate_correst,
)
from pybhatlib.matgradient._radial import gnewcholparmcorscaled, newcholparmscaled
from pybhatlib.matgradient._restricted import (
    _check_combination,
    correst_restriction,
    offdiag_columns,
)
from pybhatlib.matgradient._spherical import grad_corr_theta, theta_to_corr


def _upper(C):
    return C[np.triu_indices(C.shape[0])]


def _fd_jac(f, x, eps=1e-6):
    base = f(x)
    J = np.zeros((x.size, base.size))
    for i in range(x.size):
        xp = x.copy()
        xm = x.copy()
        xp[i] += eps
        xm[i] -= eps
        J[i] = (f(xp) - f(xm)) / (2 * eps)
    return J


def _random_mask(rng, K, p_free=0.6):
    m = np.triu(rng.random((K, K)) < p_free).astype(float)
    np.fill_diagonal(m, 1.0)
    return m


def _gauss_restcholconst(sstar, capomegaindx):
    """Verbatim port of GAUSS ``restcholconst`` (``matgradient.src``).

    ``sstar`` holds the active ``z`` values (``tanh(theta / 2)``); returns the
    full ``z`` vector (``vecndup`` order) with the restricted entries solved so
    the corresponding correlations are zero, clipped to +-0.98 if infeasible.
    """
    capomegaindx = np.asarray(capomegaindx, float)
    ks = capomegaindx.shape[0]
    ivec = np.array([capomegaindx[a, b] for a in range(ks) for b in range(a + 1, ks)])
    actindx = np.flatnonzero(ivec == 1)
    ks1 = ivec.size
    sstar1 = np.zeros(ks1)
    sstar1[actindx] = sstar
    indx1 = np.r_[0, np.arange(ks - 1, 0, -1)]
    indx2 = np.cumsum(indx1)
    sstar2 = np.zeros(ks1)
    sstar2[0:ks - 1] = sstar1[0:ks - 1]
    Scos = np.zeros((ks, ks))
    Ssin = np.ones((ks, ks))
    Ssin2 = Ssin.copy()
    Ssin[0, 1:ks] = np.sqrt(1 - sstar1[0:ks - 1] ** 2)
    Scos2 = np.zeros((ks, ks))
    Scos[0, 1:ks] = sstar1[0:ks - 1]
    for i in range(2, ks):
        r = i - 1
        Scos1 = np.outer(Scos[r - 1, :], Scos[r - 1, :])
        Scos2 = Scos1 * Ssin2 + Scos2
        Ssin1 = np.outer(Ssin[r - 1, :], Ssin[r - 1, :])
        Ssin2 = Ssin2 * Ssin1
        sstartemp = -(Scos2[r, r + 1:ks] / Ssin2[r, r + 1:ks])
        tempindx = ivec[indx2[i - 1]:indx2[i]]
        sstartemp = (
            (sstartemp < 0) * (sstartemp <= -1) * (-0.98)
            + (sstartemp >= 0) * (sstartemp > 1) * 0.98
            + (np.abs(sstartemp) < 1) * sstartemp
        )
        sstar2[indx2[i - 1]:indx2[i]] = (
            sstartemp * (tempindx == 0)
            + sstar1[indx2[i - 1]:indx2[i]] * (tempindx == 1)
        )
        Snew = sstar2[indx2[i - 1]:indx2[i]]
        Scos[r, r + 1:ks] = Snew
        Ssin[r, r + 1:ks] = np.sqrt(1 - Snew ** 2)
    return sstar2


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------


class TestValidateCorrest:
    def test_upper_triangular_and_symmetric_agree(self):
        upper = np.array([[1, 1, 0], [0, 1, 1], [0, 0, 1]])
        sym = upper + np.triu(upper, 1).T
        np.testing.assert_array_equal(validate_correst(upper), validate_correst(sym))
        mask = validate_correst(upper)
        assert mask.dtype == bool
        assert not mask[0, 2] and not mask[2, 0]

    def test_bool_input(self):
        mask = validate_correst(np.eye(3, dtype=bool))
        assert mask.sum() == 3

    @pytest.mark.parametrize(
        "correst, match",
        [
            (np.ones((2, 3)), "square"),
            (np.array([[1, 2], [0, 1]]), "0 and 1"),
            (np.array([[0, 1], [1, 1]]), "diagonal"),
            (np.array([[1, 0, 1], [0, 1, 1], [0, 1, 1]]), "lower triangle"),
            (np.array([[1, 0], [1, 1]]), "lower triangle"),
        ],
    )
    def test_invalid(self, correst, match):
        with pytest.raises(ValueError, match=match):
            validate_correst(correst)

    def test_dimension(self):
        with pytest.raises(ValueError, match="3"):
            validate_correst(np.eye(2), 3)

    @pytest.mark.parametrize("flag", ["iid", "heteronly"])
    def test_combination_errors(self, flag):
        with pytest.raises(ValueError, match=flag):
            _check_combination(np.eye(3), **{flag: True})

    def test_no_restriction_returns_none(self):
        assert correst_restriction(None, 3, param="radial") is None
        assert correst_restriction(np.ones((3, 3)), 3, param="radial") is None

    def test_restcorindx(self):
        m = np.array([[1, 1, 0], [0, 1, 1], [0, 0, 1]])
        numact, act, inact = restcorindx(m)
        assert numact == 2
        np.testing.assert_array_equal(act, [0, 2])
        np.testing.assert_array_equal(inact, [1])


# ---------------------------------------------------------------------------
# CorrRestriction
# ---------------------------------------------------------------------------


class TestCorrRestriction:
    @pytest.mark.parametrize("K", [2, 3, 4, 5])
    @pytest.mark.parametrize("scal", [1.0, 0.7])
    def test_all_free_equals_radial(self, K, scal):
        rng = np.random.default_rng(K)
        th = rng.normal(size=K * (K - 1) // 2)
        r = CorrRestriction(np.ones((K, K)), param="radial", scal=scal)
        L = newcholparmscaled(th, scal)
        C, J = r.corr_jac(th)
        np.testing.assert_allclose(C, L.T @ L, atol=1e-14)
        g1, _ = gnewcholparmcorscaled(L.T @ L, scal)
        np.testing.assert_allclose(J[:, offdiag_columns(K)], g1, atol=1e-10)

    @pytest.mark.parametrize("K", [2, 3, 4, 5])
    def test_all_free_equals_spherical(self, K):
        rng = np.random.default_rng(10 + K)
        th = rng.normal(size=K * (K - 1) // 2)
        r = CorrRestriction(np.ones((K, K)), param="spherical")
        C, J = r.corr_jac(th)
        np.testing.assert_allclose(C, theta_to_corr(th, K), atol=1e-14)
        J0 = grad_corr_theta(th, K)
        diag_cols = [c for c, (i, j) in enumerate(zip(*np.triu_indices(K))) if i == j]
        J0[:, diag_cols] = 0.0
        np.testing.assert_allclose(J, J0, atol=1e-10)

    @pytest.mark.parametrize("param", ["radial", "spherical", "tanh"])
    @pytest.mark.parametrize("K", [3, 4, 5, 6])
    def test_restricted_zero_pd_and_jacobian(self, param, K):
        rng = np.random.default_rng(100 * K + len(param))
        for _ in range(10):
            m = _random_mask(rng, K)
            r = CorrRestriction(m, param=param, scal=1.3)
            assert r.n_free == int(np.triu(m, 1).sum())
            th = rng.normal(scale=0.6, size=r.n_free)
            C, J = r.corr_jac(th)
            released = r.released_pairs(th)
            for a, b in r.restricted_pairs:
                if (a, b) not in released:
                    assert C[a, b] == 0.0 and C[b, a] == 0.0
            if param != "tanh":
                assert np.linalg.eigvalsh(C).min() > 0.0
            if not released:
                Jfd = _fd_jac(lambda t: _upper(r.corr(t)), th)
                np.testing.assert_allclose(J, Jfd, atol=1e-7)

    @pytest.mark.parametrize("param", ["radial", "spherical"])
    def test_full_theta_and_inverse(self, param):
        rng = np.random.default_rng(7)
        K = 5
        for _ in range(10):
            m = _random_mask(rng, K)
            r = CorrRestriction(m, param=param, scal=1.3)
            th = rng.normal(scale=0.6, size=r.n_free)
            if r.released_pairs(th):
                continue
            C = r.corr(th)
            full, Jf = r.full_theta(th)
            if param == "radial":
                Lf = newcholparmscaled(full, 1.3)
                Cf = Lf.T @ Lf
            else:
                Cf = theta_to_corr(full, K)
            np.testing.assert_allclose(Cf, C, atol=1e-12)
            Jf_fd = _fd_jac(lambda t: r.full_theta(t)[0], th)
            np.testing.assert_allclose(Jf, Jf_fd, atol=1e-6)
            np.testing.assert_allclose(r.theta_from_corr(C), th, atol=1e-8)

    def test_released_restriction_is_clipped(self):
        # r12, r13 near 1 make r23 = 0 infeasible -> GAUSS clips to 0.98.
        m = np.array([[1, 1, 1], [0, 1, 0], [0, 0, 1]], float)
        r = CorrRestriction(m, param="radial")
        th = np.array([5.0, 5.0])
        assert r.released_pairs(th) == [(1, 2)]
        C, J = r.corr_jac(th)
        assert C[1, 2] != 0.0
        assert np.linalg.eigvalsh(C).min() > 0.0
        J_fd = _fd_jac(lambda t: _upper(r.corr(t)), th)
        np.testing.assert_allclose(J, J_fd, atol=1e-6)
        _, idx = restcholunconstscaled(th, m)
        assert idx[1, 2] == 1  # released restriction is reported as active


# ---------------------------------------------------------------------------
# GAUSS parity
# ---------------------------------------------------------------------------


class TestGaussParity:
    @pytest.mark.parametrize("K", [3, 4, 5, 6, 7])
    def test_restcholconst_port(self, K):
        rng = np.random.default_rng(K)
        n_checked = 0
        for _ in range(30):
            m = _random_mask(rng, K)
            r = CorrRestriction(m, param="radial")
            th = rng.normal(scale=0.8, size=r.n_free)
            if r.released_pairs(th):
                continue
            full, _ = restcholunconstscaled(th, m, 1.0)
            z_gauss = _gauss_restcholconst(np.tanh(th / 2), m)
            np.testing.assert_allclose(np.tanh(full / 2), z_gauss, atol=1e-13)
            n_checked += 1
        assert n_checked > 0

    @pytest.mark.parametrize("K", [3, 4, 5])
    def test_gradient_composition(self, K):
        """grestcholunconstcorscaled == gnewsdoubstar @ gnewcholparmcorscaled."""
        rng = np.random.default_rng(20 + K)
        m = _random_mask(rng, K)
        m[0, -1] = 0.0  # at least one restriction
        r = CorrRestriction(m, param="radial", scal=0.9)
        th = rng.normal(scale=0.5, size=r.n_free)
        C = r.corr(th)
        full, g = grestcholunconstcorscaled(C, m, 0.9)
        full2, gnewsdoubstar = grestcholunconstscaled(th, m, 0.9)
        np.testing.assert_allclose(full, full2, atol=1e-10)
        L = newcholparmscaled(full, 0.9)
        g1, _ = gnewcholparmcorscaled(L.T @ L, 0.9)
        np.testing.assert_allclose(g, gnewsdoubstar @ g1, atol=1e-8)
