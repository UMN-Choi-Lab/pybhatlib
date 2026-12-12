"""``correst`` correlation restrictions in plain MORP and MNP.

GAUSS ``correst`` fixes selected correlations at exactly zero through the
restricted Cholesky (``restcholconst``); only the remaining correlations are
parameters. For each model this checks that

* the parameter count drops by the number of restricted pairs;
* the restricted correlations are exactly zero (and the matrix stays PD);
* the log-likelihood changes relative to the unrestricted model;
* the analytic gradient matches central finite differences on the restricted
  parameter vector;
* invalid ``correst`` values raise.

The restricted Cholesky itself is checked against a verbatim port of GAUSS
``restcholconst`` in ``tests/test_matgradient/test_restricted.py``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from pybhatlib.models.mnp import MNPControl, MNPModel, MNPResults
from pybhatlib.models.mnp._mnp_grad_analytic import mnp_analytic_gradient
from pybhatlib.models.mnp._mnp_loglik import (
    _build_lambda,
    _param_to_unpar,
    _unpack_params,
    count_params,
    mnp_loglik,
    mnp_loglik_unpar,
)
from pybhatlib.models.morp import MORPControl, MORPModel
from pybhatlib.models.morp._morp_loglik import (
    _unpack_morp_params,
    count_morp_params,
    morp_loglik,
)
from pybhatlib.models.morp._morp_report import _corr_block_start

# (0, 2) restricted; GAUSS upper-triangular convention.
CORREST3 = np.array([[1, 1, 0], [0, 1, 1], [0, 0, 1]])
# (1, 3) and (2, 3) restricted; symmetric convention.
CORREST4 = np.array([[1, 1, 1, 1], [1, 1, 1, 0], [1, 1, 1, 0], [1, 0, 0, 1]])


def _n_restricted(correst):
    return int(np.sum(np.triu(np.asarray(correst) == 0, 1)))


def _fd(f, theta, cols, eps=1e-6):
    g = np.zeros(len(cols))
    for c, j in enumerate(cols):
        e = np.zeros_like(theta)
        e[j] = eps
        g[c] = (f(theta + e) - f(theta - e)) / (2 * eps)
    return g


# ---------------------------------------------------------------------------
# MORP
# ---------------------------------------------------------------------------

MORP_DEP = ["y1", "y2", "y3"]
MORP_SPEC = {
    "x1": {"y1": "x1", "y2": "x1", "y3": "x1"},
    "x2": {"y1": "x2", "y2": "x2", "y3": "x2"},
}
MORP_NCAT = [3, 3, 3]


def _morp_data(n=250, seed=11):
    rng = np.random.default_rng(seed)
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    corr = np.array([[1.0, 0.5, 0.4], [0.5, 1.0, 0.3], [0.4, 0.3, 1.0]])
    eps = rng.standard_normal((n, 3)) @ np.linalg.cholesky(corr).T
    lin = 0.6 * x1 - 0.4 * x2
    ys = {f"y{d + 1}": np.digitize(lin + eps[:, d], [-0.4, 0.6]) for d in range(3)}
    return pd.DataFrame({"x1": x1, "x2": x2, **ys})


def _morp_synth(n=40, n_dims=3, n_beta=2, seed=5):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, n_dims, n_beta))
    y = rng.integers(0, 3, size=(n, n_dims))
    return X, y


@pytest.mark.parametrize("spherical", [True, False])
@pytest.mark.parametrize("correst", [CORREST3, CORREST4], ids=["K3", "K4"])
def test_morp_param_count_drops(correst, spherical):
    K = correst.shape[0]
    full = count_morp_params(2, K, [3] * K, MORPControl(iid=False, spherical=spherical))
    restricted = count_morp_params(
        2, K, [3] * K, MORPControl(iid=False, spherical=spherical, correst=correst)
    )
    assert full - restricted == _n_restricted(correst)


@pytest.mark.parametrize(
    "correst, spherical",
    [(CORREST3, True), (CORREST4, True), (CORREST3, False)],
    # The direct tanh path (spherical=False) at K=4 has a pre-existing
    # analytic-gradient overflow that is unrelated to correst.
    ids=["K3-spherical", "K4-spherical", "K3-tanh"],
)
def test_morp_restricted_sigma_and_gradient(correst, spherical):
    K = correst.shape[0]
    ncat = [3] * K
    ctrl = MORPControl(iid=False, spherical=spherical, correst=correst)
    X, y = _morp_synth(n_dims=K)
    n_theta = count_morp_params(2, K, ncat, ctrl)
    rng = np.random.default_rng(K)
    theta = np.zeros(n_theta)
    theta[:2] = [0.4, -0.3]
    c0 = _corr_block_start(theta, 2, K, ncat, ctrl)
    theta[2:c0] = 0.1  # thresholds and scales
    for d in range(K):
        theta[2 + 2 * d] = -0.5  # first cut point of each dimension
    theta[c0:] = rng.uniform(-0.5, 0.5, n_theta - c0)

    _, _, sigma = _unpack_morp_params(theta, 2, K, ncat, ctrl)
    mask = (correst + correst.T) > 0
    assert np.all(sigma[~mask] == 0.0)
    assert np.linalg.eigvalsh(sigma).min() > 0.0

    def f(t):
        return morp_loglik(t, X, y, K, ncat, 2, ctrl)

    _, grad = morp_loglik(theta, X, y, K, ncat, 2, ctrl, return_gradient=True)
    # Betas and the restricted correlation block (threshold slots carry a
    # pre-existing OVUS finite-difference kink unrelated to correst).
    cols = [0, 1, *range(c0, n_theta)]
    np.testing.assert_allclose(grad[cols], _fd(f, theta, cols), rtol=1e-5, atol=1e-6)


def test_morp_validation():
    with pytest.raises(ValueError, match="iid"):
        MORPControl(iid=True, correst=np.eye(3))
    with pytest.raises(ValueError, match="heteronly"):
        MORPControl(iid=False, heteronly=True, correst=np.eye(3))
    with pytest.raises(ValueError, match="diagonal"):
        MORPControl(iid=False, correst=np.zeros((3, 3)))
    with pytest.raises(ValueError, match="lower triangle"):
        MORPControl(iid=False, correst=np.array([[1, 0, 1], [0, 1, 1], [0, 1, 1]]))
    with pytest.raises(ValueError, match="shape"):
        count_morp_params(2, 3, MORP_NCAT, MORPControl(iid=False, correst=np.eye(2)))


def test_morp_fit_imposes_restriction():
    data = _morp_data()
    full = MORPModel(data, MORP_DEP, MORP_SPEC, MORP_NCAT,
                     MORPControl(iid=False, verbose=0, maxiter=200))
    restr = MORPModel(data, MORP_DEP, MORP_SPEC, MORP_NCAT,
                      MORPControl(iid=False, verbose=0, maxiter=200, correst=CORREST3))
    assert full.n_params - restr.n_params == 1
    names = restr._build_param_names()
    assert "corr_y1_y3" not in names and "corr_y1_y2" in names
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res_full = full.fit()
        res_restr = restr.fit()
    assert res_restr.correlation_matrix[0, 2] == 0.0
    assert res_restr.correlation_matrix[2, 0] == 0.0
    assert abs(res_full.correlation_matrix[0, 2]) > 1e-3
    assert res_full.loglik > res_restr.loglik  # nested: restriction costs fit
    assert np.all(np.isfinite(res_restr.se))


# ---------------------------------------------------------------------------
# MNP
# ---------------------------------------------------------------------------


def _mnp_synth(N, I, n_vars, seed):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((N, I, n_vars))
    b = rng.standard_normal(n_vars) * 0.5
    y = (X @ b + rng.standard_normal((N, I))).argmax(axis=1)
    return X, y, np.ones((N, I))


@pytest.mark.parametrize(
    "I, correst", [(4, CORREST3), (5, CORREST4)], ids=["I4", "I5"]
)
def test_mnp_restricted_kernel_and_gradient(I, correst):
    n_vars = 3
    X, y, avail = _mnp_synth(60, I, n_vars, seed=I)
    ctrl = MNPControl(iid=False, method="me", correst=correst)
    n_full = count_params(n_vars, I, MNPControl(iid=False, method="me"))
    n_restr = count_params(n_vars, I, ctrl)
    assert n_full - n_restr == _n_restricted(correst)

    theta = np.random.default_rng(1).standard_normal(n_restr) * 0.4
    params = _unpack_params(theta, n_vars, I, ctrl, None)
    lam = _build_lambda(params["lambda_params"], I, ctrl)
    mask = (correst + correst.T) > 0
    assert np.all(lam[~mask] == 0.0)
    assert np.linalg.eigvalsh(lam).min() > 0.0

    nll, grad = mnp_analytic_gradient(theta, X, y, avail, I, n_vars, ctrl)

    def f(t):
        return mnp_loglik(t, X, y, avail, I, n_vars, ctrl)

    assert nll == pytest.approx(f(theta), abs=1e-10)
    np.testing.assert_allclose(grad, _fd(f, theta, range(n_restr)), atol=1e-6)

    # unparameterized layout: same length, same likelihood
    theta_unpar = _param_to_unpar(theta, n_vars, I, ctrl, None)
    assert theta_unpar.size == n_restr
    assert mnp_loglik_unpar(theta_unpar, X, y, avail, I, n_vars, ctrl) == pytest.approx(
        nll, abs=1e-10
    )


def test_mnp_validation():
    with pytest.raises(ValueError, match="iid"):
        MNPControl(iid=True, correst=np.eye(2))
    with pytest.raises(ValueError, match="heteronly"):
        MNPControl(iid=False, heteronly=True, correst=np.eye(2))
    with pytest.raises(ValueError, match="diagonal"):
        MNPControl(iid=False, correst=np.zeros((2, 2)))
    with pytest.raises(ValueError, match="shape"):
        count_params(2, 3, MNPControl(iid=False, correst=np.eye(3)))


def test_mnp_from_estimates_round_trip():
    kernel = np.array([[1.0, 0.3, 0.0], [0.3, 1.5, 0.4], [0.0, 0.4, 2.0]])
    ctrl = MNPControl(iid=False, scaling="first", correst=CORREST3)
    res = MNPResults.from_estimates(np.array([0.5, -0.2]), kernel_cov=kernel,
                                    control=ctrl, n_alts=4)
    lam = _build_lambda(
        _unpack_params(res.params, 2, 4, ctrl, None)["lambda_params"], 4, ctrl
    )
    np.testing.assert_allclose(lam, kernel, atol=1e-10)


ALTS = ["Alt1_ch", "Alt2_ch", "Alt3_ch"]
MNP_SPEC = {
    "CON_SR": {"Alt1_ch": "sero", "Alt2_ch": "uno", "Alt3_ch": "sero"},
    "CON_TR": {"Alt1_ch": "sero", "Alt2_ch": "sero", "Alt3_ch": "uno"},
    "IVTT": {"Alt1_ch": "IVTT_DA", "Alt2_ch": "IVTT_SR", "Alt3_ch": "IVTT_TR"},
}


def test_mnp_travelmode_correst_changes_fit(travelmode_path):
    """Issue evidence: correst=np.eye(2) used to leave n_params and LL unchanged."""
    fits = {}
    for key, correst in [("full", None), ("eye", np.eye(2))]:
        model = MNPModel(
            data=travelmode_path, alternatives=ALTS, availability="none",
            spec=MNP_SPEC,
            control=MNPControl(iid=False, maxiter=200, verbose=0, seed=42,
                               correst=correst),
        )
        fits[key] = (model, model.fit())
    (m_full, r_full), (m_eye, r_eye) = fits["full"], fits["eye"]
    assert m_full.n_params - m_eye.n_params == 1
    assert not any(name.startswith("corr[") for name in r_eye.param_names)
    assert r_full.loglik != pytest.approx(r_eye.loglik, abs=1e-6)
    assert r_full.loglik > r_eye.loglik
    np.testing.assert_allclose(r_eye.lambda_hat[0, 1], 0.0, atol=1e-12)


def test_mnp_from_estimates_rejects_nonzero_restricted_entry():
    kernel = np.array([[1.0, 0.3, 0.2], [0.3, 1.5, 0.4], [0.2, 0.4, 2.0]])
    ctrl = MNPControl(iid=False, scaling="first", correst=CORREST3)
    with pytest.raises(ValueError, match="correst"):
        MNPResults.from_estimates(np.array([0.5, -0.2]), kernel_cov=kernel,
                                  control=ctrl, n_alts=4)


def test_morp_from_estimates_with_correst():
    from pybhatlib.models.morp import MORPResults

    corr = np.array([[1.0, 0.4, 0.0], [0.4, 1.0, 0.3], [0.0, 0.3, 1.0]])
    ctrl = MORPControl(iid=False, correst=CORREST3)
    thresholds = [np.array([-0.5, 0.5])] * 3
    res = MORPResults.from_estimates(
        np.array([0.6, -0.4]), thresholds, corr, dep_vars=MORP_DEP,
        n_categories=MORP_NCAT, control=ctrl,
    )
    assert "corr_y1_y3" not in res.param_names
    _, _, sigma = _unpack_morp_params(res.params, 2, 3, MORP_NCAT, res.control)
    np.testing.assert_allclose(sigma, corr, atol=1e-12)
    # IID (no correlation) drops the restriction instead of raising
    iid = MORPResults.from_estimates(
        np.array([0.6, -0.4]), thresholds, None, dep_vars=MORP_DEP,
        n_categories=MORP_NCAT, control=ctrl,
    )
    assert iid.control.iid
    bad = corr.copy()
    bad[0, 2] = bad[2, 0] = 0.2
    with pytest.raises(ValueError, match="correst"):
        MORPResults.from_estimates(
            np.array([0.6, -0.4]), thresholds, bad, dep_vars=MORP_DEP,
            n_categories=MORP_NCAT, control=ctrl,
        )
