"""``correst`` in the mixed MNL / MDCEV / MNP / MORP models.

GAUSS ``correst`` fixes correlations at exactly zero through the restricted
Cholesky (``restcholconst``); the restricted pairs carry no parameter.

* MNL / MDCEV: the random-coefficient correlation matrix (``k x k``).
* MNP: the joint random-coefficient + differenced-kernel matrix
  (``k + nc - 1``), or its kernel block as a shorthand.
* MORP: the joint random-coefficient + ordinal matrix, or its ordinal block.

Restricted pairs combine with the held pairs of ``randdiag`` / ``iid`` /
``copula=False`` (radial parameter held at zero).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from pybhatlib.matgradient import CorrRestriction
from pybhatlib.mixed._reparam import (
    compact_reported_corr,
    joint_corr_from_radial,
    joint_corr_from_reported,
    released_corr_pairs,
)
from pybhatlib.mixed._spec import MixingSpec
from pybhatlib.models.mdcev_mixed._mdcev_mixed_ate import _prime_model_at_theta
from pybhatlib.models.mdcev_mixed._mdcev_mixed_control import MDCEVMixedControl
from pybhatlib.models.mdcev_mixed._mdcev_mixed_model import MDCEVMixedModel
from pybhatlib.models.mnl_mixed._mnl_mixed_ate import (
    mnl_mixed_ate,
    mnl_mixed_ate_from_params,
)
from pybhatlib.models.mnl_mixed._mnl_mixed_control import MNLMixedControl
from pybhatlib.models.mnl_mixed._mnl_mixed_model import MNLMixedModel
from pybhatlib.models.mnp_mixed._mnp_mixed_ate import mnp_mixed_ate_from_params
from pybhatlib.models.mnp_mixed._mnp_mixed_control import MNPMixedControl
from pybhatlib.models.mnp_mixed._mnp_mixed_model import MNPMixedModel
from pybhatlib.models.morp_mixed._morp_mixed_ate import (
    morp_mixed_ate,
    morp_mixed_ate_from_params,
)
from pybhatlib.models.morp_mixed._morp_mixed_control import MORPMixedControl
from pybhatlib.models.morp_mixed._morp_mixed_model import MORPMixedModel
from pybhatlib.vecup._panel import PanelIndex

VARS = ("X", "Z", "W")
# 3 x 3 restriction of the pair (1, 2): not on the first row, so the restricted
# Cholesky solves a nonzero partial correlation.
R3 = np.array([[1, 1, 1], [0, 1, 0], [0, 0, 1]])
SCEN = {"s": {"x0": 1.0}}


def _choice_df(n_alts, n=50, seed=1):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame()
    u = np.zeros((n, n_alts))
    for j in range(n_alts):
        for v in "xzw":
            df[f"{v}{j}"] = rng.standard_normal(n)
        u[:, j] = 0.7 * df[f"x{j}"] + 0.3 * df[f"z{j}"] - 0.4 * df[f"w{j}"]
    ch = (u + rng.standard_normal((n, n_alts))).argmax(1)
    for j in range(n_alts):
        df[f"c{j}"] = (ch == j).astype(int)
    return df


def _choice_spec(n_alts):
    alts = [f"c{j}" for j in range(n_alts)]
    spec = {v: {a: f"{v.lower()}{j}" for j, a in enumerate(alts)} for v in VARS}
    return alts, spec


def _assemble(model):
    spec, layout = model._build_spec_layout()
    est = model._build_estimator(spec, layout, PanelIndex.from_ids(model.person_ids))
    return spec, layout, est


def _fd_check(est, theta, cols, h=1e-5, rel=1e-4, abs_=1e-5):
    _, score = est.simulated_loglik(theta, want_grad=True)
    g = score.sum(0)
    for j in cols:
        e = np.zeros_like(theta)
        e[j] = h
        fd = (est.simulated_loglik(theta + e, want_grad=False)[0].sum()
              - est.simulated_loglik(theta - e, want_grad=False)[0].sum()) / (2 * h)
        assert g[j] == pytest.approx(fd, rel=rel, abs=abs_), j


def _offdiag(n):
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


# ---------------------------------------------------------------------------
# spec
# ---------------------------------------------------------------------------


def _spec(**kw):
    names = ["a", "b", "c", "d"]
    return MixingSpec.from_var_names(names, **kw)


def test_spec_rc_correst_removes_restricted_pair():
    spec = _spec(normvar=("a", "b", "c"), correst=R3)
    assert spec.restricted_corr_pairs == ((1, 2),)
    assert spec.rcor_pairs == ((0, 1), (0, 2))
    assert spec.active_corr_pairs == ((0, 1), (0, 2))
    assert spec.corr_block_pairs(2) == ((0, 1), (0, 2))
    assert spec.corr_block_pairs(3) == tuple(_offdiag(3))
    # a symmetric matrix is equivalent; all ones restricts nothing
    assert _spec(normvar=("a", "b", "c"),
                 correst=np.maximum(R3, R3.T)).restricted_corr_pairs == ((1, 2),)
    assert _spec(normvar=("a", "b", "c"),
                 correst=np.ones((3, 3))).restricted_corr_pairs == ()


def test_spec_joint_and_kernel_shorthand_agree():
    kernel = np.array([[1, 1, 1], [0, 1, 0], [0, 0, 1]])  # kernel pair (1, 2)
    joint = np.triu(np.ones((5, 5)))
    joint[3, 4] = 0
    a = _spec(normvar=("a", "b"), kernel_dim=3, copula=True, correst=kernel)
    b = _spec(normvar=("a", "b"), kernel_dim=3, copula=True, correst=joint)
    assert a.restricted_corr_pairs == b.restricted_corr_pairs == ((3, 4),)
    # the joint form also reaches rc and rc <-> kernel pairs
    joint[0, 1] = joint[1, 2] = 0
    c = _spec(normvar=("a", "b"), kernel_dim=3, copula=True, correst=joint)
    assert c.restricted_corr_pairs == ((0, 1), (1, 2), (3, 4))
    assert len(c.rcor_pairs) == 10 - 3
    m = _spec(normvar=("a",), nord=2, n_categories=[3, 3], correst=np.eye(2))
    assert m.restricted_corr_pairs == ((1, 2),)


def test_spec_validation():
    with pytest.raises(ValueError, match=r"shape \(3, 3\)"):
        _spec(normvar=("a", "b", "c"), correst=np.eye(2))
    with pytest.raises(ValueError, match=r"\(5, 5\) or \(3, 3\)"):
        _spec(normvar=("a", "b"), kernel_dim=3, correst=np.eye(4))
    with pytest.raises(ValueError, match="iid"):
        _spec(normvar=("a",), kernel_dim=3, iid=True, correst=np.eye(3))
    with pytest.raises(ValueError, match="lower triangle"):
        _spec(normvar=("a", "b"), correst=np.array([[1, 0], [1, 1]]))
    # iid restricts nothing but kernel pairs: rc / cross pairs remain allowed
    joint = np.triu(np.ones((4, 4)))
    joint[0, 2] = 0
    spec = _spec(normvar=("a",), kernel_dim=3, iid=True, copula=True, correst=joint)
    assert spec.restricted_corr_pairs == ((0, 2),)


def test_reported_rebuild_reproduces_restricted_cholesky():
    rng = np.random.default_rng(0)
    restricted = ((1, 3), (2, 4))
    active = [p for p in _offdiag(5) if p not in restricted and p != (0, 4)]
    theta = rng.uniform(-0.8, 0.8, len(active))
    omega = joint_corr_from_radial(theta, active, 5, restricted_pairs=restricted)
    for i, j in restricted:
        assert omega[i, j] == 0.0
    assert np.linalg.eigvalsh(omega).min() > 0
    # (0, 4) is held: radial 0 -> zero Cholesky entry, implied correlation
    U = np.linalg.cholesky(omega).T
    assert U[0, 4] == pytest.approx(0.0, abs=1e-12)
    full = _offdiag(5)
    rebuilt = joint_corr_from_reported(
        [omega[p] for p in full], full, 5,
        active_pairs=active, restricted_pairs=restricted,
    )
    np.testing.assert_allclose(rebuilt, omega, atol=1e-12)


def test_released_restriction_is_reported():
    spec = _spec(normvar=("a", "b", "c"), correst=R3)
    z = 2.0 * np.arctanh(0.95)            # corr(0,1) = corr(0,2) = 0.95
    assert released_corr_pairs(np.array([z, z]), spec) == [(1, 2)]
    assert released_corr_pairs(np.array([0.3, -0.2]), spec) == []


# ---------------------------------------------------------------------------
# MNL
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def mnl_case():
    alts, spec_dict = _choice_spec(3)
    df = _choice_df(3)
    ctrl = MNLMixedControl(n_rep=10, verbose=0, normvar=list(VARS), correst=R3)
    model = MNLMixedModel(df, alts, spec=spec_dict, control=ctrl)
    return df, alts, spec_dict, ctrl, model


def test_mnl_correst_layout_and_gradient(mnl_case):
    *_, model = mnl_case
    spec, layout, est = _assemble(model)
    assert layout.n_rcor == 2
    # the restricted pair has no slot (the normal coefficients' lambdas are
    # fixed: n_free_params excludes them)
    assert est.n_free_params == layout.n_theta - spec.numlam
    names = model._optimizer_param_names(spec, layout)
    assert [n for n in names if n.startswith("corr_theta")] == [
        "corr_theta[X,Z]", "corr_theta[X,W]",
    ]
    theta = np.random.default_rng(2).normal(0, 0.4, layout.n_theta)
    rc = est.space.unpack(theta, spec)
    assert rc.omegastar[1, 2] == 0.0
    ref = CorrRestriction(R3, param="radial").corr(theta[layout.slices()["rcor"]])
    np.testing.assert_allclose(rc.omegastar, ref, atol=1e-14)
    _fd_check(est, theta, range(layout.n_theta))


def test_mnl_correst_reporting_round_trip(mnl_case):
    df, alts, spec_dict, ctrl, model = mnl_case
    spec, layout, est = _assemble(model)
    theta = np.random.default_rng(4).normal(0, 0.5, layout.n_theta)
    rep = model._to_reporting(theta, spec, layout, est.space)
    names = model._param_names(spec)
    assert rep.size == len(names) == layout.n_theta + 1
    assert rep[names.index("corr[Z,W]")] == 0.0
    fit = mnl_mixed_ate(model, theta, scenarios=SCEN)
    direct = mnl_mixed_ate_from_params(rep, data=df, spec=spec_dict,
                                       alternatives=alts, control=ctrl,
                                       scenarios=SCEN)
    np.testing.assert_allclose(direct.predicted_shares, fit.predicted_shares,
                               atol=1e-10)
    bad = rep.copy()
    bad[names.index("corr[Z,W]")] = 0.1
    with pytest.raises(ValueError, match="correst fixes at 0"):
        compact_reported_corr(bad, spec, layout)


def test_mnl_correst_fit_reports_fixed_zero(mnl_case):
    df, alts, spec_dict, _, _ = mnl_case
    ctrl = MNLMixedControl(n_rep=5, verbose=0, normvar=list(VARS), correst=R3,
                           maxiter=3)
    res = MNLMixedModel(df, alts, spec=spec_dict, control=ctrl).fit()
    k = res.param_names.index("corr[Z,W]")
    assert res.params[k] == 0.0 and res.se[k] == 0.0
    assert res.random_coef_corr_matrix[1, 2] == 0.0
    # one fewer than the unrestricted model; 3 fixed (non-YJ) lambdas
    assert res.n_free_params == len(res.params) - 1 - 3


def test_mnl_correst_shape_checked_at_construction(mnl_case):
    df, alts, spec_dict, _, _ = mnl_case
    with pytest.raises(ValueError, match="shape"):
        MNLMixedModel(df, alts, spec=spec_dict, control=MNLMixedControl(
            verbose=0, normvar=["X", "Z"], correst=R3))


# ---------------------------------------------------------------------------
# MDCEV
# ---------------------------------------------------------------------------


def _mdcev_model(control):
    rng = np.random.default_rng(7)
    nc, n = 4, 20
    df = pd.DataFrame()
    cons = np.zeros((n, nc))
    cons[:, 0] = rng.uniform(1.0, 4.0, n)
    for q in range(n):
        picks = rng.choice(np.arange(1, nc), size=rng.integers(1, nc), replace=False)
        cons[q, picks] = rng.uniform(0.5, 3.0, picks.size)
    for k in range(nc):
        df[f"q{k}"] = cons[:, k]
        df[f"p{k}"] = 1.0 if k == 0 else rng.uniform(0.8, 1.5)
    nvar = 3
    utility = np.empty((nc, nvar), dtype=object)
    for k in range(nc):
        for v in range(nvar):
            df[f"x{k}_{v}"] = 0.5 * rng.standard_normal(n)
            utility[k, v] = f"x{k}_{v}"
    gamma = np.empty((nc, 2), dtype=object)
    for k in range(nc):
        gamma[k, 0] = "sero"
        df[f"g{k}"] = rng.uniform(0.3, 1.2, n) if k > 0 else 0.0
        gamma[k, 1] = f"g{k}"
    df["sero"] = 0.0
    return MDCEVMixedModel(
        df, alternatives=[f"q{k}" for k in range(nc)],
        price=[f"p{k}" for k in range(nc)], utility_spec=utility,
        gamma_spec=gamma, param_names=["b0", "b1", "b2"],
        gamma_names=["g0", "g1"], control=control,
    )


def test_mdcev_correst_gradient_and_reporting():
    ctrl = MDCEVMixedControl(normvar=("b0", "b1", "b2"), correst=R3, n_rep=8,
                             verbose=0)
    model = _mdcev_model(ctrl)
    spec, layout = model._build_spec_layout()
    est = model.build_estimator(spec, layout)
    assert layout.n_rcor == 2
    theta = np.random.default_rng(3).normal(0, 0.3, layout.n_theta)
    assert est.space.unpack(theta, spec).omegastar[1, 2] == 0.0
    _fd_check(est, theta, range(layout.n_theta))

    rep = model._to_reporting(theta, spec, layout, est.space)
    names = model._param_names(spec)
    assert len(names) == rep.size == layout.n_theta + 1
    assert rep[names.index("corr[b1,b2]")] == 0.0
    # reported params drive the same engine state as the estimation params
    _prime_model_at_theta(model, rep)
    ll_rep, _ = model._fitted_est.simulated_loglik(model._fitted_theta,
                                                   want_grad=False)
    ll_est, _ = est.simulated_loglik(theta, want_grad=False)
    np.testing.assert_allclose(ll_rep, ll_est, rtol=1e-10)


def test_mdcev_correst_fit_smoke():
    ctrl = MDCEVMixedControl(normvar=("b0", "b1", "b2"), correst=R3, n_rep=5,
                             verbose=0, maxiter=2)
    res = _mdcev_model(ctrl).fit()
    k = res.param_names.index("corr[b1,b2]")
    assert res.params[k] == 0.0 and res.se[k] == 0.0


# ---------------------------------------------------------------------------
# MNP: joint rc + differenced-kernel matrix
# ---------------------------------------------------------------------------


def _mnp(n_alts, correst, **kw):
    alts, spec_dict = _choice_spec(n_alts)
    df = _choice_df(n_alts, n=30)
    ctrl = MNPMixedControl(n_rep=4, verbose=0, correst=correst, **kw)
    return df, alts, spec_dict, ctrl, MNPMixedModel(df, alts, spec=spec_dict,
                                                    control=ctrl)


def _joint(n, *pairs):
    m = np.ones((n, n))
    for i, j in pairs:
        m[i, j] = 0
    return np.triu(m)


# nrndtot = k + nc - 1. Joint indices: rc 0..k-1, then kernel errors.
MNP_CASES = [
    # copula: restrict an rc pair, an rc <-> kernel pair and a kernel pair
    dict(n_alts=3, rc=VARS, kw=dict(copula=True), pairs=[(1, 2), (0, 4), (3, 4)]),
    # copula off: rc and kernel restrictions (rc <-> kernel pairs are held)
    dict(n_alts=4, rc=VARS[:2], kw=dict(), pairs=[(0, 1), (3, 4)]),
    dict(n_alts=4, rc=VARS[:1], kw=dict(), pairs=[(2, 3)]),
    # copula off + iid: rc pairs only, the engine's rc-only score path
    dict(n_alts=3, rc=VARS, kw=dict(iid=True), pairs=[(1, 2)]),
    # copula + iid: rc / cross pairs
    dict(n_alts=3, rc=VARS[:2], kw=dict(copula=True, iid=True),
         pairs=[(0, 3), (1, 2)]),
    # randdiag + copula: cross / kernel pairs
    dict(n_alts=4, rc=VARS[:2], kw=dict(copula=True, randdiag=True),
         pairs=[(1, 3), (3, 4)]),
]


@pytest.mark.parametrize("case", MNP_CASES, ids=lambda c: str(c["kw"] or "default"))
def test_mnp_correst_gradient_matches_fd(case):
    n = len(case["rc"]) + case["n_alts"] - 1
    *_, model = _mnp(case["n_alts"], _joint(n, *case["pairs"]),
                     normvar=list(case["rc"]), **case["kw"])
    spec, layout, est = _assemble(model)
    assert set(case["pairs"]) == set(spec.restricted_corr_pairs)
    assert layout.n_rcor == len(spec.active_corr_pairs)
    assert not set(spec.active_corr_pairs) & set(case["pairs"])
    theta = np.random.default_rng(11).normal(0, 0.4, layout.n_theta)
    kst = est.kernel.prepare(theta, layout)
    for i, j in case["pairs"]:
        assert kst.omegastar[i, j] == 0.0
    assert np.linalg.eigvalsh(kst.omegastar).min() > 0
    k = spec.nrndcoef
    if not spec.randdiag:
        np.testing.assert_allclose(est.space.unpack(theta, spec).omegastar,
                                   kst.omegastar[:k, :k], atol=1e-12)
    _fd_check(est, theta, range(layout.n_theta), rel=1e-3, abs_=1e-4)


def test_mnp_kernel_shorthand_matches_joint():
    kernel = np.triu(np.ones((3, 3)))
    kernel[1, 2] = 0
    *_, a = _mnp(4, kernel, normvar=["X"])
    *_, b = _mnp(4, _joint(4, (2, 3)), normvar=["X"])
    sa, la, ea = _assemble(a)
    sb, lb, eb = _assemble(b)
    assert sa.restricted_corr_pairs == sb.restricted_corr_pairs == ((2, 3),)
    theta = np.random.default_rng(1).normal(0, 0.4, la.n_theta)
    np.testing.assert_allclose(ea.simulated_loglik(theta, want_grad=False)[0],
                               eb.simulated_loglik(theta, want_grad=False)[0])


@pytest.mark.parametrize("kw", [dict(copula=True), dict(copula=True, iid=True),
                                dict()])
def test_mnp_correst_ate_from_params_matches_fit_path(kw):
    pairs = [(0, 3)] if kw.get("iid") else [(0, 3), (2, 3)]
    df, alts, spec_dict, ctrl, model = _mnp(3, _joint(4, *pairs),
                                            normvar=["X", "Z"], **kw)
    spec, layout, est = _assemble(model)
    theta = np.random.default_rng(5).normal(0, 0.6, layout.n_theta)
    model._theta_hat, model._est = theta, est
    fit = model.ate(scenarios=SCEN)
    rep = model._to_reporting(theta, spec, layout, est.space)
    names = model._param_names(spec, layout)
    for i, j in pairs:
        joint = ["X", "Z", "ker[c1-c0]", "ker[c2-c0]"]
        assert rep[names.index(f"corr[{joint[i]},{joint[j]}]")] == 0.0
    direct = mnp_mixed_ate_from_params(rep, data=df, alternatives=alts,
                                       spec=spec_dict, scenarios=SCEN,
                                       control=ctrl)
    np.testing.assert_allclose(direct.predicted_shares, fit.predicted_shares,
                               atol=1e-10)


def test_mnp_correst_fit_smoke():
    *_, model = _mnp(3, _joint(4, (0, 3)), normvar=["X", "Z"], copula=True,
                     maxiter=2)
    res = model.fit()
    k = res.param_names.index("corr[X,ker[c2-c0]]")
    assert res.params[k] == 0.0 and res.se[k] == 0.0


# ---------------------------------------------------------------------------
# MORP: joint rc + ordinal matrix
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ordinal_df():
    rng = np.random.default_rng(0)
    n = 100
    x1, x2 = rng.standard_normal(n), rng.standard_normal(n)
    lin = 0.7 * x1 - 0.4 * x2
    return pd.DataFrame({
        "x1": x1, "x2": x2,
        "y1": np.digitize(lin + rng.standard_normal(n), [-0.5, 0.5]),
        "y2": np.digitize(lin + rng.standard_normal(n), [-0.3, 0.7]),
    })


def _morp(df, **kw):
    ctrl = MORPMixedControl(n_rep=8, verbose=0, **kw)
    spec = {"x1": {"y1": "x1", "y2": "x1"}, "x2": {"y1": "x2", "y2": "x2"}}
    return ctrl, spec, MORPMixedModel(df, ["y1", "y2"], spec, [3, 3], control=ctrl)


def test_morp_joint_correst_restricts_rc_ordinal_pair(ordinal_df):
    # nrndtot = 2 rc + 2 ordinal; restrict (x2, ord2)
    joint = _joint(4, (1, 3))
    _, _, model = _morp(ordinal_df, normvar=("x1", "x2"), copula=True,
                        correst=joint)
    spec, layout, est = _assemble(model)
    assert spec.restricted_corr_pairs == ((1, 3),)
    assert layout.n_rcor == 5
    theta = np.random.default_rng(2).normal(0, 0.3, layout.n_theta)
    theta[layout.slices()["thresh"]] = 0.3
    assert est.kernel.prepare(theta, layout).omegastar[1, 3] == 0.0
    sl = layout.slices()
    _fd_check(est, theta, range(sl["beta"].start, layout.n_theta),
              rel=1e-3, abs_=1e-4)


def test_morp_joint_correst_ate_from_params_round_trip(ordinal_df):
    ctrl, spec_dict, model = _morp(
        ordinal_df, normvar=("x1", "x2"), copula=True, correst=_joint(4, (1, 3), (2, 3)),
        want_covariance=False, maxiter=1,
    )
    model.fit()
    fit = morp_mixed_ate(model, scenarios={"s": {"x1": 1.0}})
    direct = morp_mixed_ate_from_params(
        model.results_.params, data=ordinal_df, dep_vars=["y1", "y2"],
        spec=spec_dict, n_categories=[3, 3], control=ctrl,
        scenarios={"s": {"x1": 1.0}},
    )
    for a, b in zip(direct.predicted_probs, fit.predicted_probs):
        np.testing.assert_allclose(a, b, atol=1e-8)


def test_morp_iid_rejects_ordinal_restriction(ordinal_df):
    with pytest.raises(ValueError, match="iid"):
        _morp(ordinal_df, iid=True, correst=np.eye(2))
    # an rc <-> ordinal restriction is fine with iid
    _, _, model = _morp(ordinal_df, normvar=("x1",), copula=True, iid=True,
                        correst=_joint(3, (0, 2)))
    spec, _ = model._build_spec_layout()
    assert spec.restricted_corr_pairs == ((0, 2),)


def test_released_restriction_warns_at_fit(mnl_case):
    df, alts, spec_dict, _, _ = mnl_case
    z = 2.0 * np.arctanh(0.95)
    ctrl = MNLMixedControl(n_rep=3, verbose=0, normvar=list(VARS), correst=R3,
                           maxiter=0, want_covariance=False)
    model = MNLMixedModel(df, alts, spec=spec_dict, control=ctrl)
    spec, layout = model._build_spec_layout()
    start = np.zeros(layout.n_theta)
    start[layout.slices()["rcor"]] = [z, z]
    ctrl.startb = start
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit()
    assert any("correst" in str(w.message) and "(Z, W)" in str(w.message)
               for w in caught)
