"""Option combinations (copula x iid / randdiag) in the mixed models: analytic
correlation scores match finite differences, and ATEs from reported params
match the fit path."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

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

ALTS = ["c0", "c1", "c2"]
SPEC = {
    "X": {a: f"x{j}" for j, a in enumerate(ALTS)},
    "Z": {a: f"z{j}" for j, a in enumerate(ALTS)},
}
SCEN = {"s": {"x0": 1.0}}


@pytest.fixture(scope="module")
def choice_df():
    rng = np.random.default_rng(1)
    n = 60
    df = pd.DataFrame({f"x{j}": rng.standard_normal(n) for j in range(3)})
    for j in range(3):
        df[f"z{j}"] = rng.standard_normal(n)
    u = np.stack([0.7 * df[f"x{j}"] + 0.3 * df[f"z{j}"] for j in range(3)], 1)
    ch = (u + rng.standard_normal((n, 3))).argmax(1)
    for j in range(3):
        df[f"c{j}"] = (ch == j).astype(int)
    return df


@pytest.fixture(scope="module")
def ordinal_df():
    rng = np.random.default_rng(0)
    n = 120
    x1, x2 = rng.standard_normal(n), rng.standard_normal(n)
    lin = 0.7 * x1 - 0.4 * x2
    return pd.DataFrame({
        "x1": x1, "x2": x2,
        "y1": np.digitize(lin + rng.standard_normal(n), [-0.5, 0.5]),
        "y2": np.digitize(lin + rng.standard_normal(n), [-0.3, 0.7]),
    })


def _assemble(model):
    spec, layout = model._build_spec_layout()
    est = model._build_estimator(spec, layout, PanelIndex.from_ids(model.person_ids))
    return spec, layout, est


def _fd_check(est, theta, cols, h=1e-5):
    _, score = est.simulated_loglik(theta, want_grad=True)
    g = score.sum(0)
    for j in cols:
        e = np.zeros_like(theta)
        e[j] = h
        fd = (est.simulated_loglik(theta + e, want_grad=False)[0].sum()
              - est.simulated_loglik(theta - e, want_grad=False)[0].sum()) / (2 * h)
        assert g[j] == pytest.approx(fd, rel=1e-3, abs=1e-4), j


@pytest.mark.parametrize("kw", [
    dict(normvar=["X"], copula=True, iid=True),
    dict(normvar=["X", "Z"], copula=True, randdiag=True),
])
def test_mnp_reduced_copula_rcor_score_matches_fd(choice_df, kw):
    model = MNPMixedModel(choice_df, ALTS, spec=SPEC,
                          control=MNPMixedControl(n_rep=15, verbose=0, **kw))
    _, layout, est = _assemble(model)
    theta = np.random.default_rng(3).normal(0, 0.3, layout.n_theta)
    rc = layout.slices()["rcor"]
    _fd_check(est, theta, range(rc.start, rc.stop))


@pytest.mark.parametrize("kw", [
    dict(normvar=["X"]),
    dict(normvar=["X"], copula=True),
    dict(normvar=["X"], copula=True, iid=True),
    dict(normvar=["X", "Z"], copula=True),
])
def test_mnp_ate_from_params_matches_fit_path(choice_df, kw):
    ctrl = MNPMixedControl(n_rep=15, verbose=0, **kw)
    model = MNPMixedModel(choice_df, ALTS, spec=SPEC, control=ctrl)
    spec, layout, est = _assemble(model)
    theta = np.random.default_rng(5).normal(0, 0.6, layout.n_theta)
    model._theta_hat, model._est = theta, est
    fit = model.ate(scenarios=SCEN)
    rep = model._to_reporting(theta, spec, layout, est.space)
    direct = mnp_mixed_ate_from_params(rep, data=choice_df, alternatives=ALTS,
                                       spec=SPEC, scenarios=SCEN, control=ctrl)
    np.testing.assert_allclose(direct.predicted_shares, fit.predicted_shares,
                               atol=1e-10)


def test_mnl_randdiag_ate_from_params_drops_fixed_corr(choice_df):
    ctrl = MNLMixedControl(n_rep=15, verbose=0, normvar=["X", "Z"], randdiag=True)
    model = MNLMixedModel(choice_df, ALTS, spec=SPEC, control=ctrl)
    spec, layout, est = _assemble(model)
    theta = np.random.default_rng(5).normal(0, 0.5, layout.n_theta)
    rep = model._to_reporting(theta, spec, layout, est.space)
    assert rep.size == layout.n_theta + 1  # fixed corr[X,Z] is reported
    fit = mnl_mixed_ate(model, theta, scenarios=SCEN)
    direct = mnl_mixed_ate_from_params(rep, data=choice_df, spec=SPEC,
                                       alternatives=ALTS, control=ctrl,
                                       scenarios=SCEN)
    np.testing.assert_allclose(direct.predicted_shares, fit.predicted_shares,
                               atol=1e-10)
    with pytest.raises(ValueError, match="length"):
        mnl_mixed_ate_from_params(rep[:-2], data=choice_df, spec=SPEC,
                                  alternatives=ALTS, control=ctrl, scenarios=SCEN)


@pytest.mark.parametrize("copula", [False, True])
def test_morp_randdiag_keeps_ordinal_correlation(ordinal_df, copula):
    ctrl = MORPMixedControl(normvar=("x1", "x2"), n_rep=5, verbose=0,
                            want_covariance=False, maxiter=1,
                            randdiag=True, copula=copula)
    model = MORPMixedModel(ordinal_df, ["y1", "y2"],
                           {"x1": {"y1": "x1", "y2": "x1"},
                            "x2": {"y1": "x2", "y2": "x2"}}, [3, 3], control=ctrl)
    spec, layout, est = _assemble(model)
    full = [(i, j) for i in range(spec.nrndtot) for j in range(i + 1, spec.nrndtot)]
    assert layout.n_rcor == len(full)
    assert (2, 3) in spec.active_corr_pairs        # ord1 <-> ord2
    assert (0, 1) not in spec.active_corr_pairs    # rc pair fixed by randdiag
    theta = np.random.default_rng(3).normal(0, 0.3, layout.n_theta)
    rc = layout.slices()["rcor"]
    active = [rc.start + p for p, pair in enumerate(full) if pair in spec.active_corr_pairs]
    for p, pair in enumerate(full):
        if pair not in spec.active_corr_pairs:
            theta[rc.start + p] = 0.0
    _fd_check(est, theta, active)


def test_mnp_iid_fits(choice_df):
    ctrl = MNPMixedControl(n_rep=5, verbose=0, normvar=["X"], iid=True,
                           maxiter=2, want_covariance=False)
    model = MNPMixedModel(choice_df, ALTS, spec=SPEC, control=ctrl)
    res = model.fit()
    assert len(res.params) == len(res.param_names)


def test_mnp_copula_iid_reports_implied_kernel_correlation(choice_df):
    ctrl = MNPMixedControl(n_rep=15, verbose=0, normvar=["X"], copula=True, iid=True)
    model = MNPMixedModel(choice_df, ALTS, spec=SPEC, control=ctrl)
    spec, layout, est = _assemble(model)
    theta = np.zeros(layout.n_theta)
    theta[layout.slices()["rcor"]] = np.log(9.0)     # active rc<->kernel pairs
    rep = model._to_reporting(theta, spec, layout, est.space)
    corr = rep[spec.n_beta:spec.n_beta + 3]          # (rc,k1) (rc,k2) (k1,k2)
    np.testing.assert_allclose(corr, [0.8, 0.8, 0.64], atol=1e-12)


MORP_SPEC = {"x1": {"y1": "x1", "y2": "x1"}, "x2": {"y1": "x2", "y2": "x2"}}


@pytest.mark.parametrize("kw", [
    dict(normvar=("x1", "x2")),
    dict(normvar=("x1", "x2"), randdiag=True),
])
def test_morp_ate_from_params_two_random_coefs(ordinal_df, kw):
    ctrl = MORPMixedControl(n_rep=6, verbose=0, **kw)
    model = MORPMixedModel(ordinal_df, ["y1", "y2"], MORP_SPEC, [3, 3], control=ctrl)
    spec, layout, est = _assemble(model)
    theta = np.random.default_rng(5).normal(0, 0.4, layout.n_theta)
    rc = layout.slices()["rcor"]
    theta[[rc.start + i for i in est._inactive_rcor]] = 0.0
    model._fit_ctx = SimpleNamespace(theta=theta, spec=spec, layout=layout,
                                     panel=PanelIndex.from_ids(model.person_ids),
                                     est=est)
    fit = morp_mixed_ate(model, scenarios={"s": {"x1": 1.0}})
    rep = model._to_reporting(theta, spec, layout, est.space)
    direct = morp_mixed_ate_from_params(
        rep, data=ordinal_df, dep_vars=["y1", "y2"], spec=MORP_SPEC,
        n_categories=[3, 3], control=ctrl, scenarios={"s": {"x1": 1.0}})
    for a, b in zip(fit.predicted_probs, direct.predicted_probs):
        np.testing.assert_allclose(b, a, atol=1e-10)


def test_morp_n_free_params_excludes_masked_slots(ordinal_df):
    ctrl = MORPMixedControl(normvar=("x1", "x2"), n_rep=5, verbose=0, randdiag=True)
    model = MORPMixedModel(ordinal_df, ["y1", "y2"], MORP_SPEC, [3, 3], control=ctrl)
    _, layout, est = _assemble(model)
    # 4 thresholds + 2 means + 1 ordinal correlation + 2 scales
    assert layout.n_theta == 16
    assert est.n_free_params == 9
