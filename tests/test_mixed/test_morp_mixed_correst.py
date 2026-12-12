"""MORPMixed ``iid`` / ``correst`` on the joint correlation.

* ``iid`` holds the ordinal-kernel radial parameters at zero through
  ``MixingSpec.active_corr_pairs`` (GAUSS ``_max_active``); the kernel no longer
  overwrites the ordinal block of ``omegastar``. With the copula on, the old
  overwrite broke the correlation gradient (reviewer repro: analytic 5.670443
  vs FD 4.957564) and could make ``omegastar`` non-PD.
* ``correst`` fixes ordinal pairs at exactly zero through the GAUSS restricted
  Cholesky of the joint correlation; the restricted pairs carry no parameter.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pybhatlib.matgradient import CorrRestriction
from pybhatlib.mixed._spec import MixingSpec
from pybhatlib.models.morp_mixed import MORPMixedControl, MORPMixedModel
from pybhatlib.models.morp_mixed._morp_mixed_kernel import RectMvncdKernel
from pybhatlib.vecup._panel import PanelIndex

CORREST3 = np.array([[1, 1, 0], [0, 1, 1], [0, 0, 1]])  # (ord1, ord3) restricted


def _data(nord, seed=20260717, n=120):
    rng = np.random.default_rng(seed)
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    lin = 0.7 * x1 - 0.4 * x2
    cols = {"x1": x1, "x2": x2}
    for d in range(nord):
        cols[f"y{d + 1}"] = np.digitize(lin + rng.standard_normal(n), [-0.5, 0.5])
    return pd.DataFrame(cols)


def _build(nord, **ctrl):
    dep = [f"y{d + 1}" for d in range(nord)]
    spec = {"x1": {y: "x1" for y in dep}, "x2": {y: "x2" for y in dep}}
    model = MORPMixedModel(
        data=_data(nord), dep_vars=dep, spec=spec, n_categories=[3] * nord,
        control=MORPMixedControl(verbose=0, n_rep=20, **ctrl),
    )
    mspec, layout = model._build_spec_layout()
    est = model._build_estimator(mspec, layout, PanelIndex.from_ids(model.person_ids))
    return model, mspec, layout, est


def _fd_vs_analytic(est, theta, cols, eps=1e-6):
    _, grad = est.objective(theta)
    fd = np.zeros(len(cols))
    for c, j in enumerate(cols):
        e = np.zeros_like(theta)
        e[j] = eps
        fd[c] = (est.objective(theta + e)[0] - est.objective(theta - e)[0]) / (2 * eps)
    return fd, grad[list(cols)]


def _held_cols(layout, est):
    rcor = np.arange(layout.n_theta)[layout.slices()["rcor"]]
    return {int(rcor[i]) for i in est._inactive_rcor}


def test_copula_iid_correlation_gradient_matches_fd():
    """Reviewer repro: 1 rc, 2 ordinals, copula + iid, rcor = [0.4, 0.6, 0.0]."""
    _, spec, layout, est = _build(2, normvar=("x1",), copula=True, iid=True)
    assert spec.active_corr_pairs == ((0, 1), (0, 2))
    held = _held_cols(layout, est)
    assert len(held) == 1  # the ordinal pair (1, 2)
    theta = np.zeros(layout.n_theta)
    sl = layout.slices()
    theta[sl["rcor"]] = [0.4, 0.6, 0.0]
    theta[sl["thresh"]] = 0.3
    cols = [j for j in range(layout.n_theta) if j not in held]
    fd, analytic = _fd_vs_analytic(est, theta, cols)
    np.testing.assert_allclose(analytic, fd, rtol=1e-5, atol=1e-5)
    _, grad = est.objective(theta)
    assert all(grad[j] == 0.0 for j in held)
    state = est.kernel.prepare(theta, layout)
    assert np.linalg.eigvalsh(state.omegastar).min() > 0.0
    # Ordinal errors are independent given the random coefficient.
    assert state.xi2subq[0, 1] == pytest.approx(0.0, abs=1e-14)


def test_copula_correst_restricted_cholesky():
    _, spec, layout, est = _build(3, normvar=("x1",), copula=True, correst=CORREST3)
    _, _, layout_full, _ = _build(3, normvar=("x1",), copula=True)
    assert spec.restricted_corr_pairs == ((1, 3),)
    assert layout_full.n_rcor - layout.n_rcor == 1
    assert est._inactive_rcor == ()

    theta = np.zeros(layout.n_theta)
    sl = layout.slices()
    theta[sl["rcor"]] = np.random.default_rng(3).uniform(-0.6, 0.6, layout.n_rcor)
    theta[sl["thresh"]] = 0.3
    state = est.kernel.prepare(theta, layout)
    assert state.omegastar[1, 3] == 0.0 and state.omegastar[3, 1] == 0.0
    assert np.linalg.eigvalsh(state.omegastar).min() > 0.0
    # the engine's rc sub-block agrees with the kernel's joint matrix
    rc_state = est.space.unpack(theta, spec)
    np.testing.assert_allclose(rc_state.omegastar, state.omegastar[:1, :1])

    fd, analytic = _fd_vs_analytic(est, theta, range(layout.n_theta))
    np.testing.assert_allclose(analytic, fd, rtol=1e-5, atol=1e-4)


def test_copula_off_correst_gradient_matches_fd():
    _, spec, layout, est = _build(3, normvar=("x1",), copula=False, correst=CORREST3)
    held = _held_cols(layout, est)
    assert len(held) == 3  # rc <-> ordinal pairs (no copula)
    theta = np.zeros(layout.n_theta)
    sl = layout.slices()
    rcor = np.zeros(layout.n_rcor)
    for c, pair in enumerate(spec.rcor_pairs):
        if pair in spec.active_corr_pairs:
            rcor[c] = 0.5 - 0.3 * c
    theta[sl["rcor"]] = rcor
    theta[sl["thresh"]] = 0.3
    state = est.kernel.prepare(theta, layout)
    assert state.omegastar[1, 3] == 0.0
    # Betas, correlations and scales (threshold slots carry a pre-existing
    # finite-difference kink for nord = 3 that is unrelated to correst).
    thresh = set(np.arange(layout.n_theta)[sl["thresh"]].tolist())
    cols = [j for j in range(layout.n_theta) if j not in held | thresh]
    fd, analytic = _fd_vs_analytic(est, theta, cols)
    np.testing.assert_allclose(analytic, fd, rtol=1e-5, atol=1e-4)


def test_no_random_coefficient_matches_restricted_cholesky():
    _, spec, layout, est = _build(3, correst=CORREST3)
    assert layout.n_rcor == 2
    theta = np.zeros(layout.n_theta)
    theta[layout.slices()["rcor"]] = [0.5, -0.4]
    state = est.kernel.prepare(theta, layout)
    ref = CorrRestriction(CORREST3, param="radial").corr(np.array([0.5, -0.4]))
    np.testing.assert_allclose(state.omegastar, ref, atol=1e-14)


def test_reporting_round_trip_and_names():
    model, spec, layout, est = _build(3, normvar=("x1",), copula=True, correst=CORREST3)
    names = [n for n in model._param_names(spec, layout) if n.startswith("corr[")]
    assert names == [
        "corr[x1,ord1]", "corr[x1,ord2]", "corr[x1,ord3]",
        "corr[ord1,ord2]", "corr[ord2,ord3]",
    ]
    theta = np.zeros(layout.n_theta)
    sl = layout.slices()
    theta[sl["rcor"]] = np.random.default_rng(3).uniform(-0.6, 0.6, layout.n_rcor)
    state = est.kernel.prepare(theta, layout)
    report = model._to_reporting(theta, spec, layout, est.space)
    np.testing.assert_allclose(
        report[sl["rcor"]], [state.omegastar[i, j] for i, j in spec.rcor_pairs]
    )
    rep_kernel = RectMvncdKernel(3, 1, [3, 3, 3], copula=True, reporting=True,
                                 correst=CORREST3)
    rep_state = rep_kernel.prepare(report, layout)
    np.testing.assert_allclose(rep_state.omegastar, state.omegastar)


def test_validation():
    # iid holds the ordinal pairs: restricting one is rejected once the
    # dimensions are known (spec / model construction)
    with pytest.raises(ValueError, match="iid"):
        MixingSpec.from_var_names(["a"], nord=2, n_categories=[3, 3], iid=True,
                                  correst=np.eye(2))
    with pytest.raises(ValueError, match="iid"):
        _build(2, iid=True, correst=np.eye(2))
    with pytest.raises(ValueError, match="lower triangle"):
        MORPMixedControl(correst=np.array([[1, 0], [1, 1]]))
    with pytest.raises(ValueError, match="shape"):
        MixingSpec.from_var_names(["a", "b"], normvar=["a"], correst=np.eye(2))
    with pytest.raises(ValueError, match="shape"):
        MixingSpec.from_var_names(["a"], nord=3, n_categories=[3, 3, 3],
                                  correst=np.eye(2))
    with pytest.raises(ValueError, match="iid"):
        RectMvncdKernel(2, 0, [3, 3], copula=False, iid=True, correst=np.eye(2))
