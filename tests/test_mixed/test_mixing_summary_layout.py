"""MNLMixed random-coefficient summary offsets match the reporting vector.

The reporting vector is ``[beta | corr | sd | lam]`` with the correlation and
lambda blocks always present (fixed entries for ``randdiag`` / non-YJ
coefficients), independent of the smaller estimation-space ``ParamLayout``.
"""

from __future__ import annotations

import numpy as np
import pytest

from pybhatlib.models.mnl_mixed._mnl_mixed_control import MNLMixedControl
from pybhatlib.models.mnl_mixed._mnl_mixed_model import MNLMixedModel
from tests.test_mixed.test_mnl_mixed_facade import (  # noqa: F401
    _ALTS,
    _SPEC,
    synthetic_mnl_data,
)


@pytest.mark.parametrize("randdiag", [True, False])
def test_rc_summary_matches_reporting_vector(synthetic_mnl_data, randdiag):
    ctrl = MNLMixedControl(
        normvar=("X1",), yjvar=("X2",), randdiag=randdiag,
        varneg=("X1",), want_covariance=not randdiag,
        n_rep=4, verbose=0, maxiter=5, tol=1e-6,
    )
    model = MNLMixedModel(synthetic_mnl_data, _ALTS, spec=_SPEC, control=ctrl)
    res = model.fit()
    names, p = res.param_names, res.params

    np.testing.assert_allclose(
        res.random_coef_scales, [p[names.index("sd[X1]")], p[names.index("sd[X2]")]]
    )
    np.testing.assert_allclose(
        res.random_coef_shapes, [p[names.index("lam[X1]")], p[names.index("lam[X2]")]]
    )
    assert res.random_coef_shapes[0] == pytest.approx(1.0)  # normal: fixed
    rho = p[names.index("corr[X1,X2]")]
    if randdiag:
        assert rho == 0.0
    np.testing.assert_allclose(res.random_coef_corr_matrix[0, 1], rho)

    spec, layout = model._build_spec_layout()
    optimizer_names = model._optimizer_param_names(spec, layout)
    reported = dict(zip(names, res.gradient_reported))
    optimizer = dict(zip(optimizer_names, res.gradient))
    assert reported["X1"] * p[names.index("X1")] == pytest.approx(optimizer["X1"])
    assert reported["lam[X1]"] == pytest.approx(0.0, abs=1e-12)
    if randdiag:
        assert reported["corr[X1,X2]"] == pytest.approx(0.0, abs=1e-12)
    table = res.summary().split("Random-coefficient locations", 1)[0]
    rows = {fields[0]: fields[-1] for line in table.splitlines() if (fields := line.split())}
    for name in ("X1", "corr[X1,X2]", "sd[X1]", "sd[X2]"):
        if name.startswith("sd["):
            theta_name = name.replace("sd[", "scale_theta[")
            assert reported[name] * p[names.index(name)] == pytest.approx(optimizer[theta_name])
        assert rows[name] == f"{reported[name]:.4f}"
