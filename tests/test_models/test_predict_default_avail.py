"""``predict()`` on the training data must respect the fitted availability,
and the MNP GPU path must not ignore it."""

import numpy as np
import pandas as pd
import pytest

from pybhatlib.models.mnl import MNLControl, MNLModel
from pybhatlib.models.mnp import MNPControl, MNPModel

ALTS = ["c0", "c1", "c2"]
SPEC = {
    "C1": {"c0": "sero", "c1": "uno", "c2": "sero"},
    "C2": {"c0": "sero", "c1": "sero", "c2": "uno"},
    "X": {a: f"x{j}" for j, a in enumerate(ALTS)},
}


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n = 150
    df = pd.DataFrame({f"x{j}": rng.standard_normal(n) for j in range(3)})
    df["a0"] = df["a1"] = 1.0
    df["a2"] = (rng.random(n) > 0.4).astype(float)
    u = np.stack([df[f"x{j}"] for j in range(3)], 1) + rng.gumbel(size=(n, 3))
    u[df["a2"].to_numpy() == 0, 2] = -np.inf
    ch = u.argmax(1)
    for j in range(3):
        df[f"c{j}"] = (ch == j).astype(int)
    return df


@pytest.mark.parametrize("cls, ctrl", [
    (MNLModel, MNLControl(verbose=0)),
    (MNPModel, MNPControl(verbose=0, iid=True, maxiter=30)),
])
def test_predict_defaults_to_fitted_availability(data, cls, ctrl):
    model = cls(data, ALTS, availability=["a0", "a1", "a2"], spec=SPEC, control=ctrl)
    model.fit()
    p = model.predict()
    unavailable = data["a2"].to_numpy() == 0
    assert np.all(p[unavailable, 2] == 0.0)
    np.testing.assert_allclose(p, model.predict(avail_new=model.avail))
    assert np.all(model.predict_choice()[unavailable] != 2)


def test_mnp_gpu_falls_back_with_restricted_availability(data, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    ctrl = MNPControl(verbose=0, iid=True, maxiter=2, device="cuda",
                      want_covariance=False)
    model = MNPModel(data, ALTS, availability=["a0", "a1", "a2"], spec=SPEC,
                     control=ctrl)
    with pytest.warns(RuntimeWarning, match="restricted availability"):
        model.fit()
