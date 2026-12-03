"""Regression checks for the mixed-model import paths used before the rename."""

from importlib import import_module
import pickle

import pytest

import pybhatlib


@pytest.mark.parametrize(
    "old_module,new_module,old_class,new_class,forecast_names",
    [
        ("mixmnl", "mnl_mixed", "MixMNL", "MNLMixed", ("predict", "predict_choice")),
        ("mnpkercp", "mnp_mixed", "MNPKerCP", "MNPMixed",
         ("predict", "predict_choice", "forecast")),
        ("morp_flex", "morp_mixed", "MORPFlex", "MORPMixed",
         ("predict", "predict_category")),
    ],
)
def test_legacy_exports(old_module, new_module, old_class, new_class, forecast_names):
    old = import_module(f"pybhatlib.models.{old_module}")
    new = import_module(f"pybhatlib.models.{new_module}")

    for suffix in ("Model", "Control", "Results"):
        old_name, new_name = f"{old_class}{suffix}", f"{new_class}{suffix}"
        assert getattr(old, old_name) is getattr(new, new_name)
        assert getattr(pybhatlib, old_name) is getattr(new, new_name)
        assert old_name in old.__all__
        assert old_name in pybhatlib.__all__

    for suffix in ("ate", "ate_from_params", *forecast_names):
        old_name = f"{old_module}_{suffix}"
        assert getattr(old, old_name) is getattr(new, f"{new_module}_{suffix}")
        assert old_name in old.__all__


def test_legacy_private_imports():
    from pybhatlib.models.mixmnl._mixmnl_forecast import mixmnl_predict
    from pybhatlib.models.mnl_mixed import mnl_mixed_predict
    from pybhatlib.models.mnp_mixed import _mnp_mixed_diff
    from pybhatlib.models.mnpkercp import _mnpkercp_diff
    from pybhatlib.models.morp_flex._morp_flex_ate import MORPFlexATEResult
    from pybhatlib.models.morp_mixed import MORPMixedATEResult

    assert mixmnl_predict is mnl_mixed_predict
    assert _mnpkercp_diff.dm_matrix is _mnp_mixed_diff.dm_matrix
    assert MORPFlexATEResult is MORPMixedATEResult


@pytest.mark.parametrize(
    "old_module,old_class,expected",
    [
        ("mixmnl", "MixMNLControl", pybhatlib.MNLMixedControl),
        ("mnpkercp", "MNPKerCPControl", pybhatlib.MNPMixedControl),
        ("morp_flex", "MORPFlexControl", pybhatlib.MORPMixedControl),
    ],
)
def test_pickle_resolves_legacy_class(old_module, old_class, expected):
    # A protocol-0 GLOBAL references the original class by its defining module.
    module = f"pybhatlib.models.{old_module}._{old_module}_control"
    assert pickle.loads(f"c{module}\n{old_class}\n.".encode("ascii")) is expected
