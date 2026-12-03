"""Compatibility imports for :mod:`pybhatlib.models.morp_mixed`."""

from pybhatlib.models._mixed_compat import expose_legacy_package

expose_legacy_package(
    globals(), "morp_mixed", "MORPFlex", "MORPMixed",
    ("ate", "control", "forecast", "kernel", "model", "results"),
)
