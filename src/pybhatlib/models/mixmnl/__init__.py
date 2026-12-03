"""Compatibility imports for :mod:`pybhatlib.models.mnl_mixed`."""

from pybhatlib.models._mixed_compat import expose_legacy_package

expose_legacy_package(
    globals(), "mnl_mixed", "MixMNL", "MNLMixed",
    ("ate", "control", "forecast", "kernel", "model", "results"),
)
