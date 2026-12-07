"""Compatibility imports for :mod:`pybhatlib.models.mnp_mixed`."""

from pybhatlib.models._mixed_compat import expose_legacy_package

expose_legacy_package(
    globals(), "mnp_mixed", "MNPKerCP", "MNPMixed",
    ("ate", "control", "diff", "forecast", "kernel", "model", "results"),
)
