"""MNPMixed model results structure.

Harmonized results object for the mixed-panel MNP (MNPMixed) model.  Mirrors
:class:`~pybhatlib.models.mnl_mixed._mnl_mixed_results.MNLMixedResults`: canonical
estimation fields ``params`` (estimate vector), ``loglik`` (mean log-likelihood)
and ``n_iter`` (iteration count), with the deprecated per-model aliases
(``b`` / ``ll`` / ``n_iterations`` and the computed ``ll_total``) installed
through the shared shims in :mod:`pybhatlib.models._results_common`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pybhatlib.models._fit_diagnostics import FitMetricsMixin
import pandas as pd
from numpy.typing import NDArray
from scipy.special import ndtr  # noqa: F401 - kept for API symmetry with siblings

from pybhatlib.models._results_common import (
    MixingSummary,
    attach_deprecated_aliases,
    attach_ll_total_alias,
    legacy_init,
    mixing_summary_from_state,
)
from pybhatlib.models.mnp_mixed._mnp_mixed_control import MNPMixedControl


# Legacy construction kwargs -> canonical field names.
_MNP_MIXEDRESULTS_LEGACY_KWARGS: dict[str, str] = {
    "b": "params",
    "ll": "loglik",
    "n_iterations": "n_iter",
}


@dataclass(init=False)
class MNPMixedResults(FitMetricsMixin):
    """Results from MNPMixed (mixed-panel MNP) model estimation.

    Attributes
    ----------
    params : NDArray
        Optimised parameter vector in *reporting* space, shape (n_params,).
        Layout ``[beta | rcor | scal | kern | lam]`` (GAUSS ``b`` order for
        MNP_MIXED): fixed coefficients, then the joint random-coefficient +
        differenced-kernel correlation entries, the random-coefficient scale
        (std-dev) vector, the kernel-scale parameters, and the Yeo-Johnson
        ``lambda`` values in ``(0, 2)``.
    se : NDArray
        Standard errors aligned with ``params``.
    t_stat : NDArray
        t-statistics (params / se).
    p_value : NDArray
        Two-sided p-values.
    gradient : NDArray
        Final (summed) score vector at convergence, estimation space.
    gradient_reported : NDArray or None
        Final (summed) score in the same coordinates and order as ``params``.
        Used by the coefficient table when available.
    loglik : float
        Mean simulated log-likelihood (per individual).
    loglik_constants, loglik_zero : float
        Mean constants-only and uniform null log-likelihoods, normalized like
        ``loglik``. Full availability uses analytic empirical shares. With
        unavailable alternatives, LL(C) fits shared alternative constants via
        the basic IID MNP likelihood, respecting each choice set; no random
        mixing is retained. LL(0) is uniform over the available alternatives.
        Panel occasions are independent in these benchmarks.
    average_correct_probability : float
        Arithmetic mean fitted probability of the observed outcome (the joint
        category combination for ordinal models). In panels, average across
        occasions within each person, then across persons. It is not the
        exponential of the mean log-likelihood or a classification hit rate.
        These diagnostics are ``nan`` without fitting data.
    n_obs : int
        Number of observations.
    n_ind : int
        Number of individuals (panel persons).
    param_names : list[str]
        Parameter names, aligned with ``params``.
    corr_matrix : NDArray
        Correlation matrix of the parameter estimates.
    cov_matrix : NDArray
        Variance-covariance matrix of the parameter estimates.
    n_iter : int
        Number of optimizer iterations.
    convergence_time : float
        Wall-clock time in minutes to convergence.
    converged : bool
        Whether optimisation converged.
    return_code : int
        Optimizer return code (0 = normal convergence).
    control : MNPMixedControl or None
        Control structure used for estimation.
    data_path : str
        Path to the data file used.
    message : str | None
        Solver message from the optimizer.
    mixing_summary : MixingSummary | None
        Fitted random-coefficient and differenced-kernel distribution details.

    Notes
    -----
    Field renames (canonical name <- deprecated alias): ``params`` <- ``b``,
    ``loglik`` <- ``ll`` (mean log-likelihood), ``n_iter`` <- ``n_iterations``.
    Reading a legacy alias still works but emits a ``DeprecationWarning``.
    ``ll_total`` is no longer stored; reading it returns ``loglik * n_obs``.
    """

    params: NDArray
    se: NDArray
    t_stat: NDArray
    p_value: NDArray
    gradient: NDArray
    loglik: float
    n_obs: int
    n_ind: int
    param_names: list[str]
    corr_matrix: NDArray
    cov_matrix: NDArray
    n_iter: int
    convergence_time: float
    converged: bool
    return_code: int
    control: MNPMixedControl | None = None
    data_path: str = ""
    message: str | None = None
    gradient_reported: NDArray | None = None
    mixing_summary: MixingSummary | None = None

    # Independent null benchmarks; not restricted fits of the full kernel.
    loglik_constants: float = np.nan
    loglik_zero: float = np.nan
    n_free_params: int = -1
    n_constants_params: int = -1
    """Parameter count of the unmixed LL(C) baseline; -1 when unavailable."""
    average_correct_probability: float = np.nan

    def __init__(self, **kwargs: object) -> None:
        """Construct MNPMixedResults, accepting both canonical and legacy kwargs.

        Legacy kwargs (``b``, ``ll``, ``n_iterations``, ``ll_total``) are
        translated to their canonical counterparts and emit a
        ``DeprecationWarning``.  Unknown kwargs raise ``TypeError``.
        """
        legacy_init(
            self, kwargs, _MNP_MIXEDRESULTS_LEGACY_KWARGS, "MNPMixedResults"
        )

    @classmethod
    def from_estimates(
        cls,
        params: NDArray,
        *,
        param_names: list[str] | None = None,
        control: "MNPMixedControl | None" = None,
    ) -> "MNPMixedResults":
        """Construct a minimal ``MNPMixedResults`` from externally supplied params.

        Intended for post-estimation use (e.g. computing draw-integrated ATEs
        from GAUSS estimates) where a full fit object is not available.
        Inference fields (standard errors, test statistics, log-likelihood) are
        filled with ``nan`` and should not be interpreted.  Following the
        cross-model convention (:meth:`MNLResults.from_estimates` /
        :meth:`MNPResults.from_estimates`), the supplied estimates are treated as
        a converged solution: ``converged=True`` and ``return_code=0``.

        Parameters
        ----------
        params : ndarray, shape (n_params,)
            Reporting-space parameter vector in the GAUSS ``b`` layout
            ``[beta | rcor | scal | kern | lam]``.
            ``kern`` contains natural scales for differenced errors 2..I-1,
            under ``control.scaling``. The first scale is implicit: 1 for
            ``first`` or sqrt(1-sum(kern**2)) for ``sumsq``. These are reporting
            values, not the log-scale/logit coordinates used by ``startb``.
        param_names : list[str] or None
            Names for each element of *params*.  Defaults to
            ``["b1", "b2", ...]`` when not provided.
        control : MNPMixedControl or None
            Control structure to carry through (defaults to
            ``MNPMixedControl()``).

        Returns
        -------
        MNPMixedResults
        """
        params = np.asarray(params, dtype=np.float64).ravel()
        n = len(params)

        names = (
            param_names
            if param_names is not None
            else [f"b{i + 1}" for i in range(n)]
        )

        nan_vec = np.full(n, np.nan)
        nan_mat = np.full((n, n), np.nan)

        return cls(
            params=params,
            se=nan_vec.copy(),
            t_stat=nan_vec.copy(),
            p_value=nan_vec.copy(),
            gradient=nan_vec.copy(),
            loglik=float("nan"),
            n_obs=0,
            n_ind=0,
            param_names=list(names),
            corr_matrix=nan_mat.copy(),
            cov_matrix=nan_mat.copy(),
            n_iter=0,
            convergence_time=float("nan"),
            converged=True,
            return_code=0,
            control=control if control is not None else MNPMixedControl(),
        )

    def summary(self) -> str:
        """Print formatted estimation results.

        Returns
        -------
        text : str
            Formatted summary string.
        """
        lines = []
        sep = "=" * 70

        lines.append(sep)
        lines.append("  pybhatlib MNPMixed Estimation Results")
        lines.append(sep)
        lines.append("")

        rc_msg = (
            "normal convergence"
            if self.return_code == 0
            else f"code {self.return_code}"
        )
        lines.append(f"  return code = {self.return_code:>5d}")
        lines.append(f"  {rc_msg}")
        lines.append("")
        lines.append(f"  Mean log-likelihood    {self.loglik:>14.6f}")
        for label, value in (
            ("Mean LL(C)", self.loglik_constants),
            ("Mean LL(0)", self.loglik_zero),
            ("APCP", self.average_correct_probability),
        ):
            formatted = f"{value:>14.6f}" if not np.isnan(value) else f"{'N/A':>14s}"
            lines.append(f"  {label:<23s}{formatted}")
        lines.extend(self.rho2_summary_lines())
        lines.append(f"  Number of cases        {self.n_obs:>14d}")
        lines.append(f"  Number of individuals  {self.n_ind:>14d}")
        lines.append("")

        name_width = max(
            16,
            max((len(name) for name in self.param_names), default=16) + 1,
        )
        header = (
            f"  {'Parameters':<{name_width}s} {'Estimates':>10s} {'Std. err.':>10s}"
            f" {'Est./s.e.':>10s} {'Prob.':>10s} {'Gradient':>10s}"
        )
        lines.append(header)
        lines.append("  " + "-" * (len(header) - 2))

        reported_gradient = self.gradient_reported
        for i, name in enumerate(self.param_names):
            est = self.params[i] if i < len(self.params) else 0.0
            se = self.se[i] if i < len(self.se) else 0.0
            t = self.t_stat[i] if i < len(self.t_stat) else 0.0
            p = self.p_value[i] if i < len(self.p_value) else 0.0
            g = reported_gradient[i] if reported_gradient is not None else 0.0
            lines.append(
                f"  {name:<{name_width}s} {est:>10.4f} {se:>10.4f}"
                f" {t:>10.3f} {p:>10.4f} {g:>10.4f}"
            )

        mixing = self.mixing_summary
        if mixing is not None and mixing.names:
            width = max(20, max(map(len, mixing.names)))

            def append_moments(title: str, start: int, stop: int) -> None:
                lines.extend([
                    "", f"  {title}",
                    f"  {'Coefficient':<{width}s} {'Location':>12s}"
                    f" {'Scale':>12s} {'Shape':>12s}",
                    "  " + "-" * (width + 39),
                ])
                for i in range(start, stop):
                    lines.append(
                        f"  {mixing.names[i]:<{width}s} {mixing.means[i]:>12.5f}"
                        f" {mixing.scales[i]:>12.5f} {mixing.shapes[i]:>12.5f}"
                    )

            if mixing.n_random:
                append_moments(
                    "Random-coefficient locations, scales, and shapes",
                    0, mixing.n_random,
                )
            has_kernel = mixing.n_random < len(mixing.names)
            if has_kernel:
                normalization = (
                    "sum of squared differenced scales fixed to 1.000"
                    if getattr(self.control, "scaling", "sumsq") == "sumsq"
                    else "first differenced scale fixed to 1.000"
                )
                lines.extend([
                    "", f"  Kernel-error scales (differenced; {normalization})",
                    f"  {'Coefficient':<{width}s} {'Scale':>12s} {'Shape':>12s}",
                    "  " + "-" * (width + 26),
                ])
                for i in range(mixing.n_random, len(mixing.names)):
                    lines.append(
                        f"  {mixing.names[i]:<{width}s}"
                        f" {mixing.scales[i]:>12.5f} {mixing.shapes[i]:>12.5f}"
                    )

            def append_matrix(title: str, matrix: NDArray) -> None:
                col_width = max(11, max(map(len, mixing.names)))
                lines.extend([
                    "", f"  {title}",
                    f"  {'':<{width}s} "
                    + " ".join(f"{name:>{col_width}s}" for name in mixing.names),
                ])
                for name, row in zip(mixing.names, matrix):
                    values = [
                        f"{value:>{col_width}.4f}" if np.isfinite(value)
                        else f"{'--':>{col_width}s}"
                        for value in row
                    ]
                    lines.append(f"  {name:<{width}s} " + " ".join(values))

            subject = (
                "Joint random-coefficient / kernel-error (differenced)" if has_kernel and mixing.n_random
                else "Kernel-error (differenced)" if has_kernel else "Random-coefficient"
            )
            append_matrix(f"{subject} correlation matrix", mixing.corr_matrix)
            append_matrix(f"{subject} implied covariance matrix", mixing.cov_matrix)


        lines.extend(["", "  Correlation matrix of the parameters"])
        for row in self.corr_matrix[:len(self.param_names), :len(self.param_names)]:
            lines.append("  " + " ".join(f"{value:>7.3f}" for value in row))

        lines.append("")
        lines.append(f"  Number of iterations   {self.n_iter:>10d}")
        lines.append(f"  Minutes to convergence {self.convergence_time:>10.5f}")
        if self.message is not None:
            lines.append(f"  Optimizer message: {self.message}")
        lines.append(sep)

        text = "\n".join(lines)
        print(text)
        return text

    def to_dataframe(self) -> pd.DataFrame:
        """Convert the coefficient table to a pandas DataFrame.

        Returns
        -------
        df : pd.DataFrame
            DataFrame with columns: Estimate, Std.Error, t-stat, p-value.
        """
        n = len(self.param_names)
        return pd.DataFrame(
            {
                "Estimate": self.params[:n],
                "Std.Error": self.se[:n],
                "t-stat": self.t_stat[:n],
                "p-value": self.p_value[:n],
            },
            index=self.param_names,
        )


# ----------------------------------------------------------------------
# Deprecated property aliases (b -> params, ll -> loglik,
# n_iterations -> n_iter, ll_total -> loglik * n_obs).  Attached after class
# construction so ``@dataclass`` does not treat them as fields.  Shared
# mechanism: ``pybhatlib.models._results_common``.
# ----------------------------------------------------------------------
attach_deprecated_aliases(MNPMixedResults, _MNP_MIXEDRESULTS_LEGACY_KWARGS)
attach_ll_total_alias(MNPMixedResults)
