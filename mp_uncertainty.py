"""
mp_uncertainty
==============

GUM-compliant uncertainty budget engine for total microplastic mass, covering a
spectroscopic (uFTIR image-derived mass) workflow and an indirect thermal
(Py-GC/MS, TED-GC/MS) marker-based workflow.

This module implements the corrections requested in the guidance document
(Koelmans, 17 May 2026), the revised input datasheet (Input Datasheet_Bart),
and the "what still was omitted" review note. Relative to the first worked
example it adds:

  1. Explicit sensitivity coefficients.  Terms are no longer all assumed to be
     multiplicative with |c_i x_i / y| = 1.  Subtractive blank correction,
     power-law terms and shape-mixture terms get their correct coefficients.
  2. Poisson / effective-N counting statistics instead of a flat "10% RSD"
     image-analysis scenario.  For mass, the effective particle number uses the
     Kish effective sample size, which captures the fact that image-derived mass
     is dominated by a few large particles (guidance section 14).
  3. Blank uncertainty from actual procedural blank SD/SE with the correct
     subtractive sensitivity coefficient, u(B_bar) / (M_s - M_b).
  4. Shape-weighted 2D-to-3D mass-model uncertainty, so the 0.9% fragment value
     from Chen et al. (2024) is applied only to the fragment mass fraction
     (guidance sections 14 and 17).
  5. Lognormal handling of factor-of-error and strongly multiplicative inputs
     (guidance section 15.4, eqs. 16-17), rectangular-to-standard conversion,
     and confusion-matrix-derived classification uncertainty.
  6. Monte Carlo propagation (JCGM 101) alongside first-order GUM, with
     Sobol first-order and total-order sensitivity indices.
  7. Optional correlation between input quantities (guidance eq. 3), applied in
     GUM via the full quadratic form and in Monte Carlo via a Gaussian copula.

Nothing here is workflow-universal: every default carries a `source` string and
a `provisional` flag.  Provisional values must be replaced with laboratory
validation data before the budget is presented as a final result.

Units: all uncertainties are RELATIVE standard uncertainties (dimensionless
fractions, e.g. 0.05 = 5%) unless a name ends in `_abs`.

Author: prepared for S. Wang, chapter 5 / uncertainty framework.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "Term",
    "Workflow",
    "GUMResult",
    "MCResult",
    "rectangular_u_rel",
    "triangular_u_rel",
    "u_rel_from_range",
    "u_rel_from_factor",
    "u_rel_from_ratio",
    "poisson_u_rel",
    "effective_n_from_masses",
    "blank_u_rel",
    "shape_weighted_u_rel",
    "classification_u_rel_from_confusion",
    "propagate_gum",
    "propagate_mc",
    "sobol_indices",
    "build_ftir_workflow",
    "build_thermal_workflow",
    "build_ftir_number_workflow",
    "default_workflows",
    "compare_scenarios",
    "scenario_table",
    "budget_table",
    "to_json",
    "K_COVERAGE",
    "SUBSAMPLING_OPTIONS",
    "PYROLYSIS_OPTIONS",
    "SHAPE_MODEL_U_REL",
    "SEDIMENT_BOX_U_REL",
]

K_COVERAGE = 2.0  # coverage factor for the approximate 95% expanded uncertainty
_SQRT3 = math.sqrt(3.0)
_SQRT6 = math.sqrt(6.0)


# ---------------------------------------------------------------------------
# 1. Helpers that convert reported evidence into standard uncertainties
# ---------------------------------------------------------------------------

def rectangular_u_rel(half_width: float, value: float) -> float:
    """Standard uncertainty of a rectangular (uniform) distribution, relative.

    GUM 4.3.7.  Use when only a plausible interval is known and no distribution
    information is available, e.g. the marker-specificity term derived from a
    maximum observed deviation, or the thermal coverage range 0.75-0.90.
    """
    if value == 0:
        raise ValueError("value must be non-zero")
    return (half_width / _SQRT3) / abs(value)


def triangular_u_rel(half_width: float, value: float) -> float:
    """Standard uncertainty of a symmetric triangular distribution, relative."""
    if value == 0:
        raise ValueError("value must be non-zero")
    return (half_width / _SQRT6) / abs(value)


def u_rel_from_range(low: float, high: float, dist: str = "rectangular") -> Tuple[float, float]:
    """Convert a reported range into (central value, relative standard uncertainty).

    Parameters
    ----------
    dist : {"rectangular", "triangular", "normal95", "normal1sd"}
        "rectangular"  - range is a plausible bound, no shape known (GUM default)
        "triangular"   - central values more likely than the edges
        "normal95"     - range quoted as an approximate 95% interval
        "normal1sd"    - range quoted as mean +/- 1 SD

    Examples
    --------
    Thermal polymer coverage quoted as 75-90%:
    >>> v, u = u_rel_from_range(0.75, 0.90)
    >>> round(v, 4), round(u, 4)
    (0.825, 0.0525)
    """
    centre = 0.5 * (low + high)
    half = 0.5 * (high - low)
    if dist == "rectangular":
        return centre, rectangular_u_rel(half, centre)
    if dist == "triangular":
        return centre, triangular_u_rel(half, centre)
    if dist == "normal95":
        return centre, (half / 1.96) / abs(centre)
    if dist == "normal1sd":
        return centre, half / abs(centre)
    raise ValueError(f"unknown dist {dist!r}")


def u_rel_from_factor(k_factor: float, coverage: float = 0.95) -> float:
    """Relative standard uncertainty for a multiplicative factor-of-error input.

    Guidance eqs. (16)-(17).  If a method may be wrong by a multiplicative factor
    `k_factor` at the stated coverage probability, model ln(X) ~ N(0, sigma^2)
    with sigma = ln(k) / z, and

        u_rel = sqrt(exp(sigma^2) - 1).

    This avoids forcing a skewed multiplicative error into a symmetric RSD.  A
    "factor of 5" uncertainty is NOT a 200% symmetric RSD.

    >>> round(u_rel_from_factor(2.0), 4)
    0.365
    >>> round(u_rel_from_factor(5.0), 4)
    0.9812
    """
    if k_factor <= 1:
        raise ValueError("k_factor must exceed 1")
    z = {0.95: 1.959963985, 0.90: 1.644853627, 0.99: 2.575829304}.get(coverage)
    if z is None:
        raise ValueError("coverage must be one of 0.90, 0.95, 0.99")
    sigma = math.log(k_factor) / z
    return math.sqrt(math.exp(sigma ** 2) - 1.0)


def u_rel_from_ratio(value: float, u_abs: float) -> float:
    """Relative standard uncertainty from an absolute standard uncertainty.

    Sediment-box sampling efficiency, 3.97% +/- 1.75% (Harhash et al. 2023):
    >>> round(u_rel_from_ratio(0.0397, 0.0175), 4)
    0.4408
    """
    if value == 0:
        raise ValueError("value must be non-zero")
    return abs(u_abs) / abs(value)


def poisson_u_rel(n_counts: float) -> float:
    """Relative standard uncertainty of a Poisson count: sqrt(N)/N = 1/sqrt(N).

    Replaces the flat "10% RSD" counting scenario with actual counting
    statistics ("what still was omitted", item 2).

    >>> round(poisson_u_rel(100), 4)
    0.1
    """
    if n_counts <= 0:
        raise ValueError("n_counts must be positive")
    return 1.0 / math.sqrt(n_counts)


def effective_n_from_masses(particle_masses: Sequence[float]) -> float:
    """Kish effective sample size for a mass total dominated by a few particles.

    For image-derived MASS the relevant counting uncertainty is not 1/sqrt(N)
    over all particles, because total mass is carried by a small number of large
    particles (guidance section 14).  The effective number of particles is

        N_eff = (sum m_i)^2 / sum m_i^2

    and the counting contribution to relative mass uncertainty is 1/sqrt(N_eff).
    For equal masses N_eff = N; for one dominant particle N_eff -> 1.

    >>> round(effective_n_from_masses([1, 1, 1, 1]), 4)
    4.0
    >>> round(effective_n_from_masses([100, 1, 1, 1]), 4)
    1.0606
    """
    m = np.asarray(particle_masses, dtype=float)
    if m.size == 0 or not np.all(m >= 0):
        raise ValueError("particle_masses must be non-empty and non-negative")
    denom = float(np.sum(m ** 2))
    if denom == 0:
        raise ValueError("particle_masses must not all be zero")
    return float(np.sum(m) ** 2 / denom)


def blank_u_rel(
    sample_signal: float,
    blank_mean: float,
    blank_sd: float,
    n_blanks: int,
    use_standard_error: bool = True,
) -> float:
    """Blank-correction contribution with the correct SUBTRACTIVE sensitivity.

    The measurand contains (M_s - M_b), not a multiplicative blank factor.  The
    sensitivity coefficient of the blank is therefore

        c_B * u(B) / y = u(B_bar) / (M_s - M_b),

    which grows without bound as the blank approaches the sample signal.  Naively
    entering "5% RSD" as if the blank were a multiplicative factor is wrong in
    both directions: it overstates the term when blanks are small relative to the
    sample, and badly understates it when they are not.

    Parameters
    ----------
    sample_signal : uncorrected sample mass or count, M_s
    blank_mean    : mean blank, M_b
    blank_sd      : standard deviation across procedural blanks
    n_blanks      : number of procedural blanks
    use_standard_error : if True use SD/sqrt(n) (uncertainty of the MEAN blank
        that is subtracted); if False use the SD (uncertainty of a single blank).

    >>> round(blank_u_rel(1000, 100, 40, 5), 4)   # 40/sqrt(5) / 900
    0.0199
    >>> round(blank_u_rel(1000, 800, 40, 5), 4)   # blank close to sample
    0.0894
    """
    if n_blanks < 1:
        raise ValueError("n_blanks must be >= 1")
    corrected = sample_signal - blank_mean
    if corrected <= 0:
        raise ValueError(
            "blank_mean >= sample_signal: the corrected value is non-positive. "
            "Use a censored-data or probabilistic treatment (guidance section 10) "
            "rather than truncating."
        )
    u_b = blank_sd / math.sqrt(n_blanks) if use_standard_error else blank_sd
    return u_b / corrected


def shape_weighted_u_rel(
    mass_fractions: Dict[str, float],
    shape_u_rel: Dict[str, float],
    correlated_within_shape: bool = True,
) -> float:
    """Shape-weighted 2D-to-3D mass-model uncertainty.

    Guidance sections 14 and 17 forbid applying the 0.9% fragment model error to
    fibres, films, foams or mixed-shape samples.  Each shape class carries its
    own model bias, which is systematic across all particles of that class, so
    the classes are combined as independent SYSTEMATIC terms weighted by their
    share of total mass:

        u_rel(V_hat) = sqrt( sum_s (w_s * u_s)^2 )

    where w_s is the mass fraction of shape class s.  If the sample is 100%
    fragments this reduces exactly to the Chen et al. (2024) fragment value, so
    the datasheet preference is preserved as a special case rather than as a
    universal assumption.

    >>> round(shape_weighted_u_rel({"fragment": 1.0}, {"fragment": 0.009}), 6)
    0.009
    >>> round(shape_weighted_u_rel({"fragment": 0.8, "fibre": 0.2},
    ...                            {"fragment": 0.009, "fibre": 0.15}), 6)
    0.030852
    """
    total_w = sum(mass_fractions.values())
    if not math.isclose(total_w, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(f"mass_fractions must sum to 1, got {total_w:.6f}")
    missing = set(mass_fractions) - set(shape_u_rel)
    if missing:
        raise ValueError(f"no shape_u_rel supplied for {sorted(missing)}")
    terms = [mass_fractions[s] * shape_u_rel[s] for s in mass_fractions]
    if correlated_within_shape:
        return math.sqrt(sum(t ** 2 for t in terms))
    return math.sqrt(sum((mass_fractions[s] ** 2) * shape_u_rel[s] ** 2 for s in mass_fractions))


def classification_u_rel_from_confusion(
    confusion: np.ndarray,
    polymer_index: int,
    n_validated: Optional[int] = None,
) -> Tuple[float, float]:
    """Bias factor and relative standard uncertainty from a confusion matrix.

    Guidance eq. (15) and section 12: replace a generic ">95% correct" claim with
    a validated confusion matrix.  `confusion[i, j]` is the number of particles of
    true polymer i assigned to predicted polymer j.

    Returns
    -------
    (bias, u_rel)
        bias  = predicted count / true count for the polymer.  A value above 1
                means the workflow over-reports that polymer; the reported count
                should be divided by `bias` to correct it.
        u_rel = binomial standard uncertainty on that ratio.

    >>> cm = np.array([[90, 10], [5, 95]])
    >>> b, u = classification_u_rel_from_confusion(cm, 0)
    >>> round(b, 4), round(u, 4)
    (0.95, 0.0406)

    A perfect score on a small validation set is not zero uncertainty:
    >>> _, u10 = classification_u_rel_from_confusion(np.eye(2) * 10, 0)
    >>> round(u10, 4)
    0.1128
    """
    cm = np.asarray(confusion, dtype=float)
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        raise ValueError("confusion must be a square matrix")
    true_n = cm[polymer_index, :].sum()
    pred_n = cm[:, polymer_index].sum()
    if true_n <= 0:
        raise ValueError("no validated particles for this polymer")
    bias = float(pred_n / true_n)
    n = float(n_validated if n_validated is not None else true_n)

    # Agresti-Coull (add-one) variance. A classifier that scored 100/100 on a
    # validation set does NOT have zero uncertainty; the raw binomial variance
    # p(1-p)/n collapses to zero at p = 0 or 1 and would claim it does.
    def _binom_var(successes: float, trials: float) -> float:
        if trials <= 0:
            return 0.0
        p_adj = (successes + 1.0) / (trials + 2.0)
        return p_adj * (1.0 - p_adj) / (trials + 2.0)

    var_recall = _binom_var(cm[polymer_index, polymer_index], n)

    # false positives contribute their own binomial variance, rescaled to the
    # true count because the ratio is expressed per true particle
    fp = pred_n - cm[polymer_index, polymer_index]
    others = cm.sum() - true_n
    var_fp = _binom_var(fp, others) * (others / true_n) ** 2 if others > 0 else 0.0

    u_abs = math.sqrt(var_recall + var_fp)
    return bias, float(u_abs / bias) if bias > 0 else float("nan")


# ---------------------------------------------------------------------------
# 2. Term and workflow definitions
# ---------------------------------------------------------------------------

_VALID_DISTS = {"normal", "lognormal", "rectangular", "triangular", "poisson"}


@dataclass
class Term:
    """One input quantity in the uncertainty budget.

    Attributes
    ----------
    name : label used in tables and figures.
    symbol : symbol used in the measurement model.
    u_rel : relative standard uncertainty of the INPUT QUANTITY.
    sensitivity : |c_i * x_i / y|, the dimensionless sensitivity coefficient.
        1.0 for a plain multiplicative factor or divisor (the common case).
        Use `exponent` for power-law terms and `sensitivity` for subtractive
        terms where u_rel has already been expressed relative to the corrected
        result (then set u_rel to the contribution and sensitivity to 1).
    exponent : the power to which the quantity enters the model; the sensitivity
        coefficient of x^n is |n|.  Volume enters mass linearly (n = 1); a
        diameter-cubed volume model would be n = 3.
    dist : sampling distribution used by the Monte Carlo engine.
    value : the nominal value of the quantity, needed for lognormal/rectangular
        sampling and for reporting.  Optional for pure relative terms.
    group : "sampling", "preparation", "analysis", "model" or "completeness";
        used for aggregated reporting.
    scenario_optional : if True the term can be switched off (e.g. the
        sediment box) in scenario analysis.
    provisional : True when the value is a scenario/default rather than
        laboratory validation data.  Provisional terms are flagged in output.
    source : traceability string.
    note : free text.
    """

    name: str
    symbol: str = ""
    u_rel: float = 0.0
    sensitivity: float = 1.0
    exponent: float = 1.0
    dist: str = "normal"
    value: Optional[float] = None
    group: str = "analysis"
    scenario_optional: bool = False
    provisional: bool = True
    source: str = ""
    note: str = ""

    def __post_init__(self) -> None:
        if self.u_rel < 0:
            raise ValueError(f"{self.name}: u_rel must be non-negative")
        if self.dist not in _VALID_DISTS:
            raise ValueError(f"{self.name}: dist must be one of {sorted(_VALID_DISTS)}")
        if self.dist == "lognormal" and self.u_rel >= 3.0:
            raise ValueError(f"{self.name}: lognormal u_rel {self.u_rel} is implausibly large")

    @property
    def c(self) -> float:
        """Total dimensionless sensitivity coefficient."""
        return abs(self.sensitivity) * abs(self.exponent)

    @property
    def contribution(self) -> float:
        """Contribution to the combined relative standard uncertainty."""
        return self.c * self.u_rel


@dataclass
class Workflow:
    """A complete uncertainty budget for one analytical workflow."""

    name: str
    terms: List[Term]
    c_targeted: float = 1.0
    f_cov: float = 1.0
    f_cov_u_rel: float = 0.0
    f_cov_dist: str = "normal"
    f_cov_source: str = ""
    description: str = ""
    correlations: Dict[Tuple[str, str], float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        names = [t.name for t in self.terms]
        dupes = {n for n in names if names.count(n) > 1}
        if dupes:
            raise ValueError(f"{self.name}: duplicate term names {sorted(dupes)}")
        if not 0 < self.f_cov <= 1:
            raise ValueError(f"{self.name}: f_cov must be in (0, 1]")
        for (a, b) in self.correlations:
            if a not in names or b not in names:
                raise ValueError(f"{self.name}: correlation refers to unknown term")

    @property
    def c_total(self) -> float:
        """Estimated TOTAL microplastic mass, C_targeted / f_cov (guidance eq. 21)."""
        return self.c_targeted / self.f_cov

    def coverage_term(self) -> Term:
        """f_cov as a Term, so it appears in the budget like any other quantity."""
        return Term(
            name="Polymer coverage completeness",
            symbol="f_cov",
            u_rel=self.f_cov_u_rel,
            sensitivity=1.0,
            dist=self.f_cov_dist,
            value=self.f_cov,
            group="completeness",
            scenario_optional=False,
            provisional=True,
            source=self.f_cov_source,
            note="Measurand-completeness correction, not an instrumental precision term.",
        )

    def active_terms(self, include_optional: bool = True) -> List[Term]:
        terms = [t for t in self.terms if include_optional or not t.scenario_optional]
        return terms + [self.coverage_term()]

    def to_records(self) -> List[dict]:
        return [asdict(t) for t in self.active_terms(True)]


@dataclass
class GUMResult:
    workflow: str
    scenario: str
    c_targeted: float
    f_cov: float
    c_total: float
    u_rel: float
    U_rel: float
    U_abs: float
    contributions: Dict[str, float]          # relative contribution c_i * u_i
    variance_contributions: Dict[str, float]  # fraction of total variance
    group_variance: Dict[str, float]
    top_contributor: str
    provisional_share: float                  # variance share from provisional terms
    k: float = K_COVERAGE

    def as_table(self) -> List[dict]:
        rows = []
        for name, contrib in sorted(
            self.contributions.items(), key=lambda kv: -kv[1]
        ):
            rows.append(
                {
                    "Error source": name,
                    "u_rel (%)": 100 * contrib,
                    "Variance contribution (%)": 100 * self.variance_contributions[name],
                }
            )
        return rows


@dataclass
class MCResult:
    workflow: str
    scenario: str
    n_draws: int
    mean: float
    median: float
    sd: float
    u_rel: float
    p2_5: float
    p97_5: float
    interval_rel_low: float
    interval_rel_high: float
    skewness: float
    gum_u_rel: float
    sobol_first: Dict[str, float]
    sobol_total: Dict[str, float]
    seed: int


# ---------------------------------------------------------------------------
# 3. GUM (first-order) propagation
# ---------------------------------------------------------------------------

def propagate_gum(
    workflow: Workflow,
    include_optional: bool = True,
    scenario: str = "",
    k: float = K_COVERAGE,
) -> GUMResult:
    """First-order GUM propagation, guidance eqs. (2)-(5) and (18)-(20).

    For independent inputs

        u_c,rel^2 = sum_i (c_i * u_rel,i)^2

    and the variance contribution of source i is (c_i u_i)^2 / u_c^2.  If a
    correlation matrix is supplied on the workflow, the full quadratic form
    (guidance eq. 3) is used and variance contributions are computed as the
    row sums of the covariance matrix, which still sum to 1.
    """
    terms = workflow.active_terms(include_optional)
    names = [t.name for t in terms]
    contrib = np.array([t.contribution for t in terms], dtype=float)

    corr = np.eye(len(terms))
    if workflow.correlations:
        idx = {n: i for i, n in enumerate(names)}
        for (a, b), r in workflow.correlations.items():
            if a not in idx or b not in idx:
                continue  # term switched off in this scenario
            if not -1.0 <= r <= 1.0:
                raise ValueError(f"correlation {a}-{b} out of range")
            corr[idx[a], idx[b]] = r
            corr[idx[b], idx[a]] = r

    cov = np.outer(contrib, contrib) * corr
    var = float(cov.sum())
    if var < 0:
        raise ValueError("negative combined variance: check the correlation matrix")
    u_rel = math.sqrt(var)

    if var > 0:
        var_share = {n: float(cov[i, :].sum() / var) for i, n in enumerate(names)}
    else:
        var_share = {n: 0.0 for n in names}

    group_var: Dict[str, float] = {}
    for t, n in zip(terms, names):
        group_var[t.group] = group_var.get(t.group, 0.0) + var_share[n]

    prov = sum(var_share[n] for t, n in zip(terms, names) if t.provisional)
    top = max(var_share, key=var_share.get) if var_share else ""

    return GUMResult(
        workflow=workflow.name,
        scenario=scenario or ("with optional terms" if include_optional else "without optional terms"),
        c_targeted=workflow.c_targeted,
        f_cov=workflow.f_cov,
        c_total=workflow.c_total,
        u_rel=u_rel,
        U_rel=k * u_rel,
        U_abs=k * u_rel * workflow.c_total,
        contributions={n: float(c) for n, c in zip(names, contrib)},
        variance_contributions=var_share,
        group_variance=group_var,
        top_contributor=top,
        provisional_share=float(prov),
        k=k,
    )


# ---------------------------------------------------------------------------
# 4. Monte Carlo propagation (JCGM 101)
# ---------------------------------------------------------------------------

_ERF = np.vectorize(math.erf, otypes=[float])


def _norm_cdf(z: np.ndarray) -> np.ndarray:
    """Standard normal CDF, pure numpy/stdlib (no scipy dependency)."""
    return 0.5 * (1.0 + _ERF(np.asarray(z, dtype=float) / math.sqrt(2.0)))


def _triangular_ppf(p: np.ndarray, a: float) -> np.ndarray:
    """Inverse CDF of a symmetric triangular distribution on [-a, a], mode 0."""
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
    lower = -a + a * np.sqrt(2.0 * p)
    upper = a - a * np.sqrt(2.0 * (1.0 - p))
    return np.where(p < 0.5, lower, upper)


def _poisson_ppf(p: np.ndarray, lam: float) -> np.ndarray:
    """Inverse CDF of a Poisson distribution, via a tabulated CDF."""
    hi = int(lam + 12.0 * math.sqrt(lam) + 20)
    ks = np.arange(hi + 1)
    log_pmf = ks * math.log(lam) - lam - np.array([math.lgamma(k + 1) for k in ks])
    cdf = np.cumsum(np.exp(log_pmf))
    cdf[-1] = 1.0
    return ks[np.searchsorted(cdf, np.clip(p, 0.0, 1.0))].astype(float)


def _draw(
    term: Term,
    rng: np.random.Generator,
    n: int,
    normals: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Draw n unit-mean multiplicative factors for a term.

    Everything is returned as a multiplicative deviation around 1.0, so the
    combined effect on the measurand is the product of the draws raised to the
    term exponent.

    `normals` accepts pre-generated CORRELATED standard normal variates, which
    lets a Gaussian copula impose the correlation structure of guidance eq. (3)
    across terms with arbitrary marginal distributions.
    """
    u = term.u_rel
    if u == 0:
        return np.ones(n)

    if normals is None:
        if term.dist == "normal":
            return 1.0 + rng.normal(0.0, u, n)
        if term.dist == "lognormal":
            sigma = math.sqrt(math.log(1.0 + u ** 2))
            return rng.lognormal(-0.5 * sigma ** 2, sigma, n)
        if term.dist == "rectangular":
            a = u * _SQRT3
            return 1.0 + rng.uniform(-a, a, n)
        if term.dist == "triangular":
            a = u * _SQRT6
            return 1.0 + rng.triangular(-a, 0.0, a, n)
        if term.dist == "poisson":
            lam = 1.0 / u ** 2  # u = 1/sqrt(lambda)
            return rng.poisson(lam, n) / lam
        raise ValueError(f"unsupported dist {term.dist}")

    # Gaussian-copula path
    z = np.asarray(normals, dtype=float)
    if term.dist == "normal":
        return 1.0 + z * u
    if term.dist == "lognormal":
        sigma = math.sqrt(math.log(1.0 + u ** 2))
        return np.exp(-0.5 * sigma ** 2 + sigma * z)
    p = _norm_cdf(z)
    if term.dist == "rectangular":
        a = u * _SQRT3
        return 1.0 + (2.0 * p - 1.0) * a
    if term.dist == "triangular":
        return 1.0 + _triangular_ppf(p, u * _SQRT6)
    if term.dist == "poisson":
        lam = 1.0 / u ** 2
        return _poisson_ppf(p, lam) / lam
    raise ValueError(f"unsupported dist {term.dist}")


def _correlated_normals(
    workflow: Workflow,
    names: Sequence[str],
    rng: np.random.Generator,
    n: int,
) -> Optional[np.ndarray]:
    """Cholesky-factored correlated standard normals, or None if independent."""
    if not workflow.correlations:
        return None
    idx = {name: i for i, name in enumerate(names)}
    d = len(names)
    corr = np.eye(d)
    for (a, b), r in workflow.correlations.items():
        if a in idx and b in idx:
            corr[idx[a], idx[b]] = corr[idx[b], idx[a]] = r
    # nearest positive-definite nudge, in case the supplied matrix is not PSD
    eigval, eigvec = np.linalg.eigh(corr)
    if eigval.min() < 1e-10:
        corr = eigvec @ np.diag(np.clip(eigval, 1e-10, None)) @ eigvec.T
        dsq = np.sqrt(np.diag(corr))
        corr = corr / np.outer(dsq, dsq)
    L = np.linalg.cholesky(corr)
    return (L @ rng.standard_normal((d, n)))


def _evaluate(terms: Sequence[Term], draws: Sequence[np.ndarray], c_total: float) -> np.ndarray:
    """Combine multiplicative draws into the measurand.

    A quantity entering the model with exponent n scales the result as d^n.  A
    term whose `sensitivity` differs from 1 (e.g. a subtractive blank whose
    u_rel is quoted relative to the input rather than the corrected result) is
    scaled linearly by that coefficient, matching the GUM treatment.
    """
    if not draws:
        return np.array([float(c_total)])
    out = np.full(draws[0].shape, float(c_total))
    for t, d in zip(terms, draws):
        factor = np.power(np.clip(d, 1e-12, None), t.exponent)
        if not math.isclose(t.sensitivity, 1.0):
            factor = 1.0 + t.sensitivity * (factor - 1.0)
        out = out * factor
    return out


def propagate_mc(
    workflow: Workflow,
    include_optional: bool = True,
    n_draws: int = 200_000,
    seed: int = 20260728,
    scenario: str = "",
    compute_sobol: bool = True,
) -> MCResult:
    """Monte Carlo propagation of distributions (JCGM 101).

    Recommended by the guidance (section 19.4) whenever counts are low,
    uncertainty is multiplicative, factor-of-error inputs are used, mass is
    dominated by a few large particles, or thermal calibration is skewed.

    The sediment-box sampling efficiency (3.97% +/- 1.75%, u_rel = 44%) is the
    clearest case: it enters the model as a DIVISOR with a 44% relative
    uncertainty, so 1/eta is strongly right-skewed and the first-order GUM
    interval materially understates the upper tail.
    """
    rng = np.random.default_rng(seed)
    terms = workflow.active_terms(include_optional)
    names = [t.name for t in terms]
    z = _correlated_normals(workflow, names, rng, n_draws)
    if z is None:
        draws = [_draw(t, rng, n_draws) for t in terms]
    else:
        draws = [_draw(t, rng, n_draws, normals=z[i]) for i, t in enumerate(terms)]
    y = _evaluate(terms, draws, workflow.c_total)

    mean = float(np.mean(y))
    median = float(np.median(y))
    sd = float(np.std(y, ddof=1))
    p2_5, p97_5 = (float(v) for v in np.percentile(y, [2.5, 97.5]))
    skew = float(np.mean(((y - mean) / sd) ** 3)) if sd > 0 else 0.0

    gum = propagate_gum(workflow, include_optional, scenario)

    first: Dict[str, float] = {}
    total: Dict[str, float] = {}
    if compute_sobol:
        first, total = sobol_indices(
            workflow, include_optional, n_base=max(16_384, n_draws // 4), seed=seed + 1
        )

    return MCResult(
        workflow=workflow.name,
        scenario=scenario or gum.scenario,
        n_draws=n_draws,
        mean=mean,
        median=median,
        sd=sd,
        u_rel=sd / mean if mean else float("nan"),
        p2_5=p2_5,
        p97_5=p97_5,
        interval_rel_low=(p2_5 - workflow.c_total) / workflow.c_total,
        interval_rel_high=(p97_5 - workflow.c_total) / workflow.c_total,
        skewness=skew,
        gum_u_rel=gum.u_rel,
        sobol_first=first,
        sobol_total=total,
        seed=seed,
    )


def sobol_indices(
    workflow: Workflow,
    include_optional: bool = True,
    n_base: int = 8192,
    seed: int = 20260729,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Saltelli estimator of first-order (S_i) and total-order (S_Ti) indices.

    For a nearly multiplicative model with small uncertainties these converge on
    the GUM variance contributions.  They diverge when a term is large enough for
    the model to behave non-linearly, which is exactly the diagnostic the
    guidance asks for.
    """
    rng = np.random.default_rng(seed)
    terms = workflow.active_terms(include_optional)
    names = [t.name for t in terms]
    d = len(terms)

    A = [_draw(t, rng, n_base) for t in terms]
    B = [_draw(t, rng, n_base) for t in terms]

    yA = _evaluate(terms, A, workflow.c_total)
    yB = _evaluate(terms, B, workflow.c_total)
    varY = float(np.var(np.concatenate([yA, yB]), ddof=1))
    if varY <= 0:
        return {n: 0.0 for n in names}, {n: 0.0 for n in names}

    first, total = {}, {}
    for i, name in enumerate(names):
        # A_B^(i): matrix A with column i replaced by column i of B.
        # y_{AB_i} then shares factor i with y_B and all other factors with y_A.
        ABi = list(A)
        ABi[i] = B[i]
        yABi = _evaluate(terms, ABi, workflow.c_total)
        # Saltelli (2010) first-order and Jansen (1999) total-order estimators
        s_i = float(np.mean(yB * (yABi - yA))) / varY
        st_i = float(np.mean((yA - yABi) ** 2)) / (2.0 * varY)
        first[name] = max(0.0, min(1.0, s_i))
        total[name] = max(0.0, min(1.0, st_i))
    return first, total


# ---------------------------------------------------------------------------
# 5. Default workflows built from the revised input datasheet
# ---------------------------------------------------------------------------

# Sediment-box sampling efficiency: 3.97% +/- 1.75% (Harhash et al. 2023),
# Gaussian error propagation for the mean.  Shared by both workflows.
SEDIMENT_BOX_VALUE = 0.0397
SEDIMENT_BOX_U_ABS = 0.0175
SEDIMENT_BOX_U_REL = u_rel_from_ratio(SEDIMENT_BOX_VALUE, SEDIMENT_BOX_U_ABS)  # 0.4408

# Chen et al. (2024) shape-specific mass-model errors.  Only the fragment value
# is taken from the datasheet.  The other classes are PLACEHOLDERS and must be
# replaced from the Chen et al. shape tables before publication - the guidance
# explicitly forbids applying the fragment value to other shapes.
SHAPE_MODEL_U_REL = {
    "fragment": 0.009,   # Chen et al. 2024, per the revised input datasheet
    "fibre": 0.150,      # PLACEHOLDER - replace from Chen et al. shape table
    "film": 0.200,       # PLACEHOLDER - replace from Chen et al. shape table
    "pellet": 0.050,     # PLACEHOLDER - replace from Chen et al. shape table
    "foam": 0.250,       # PLACEHOLDER - replace from Chen et al. shape table
}

SUBSAMPLING_OPTIONS = {
    # label -> (u_rel, source)
    "Cowger 400-particle best practice": (
        0.050,
        "Cowger et al. 2024, Ecotoxicol Environ Saf 275:116243 - ~400 randomly "
        "picked particles gives a flat 5% subsampling error. DEFAULT.",
    ),
    "Yangtze workflow, 33.3% of filter scanned": (
        0.0548,
        "Brandt et al. 2021, Front Environ Sci 8 - RSD for 33.3% filter coverage.",
    ),
    "50% of filter scanned": (
        0.0447,
        "Brandt et al. 2021 - RSD for 50% filter coverage; Mintenig et al. 2020 benchmark.",
    ),
    "Full filter scanned (term omitted)": (
        0.0,
        "Guidance section 13: omit the subsampling term when the full filter is scanned.",
    ),
    "Legacy updated-specification value": (
        0.229,
        "Value used in the first worked example. Retained for back-comparison only.",
    ),
}

PYROLYSIS_OPTIONS = {
    "Automated loading": (0.050, "Revised input datasheet - automated systems."),
    "Manual loading": (0.080, "Revised input datasheet - manual loading."),
}


def build_ftir_workflow(
    c_targeted: float = 1.0,
    subsampling: str = "Cowger 400-particle best practice",
    shape_mass_fractions: Optional[Dict[str, float]] = None,
    shape_u_rel: Optional[Dict[str, float]] = None,
    counting_u_rel: Optional[float] = None,
    n_effective_particles: Optional[float] = None,
    blank_u_rel_value: float = 0.050,
    blank_from: Optional[dict] = None,
    id_u_rel: float = 0.050,
    f_cov: float = 0.89,
    f_cov_u_abs: float = 0.105,
) -> Workflow:
    """uFTIR image-derived total-mass workflow, revised input datasheet values.

    Measurement model (guidance eqs. 1, 2, 21):

        C_targeted = (sum_i rho_p V_i - M_b) / (V_denom * eta_s * R_ext * f_scan)
        C_total    = C_targeted / f_cov

    Parameters
    ----------
    subsampling : key of SUBSAMPLING_OPTIONS.
    shape_mass_fractions : mass fraction per shape class; defaults to all
        fragments, which reproduces the datasheet's 0.9% value exactly.
    counting_u_rel : if given, used directly.  Otherwise derived from
        `n_effective_particles` via Poisson statistics, or falls back to the
        10% scenario with a provisional flag.
    blank_from : dict(sample_signal, blank_mean, blank_sd, n_blanks) to compute
        the blank term from real procedural blanks with the correct subtractive
        sensitivity; overrides `blank_u_rel_value`.
    f_cov, f_cov_u_abs : polymer-coverage completeness and its ABSOLUTE standard
        uncertainty.  Default 0.89 +/- 0.105 from the RWS Rhine experiment,
        giving u_rel = 0.105/0.89 = 11.80%.
    """
    if subsampling not in SUBSAMPLING_OPTIONS:
        raise ValueError(f"subsampling must be one of {list(SUBSAMPLING_OPTIONS)}")
    scan_u, scan_src = SUBSAMPLING_OPTIONS[subsampling]

    shape_mass_fractions = shape_mass_fractions or {"fragment": 1.0}
    shape_u_rel = {**SHAPE_MODEL_U_REL, **(shape_u_rel or {})}
    mass_model_u = shape_weighted_u_rel(shape_mass_fractions, shape_u_rel)
    mass_model_provisional = set(shape_mass_fractions) != {"fragment"}

    if blank_from is not None:
        blank_u = blank_u_rel(**blank_from)
        blank_src = (
            f"Procedural blanks: mean {blank_from['blank_mean']:g}, "
            f"SD {blank_from['blank_sd']:g}, n = {blank_from['n_blanks']}; "
            "subtractive sensitivity u(B_bar)/(M_s - M_b)."
        )
        blank_prov = False
    else:
        blank_u = blank_u_rel_value
        blank_src = (
            "Default 5% RSD. REPLACE with the procedural-blank SD/SE "
            "(Calculated_Blank_Uncertainties.csv) - guidance section 10."
        )
        blank_prov = True

    if counting_u_rel is not None:
        count_u, count_src, count_prov = counting_u_rel, "User-supplied.", False
    elif n_effective_particles is not None:
        count_u = poisson_u_rel(n_effective_particles)
        count_src = (
            f"Poisson counting statistics on the effective particle number "
            f"N_eff = {n_effective_particles:.1f} (Kish effective sample size for "
            "mass; guidance section 14)."
        )
        count_prov = False
    else:
        count_u, count_prov = 0.100, True
        count_src = (
            "Default 10% RSD. REPLACE with Poisson statistics on the effective "
            "particle count: u_rel = 1/sqrt(N_eff)."
        )

    terms = [
        Term(
            name="Sediment-box sampling efficiency",
            symbol="eta_s",
            u_rel=SEDIMENT_BOX_U_REL,
            dist="lognormal",
            value=SEDIMENT_BOX_VALUE,
            group="sampling",
            scenario_optional=True,
            provisional=False,
            source="Harhash et al. 2023, Chemosphere 338:139479; 3.97% +/- 1.75%.",
            note="Divisor with 44% relative uncertainty - strongly skewed; "
                 "treat as a scenario, not a routine correction (guidance section 9.1).",
        ),
        Term(
            name="Extraction recovery",
            symbol="R_ext",
            u_rel=u_rel_from_ratio(0.815, 0.007),
            dist="lognormal",
            value=0.815,
            group="preparation",
            provisional=False,
            source="RWS experiment (this study); 81.5% +/- 0.7%.",
        ),
        Term(
            name="Blank correction",
            symbol="M_b",
            u_rel=blank_u,
            dist="normal",
            group="preparation",
            provisional=blank_prov,
            source=blank_src,
            note="Subtractive, not multiplicative: sensitivity is u(B_bar)/(M_s - M_b).",
        ),
        Term(
            name="Counting/segmentation/raw image mass",
            symbol="M_img",
            u_rel=count_u,
            dist="normal" if count_prov else "poisson",
            group="analysis",
            provisional=count_prov,
            source=count_src,
        ),
        Term(
            name="FTIR polymer identification",
            symbol="ID",
            u_rel=id_u_rel,
            dist="normal",
            group="analysis",
            provisional=True,
            source=(
                "Default 5% RSD from Primpke et al. 2020 (>90-95% correct across three "
                "FPA systems). REPLACE with a validated confusion matrix - "
                "guidance section 12, eq. (15)."
            ),
        ),
        Term(
            name="Subsampling/partial filter",
            symbol="f_scan",
            u_rel=scan_u,
            dist="normal",
            group="analysis",
            provisional=False,
            source=scan_src,
        ),
        Term(
            name="Polymer density",
            symbol="rho",
            u_rel=0.0169,
            dist="normal",
            group="model",
            provisional=False,
            source=(
                "Omnexus polymer density database, trimmed mean of max-min spread "
                "(SI Table S1); relative SD 0.0169."
            ),
        ),
        Term(
            name="2D-to-3D mass model",
            symbol="V_hat",
            u_rel=mass_model_u,
            dist="normal",
            group="model",
            provisional=mass_model_provisional,
            source=(
                "Shape-weighted from Chen et al. 2024. Composition: "
                + ", ".join(f"{k} {v:.0%}" for k, v in shape_mass_fractions.items())
                + ". Fragment value 0.9% per the revised datasheet; other shape "
                "classes are placeholders pending the Chen et al. shape table."
            ),
        ),
    ]

    return Workflow(
        name="uFTIR image-derived mass",
        terms=terms,
        c_targeted=c_targeted,
        f_cov=f_cov,
        f_cov_u_rel=f_cov_u_abs / f_cov,
        f_cov_dist="normal",
        f_cov_source=(
            f"RWS Rhine experiment (this study): {f_cov:.0%} coverage, "
            f"{f_cov_u_abs:.1%} absolute standard uncertainty on the missing "
            f"fraction, u_rel = {f_cov_u_abs / f_cov:.2%}. Missing mass is mainly "
            "SBR/NR-rich tyre-road-wear and carbon-black-rich particles."
        ),
        description=(
            "Spectroscopic particle analysis with image-derived mass. Preserves "
            "particle number, size, shape and polymer identity, but requires "
            "segmentation, density assignment and a 2D-to-3D mass model."
        ),
    )


def build_thermal_workflow(
    c_targeted: float = 1.0,
    pyrolysis: str = "Automated loading",
    recovery_mode: str = "point",
    blank_u_rel_value: float = 0.050,
    blank_from: Optional[dict] = None,
    standard_mismatch_u_rel: float = 0.200,
    f_cov_range: Tuple[float, float] = (0.75, 0.90),
    f_cov_dist: str = "rectangular",
) -> Workflow:
    """Indirect thermal marker-based total-mass workflow, revised datasheet values.

    Measurement model (guidance eqs. 3, 4, 9-14, 21):

        m_hat_p   = (A_qp - a_qp) / b_qp
        C_targeted = (m_hat_s,p - m_hat_b,p)
                     / (V_denom * R_prep * M_p * S_p * E_p * L_p * IS)
        C_total    = C_targeted / f_cov

    Parameters
    ----------
    recovery_mode : "point" uses the datasheet's 70% +/- 4.2% (u_rel = 6.0%);
        "range" derives a rectangular standard uncertainty from the Xu et al.
        2023 recovery span 60.7-79.1% (u_rel = 7.6%).
    f_cov_range : coverage span for the validated target-polymer list.  Default
        0.75-0.90 from the SI method note (RWS eight-polymer package >75% of the
        MP load, combined with the Mintenig-derived 85-90% overlap), treated as
        rectangular per GUM 4.3.7 -> f_cov = 0.825, u_rel = 5.25%.
    """
    if pyrolysis not in PYROLYSIS_OPTIONS:
        raise ValueError(f"pyrolysis must be one of {list(PYROLYSIS_OPTIONS)}")
    pyro_u, pyro_src = PYROLYSIS_OPTIONS[pyrolysis]

    if recovery_mode == "point":
        rec_u = u_rel_from_ratio(0.70, 0.042)
        rec_src = (
            "Revised input datasheet: 70% +/- 4.2% -> u_rel = 6.00%. "
            "NOTE: the datasheet's u_rel column reads 11.5%, which is not "
            "consistent with 4.2/70 and duplicates the matrix-effect value; "
            "the stated 70% +/- 4.2% is used here."
        )
    elif recovery_mode == "range":
        _, rec_u = u_rel_from_range(0.607, 0.791, "rectangular")
        rec_src = (
            "Xu et al. 2023 recovery span across PP/PS/PET (60.7-79.1%), treated "
            "as rectangular -> u_rel = 7.60%."
        )
    else:
        raise ValueError("recovery_mode must be 'point' or 'range'")

    if blank_from is not None:
        blank_u = blank_u_rel(**blank_from)
        blank_src = "Mass-based procedural blanks with subtractive sensitivity."
        blank_prov = False
    else:
        blank_u, blank_prov = blank_u_rel_value, True
        blank_src = (
            "Default 5% RSD. REPLACE with mass-based blank SD/SE and a censored-data "
            "treatment below LOQ - guidance sections 10 and 15.1."
        )

    f_cov_value, f_cov_u = u_rel_from_range(*f_cov_range, dist=f_cov_dist)

    terms = [
        Term(
            name="Sediment-box sampling efficiency",
            symbol="eta_s",
            u_rel=SEDIMENT_BOX_U_REL,
            dist="lognormal",
            value=SEDIMENT_BOX_VALUE,
            group="sampling",
            scenario_optional=True,
            provisional=False,
            source="Harhash et al. 2023, Chemosphere 338:139479; 3.97% +/- 1.75%.",
        ),
        Term(
            name="Extraction/transfer recovery",
            symbol="R_prep",
            u_rel=rec_u,
            dist="lognormal",
            value=0.70,
            group="preparation",
            provisional=False,
            source=rec_src,
        ),
        Term(
            name="Analytical repeatability/calibration",
            symbol="a_p, b_p",
            u_rel=0.116,
            dist="normal",
            group="analysis",
            provisional=False,
            source=(
                "Xu et al. 2023, Environ Sci Technol 57:3114-3123, Table S4 - mean "
                "calibration repeatability RSD across six polymers."
            ),
            note="Should be decomposed into slope, intercept and residual terms "
                 "with their covariance when calibration data are available "
                 "(guidance eqs. 10-14).",
        ),
        Term(
            name="Marker specificity/conversion",
            symbol="E_p",
            u_rel=rectangular_u_rel(0.15, 1.0),
            dist="rectangular",
            group="analysis",
            provisional=True,
            source=(
                "Rectangular distribution over a maximum observed indicator-ion "
                "deviation of 15% (Primpke et al. 2020 selectivity validation) -> "
                "u_rel = 15%/sqrt(3) = 8.66%."
            ),
        ),
        Term(
            name="Polymer-standard mismatch",
            symbol="S_p",
            u_rel=standard_mismatch_u_rel,
            dist="lognormal",
            group="model",
            provisional=True,
            source=(
                "Brits et al. 2024, Polymer Testing 137:108511 - variability in "
                "pyrolysis fingerprints between fresh standards and environmentally "
                "aged polymers. Revised from the 50% PS-like worst case in the first "
                "worked example to 20%."
            ),
        ),
        Term(
            name="Matrix effect",
            symbol="M_p",
            u_rel=0.115,
            dist="lognormal",
            group="analysis",
            provisional=True,
            source=(
                "Bouzid et al. 2022, Microplastics 1:229-239 - solvent-based versus "
                "matrix-matched standard responses. Revised from 30% to 11.5%. "
                "Confirm with a matrix-spike recovery experiment."
            ),
        ),
        Term(
            name="Pyrolysis/loading response",
            symbol="L_p",
            u_rel=pyro_u,
            dist="normal",
            group="analysis",
            provisional=True,
            source=pyro_src,
        ),
        Term(
            name="Blank/LOD",
            symbol="M_b",
            u_rel=blank_u,
            dist="normal",
            group="preparation",
            provisional=blank_prov,
            source=blank_src,
        ),
        Term(
            name="Internal standard correction",
            symbol="IS",
            u_rel=0.025,
            dist="normal",
            group="analysis",
            provisional=True,
            source="Revised input datasheet default. REPLACE with laboratory IS repeatability.",
        ),
    ]

    return Workflow(
        name="Thermal indirect marker-based mass",
        terms=terms,
        c_targeted=c_targeted,
        f_cov=f_cov_value,
        f_cov_u_rel=f_cov_u,
        f_cov_dist=f_cov_dist,
        f_cov_source=(
            f"SI method note: RWS eight-polymer TED/Pyr-GC-MS package covers >75% of "
            f"the MP load, and the Mintenig-derived overlap for the main shared "
            f"plastics is 85-90%; the resulting {f_cov_range[0]:.0%}-{f_cov_range[1]:.0%} "
            f"span is treated as {f_cov_dist} per GUM 4.3.7 -> f_cov = {f_cov_value:.3f}, "
            f"u_rel = {f_cov_u:.2%}. Tyre rubber IS covered (SBR/NR are target "
            "polymers); the gap is PVC, PUR, EPDM, acrylates and other non-targets."
        ),
        description=(
            "Indirect polymer-mass estimation from thermal-degradation marker "
            "compounds. Avoids 2D-to-3D particle geometry but replaces it with "
            "calibration, marker-specificity, standard-mismatch and matrix terms."
        ),
    )


def build_ftir_number_workflow(
    c_targeted: float = 1.0,
    subsampling: str = "Cowger 400-particle best practice",
    counting_u_rel: Optional[float] = None,
    n_particles: Optional[float] = None,
    blank_u_rel_value: float = 0.050,
    blank_from: Optional[dict] = None,
    id_u_rel: float = 0.050,
    f_cov: float = 1.0,
    f_cov_u_abs: float = 0.0,
) -> Workflow:
    """uFTIR image-derived particle-NUMBER concentration workflow.

    Measurement model (guidance eq. 1; cf. Chapter 5 eq. 1-2, C_reported,N):

        C_reported,N = (C_measured,N - C_blank,N) / (eta_s * R_ext * f_scan)

    This is the NUMBER-based counterpart to `build_ftir_workflow` (which
    reports MASS). It shares the sampling, extraction, blank and subsampling
    terms with the mass endpoint, but differs in two ways:

      * There is no polymer-density or 2D-to-3D mass-model term, because a
        particle count does not require a mass conversion.
      * The counting term is plain Poisson statistics on the raw,
        blank-corrected particle count N, i.e. u_rel = 1/sqrt(N) -- NOT the
        Kish effective N used for the mass endpoint, which corrects for a
        few large particles dominating a mass total. For a number count
        every particle carries equal weight, so N_eff = N.

    Parameters
    ----------
    n_particles : raw (blank-corrected) particle count used for Poisson
        counting statistics. Takes precedence over `counting_u_rel` if both
        are supplied.
    f_cov, f_cov_u_abs : polymer-coverage completeness BY PARTICLE NUMBER.
        This is conceptually distinct from the mass-based f_cov in
        `build_ftir_workflow` (a polymer that is rare by mass, e.g. small
        dense TRWP fragments, need not be rare by number). Defaults to no
        correction (f_cov = 1.0) because a number-based coverage fraction
        has not yet been validated; supply a study-specific value once one
        is available.
    """
    if subsampling not in SUBSAMPLING_OPTIONS:
        raise ValueError(f"subsampling must be one of {list(SUBSAMPLING_OPTIONS)}")
    scan_u, scan_src = SUBSAMPLING_OPTIONS[subsampling]

    if blank_from is not None:
        blank_u = blank_u_rel(**blank_from)
        blank_src = (
            f"Procedural blanks: mean {blank_from['blank_mean']:g}, "
            f"SD {blank_from['blank_sd']:g}, n = {blank_from['n_blanks']}; "
            "subtractive sensitivity u(B_bar)/(N_s - N_b)."
        )
        blank_prov = False
    else:
        blank_u = blank_u_rel_value
        blank_src = (
            "Default 5% RSD. REPLACE with the procedural-blank SD/SE on "
            "particle NUMBER (Calculated_Blank_Uncertainties.csv) - guidance "
            "section 10."
        )
        blank_prov = True

    if counting_u_rel is not None and n_particles is None:
        count_u, count_src, count_prov = counting_u_rel, "User-supplied.", False
    elif n_particles is not None:
        count_u = poisson_u_rel(n_particles)
        count_src = (
            f"Poisson counting statistics on the blank-corrected particle "
            f"count N = {n_particles:.1f}. Every particle is weighted "
            "equally for a NUMBER endpoint, so N_eff = N (contrast the "
            "Kish effective N used for the mass endpoint)."
        )
        count_prov = False
    else:
        count_u, count_prov = 0.100, True
        count_src = (
            "Default 10% RSD. REPLACE with Poisson statistics on the raw "
            "particle count: u_rel = 1/sqrt(N)."
        )

    terms = [
        Term(
            name="Sediment-box sampling efficiency",
            symbol="eta_s",
            u_rel=SEDIMENT_BOX_U_REL,
            dist="lognormal",
            value=SEDIMENT_BOX_VALUE,
            group="sampling",
            scenario_optional=True,
            provisional=False,
            source="Harhash et al. 2023, Chemosphere 338:139479; 3.97% +/- 1.75%.",
            note="Divisor with 44% relative uncertainty - strongly skewed; "
                 "treat as a scenario, not a routine correction (guidance section 9.1).",
        ),
        Term(
            name="Extraction recovery",
            symbol="R_ext",
            u_rel=u_rel_from_ratio(0.815, 0.007),
            dist="lognormal",
            value=0.815,
            group="preparation",
            provisional=False,
            source="RWS experiment (this study); 81.5% +/- 0.7%.",
        ),
        Term(
            name="Blank correction",
            symbol="N_b",
            u_rel=blank_u,
            dist="normal",
            group="preparation",
            provisional=blank_prov,
            source=blank_src,
            note="Subtractive, not multiplicative: sensitivity is u(B_bar)/(N_s - N_b).",
        ),
        Term(
            name="Counting/raw particle number",
            symbol="N_img",
            u_rel=count_u,
            dist="normal" if count_prov else "poisson",
            group="analysis",
            provisional=count_prov,
            source=count_src,
        ),
        Term(
            name="FTIR polymer identification",
            symbol="ID",
            u_rel=id_u_rel,
            dist="normal",
            group="analysis",
            provisional=True,
            source=(
                "Default 5% RSD from Primpke et al. 2020 (>90-95% correct across three "
                "FPA systems). REPLACE with a validated confusion matrix - "
                "guidance section 12, eq. (15)."
            ),
        ),
        Term(
            name="Subsampling/partial filter",
            symbol="f_scan",
            u_rel=scan_u,
            dist="normal",
            group="analysis",
            provisional=False,
            source=scan_src,
        ),
    ]

    if f_cov_u_abs == 0.0:
        fcov_number_source = (
            "No validated number-based polymer-coverage fraction supplied; "
            "f_cov = 1.0 (no correction) by default. This is NOT the same "
            "quantity as the mass-based f_cov in the mass workflow. REPLACE "
            "once a number-based coverage estimate is available."
        )
    else:
        fcov_number_source = (
            f"User-supplied: {f_cov:.0%} coverage by particle number, "
            f"{f_cov_u_abs:.1%} absolute standard uncertainty, u_rel = "
            f"{f_cov_u_abs / f_cov:.2%}."
        )

    return Workflow(
        name="uFTIR image-derived particle number",
        terms=terms,
        c_targeted=c_targeted,
        f_cov=f_cov,
        f_cov_u_rel=(f_cov_u_abs / f_cov) if f_cov_u_abs else 0.0,
        f_cov_dist="normal",
        f_cov_source=fcov_number_source,
        description=(
            "Spectroscopic particle analysis reporting particle NUMBER "
            "concentration directly from image-derived counts. No mass "
            "conversion is required, so this endpoint omits the polymer-"
            "density and 2D-to-3D mass-model terms used by the mass endpoint."
        ),
    )


def default_workflows(include_number: bool = False, **kwargs) -> Dict[str, Workflow]:
    """The default workflows using the revised input datasheet.

    Parameters
    ----------
    include_number : if True, also builds the NUMBER-based counterpart of
        the FTIR mass workflow ("FTIR (number)") using `kwargs["ftir_number"]`
        overrides. Default False preserves the original two-workflow
        behaviour exactly (keys "FTIR", "Thermal") for backward compatibility
        with existing callers and tests. There is no thermal number-based
        endpoint: thermal/Py-GC-MS methods never image individual particles,
        so a particle count would only ever be a modelled scenario, not a
        measurement, and is intentionally not offered here.
    """
    workflows = {
        "FTIR": build_ftir_workflow(**kwargs.get("ftir", {})),
        "Thermal": build_thermal_workflow(**kwargs.get("thermal", {})),
    }
    if include_number:
        workflows["FTIR (number)"] = build_ftir_number_workflow(
            **kwargs.get("ftir_number", {})
        )
    return workflows


# ---------------------------------------------------------------------------
# 6. Scenario comparison
# ---------------------------------------------------------------------------

def compare_scenarios(
    workflows: Dict[str, Workflow],
    run_monte_carlo: bool = True,
    n_draws: int = 100_000,
    seed: int = 20260728,
) -> Tuple[List[GUMResult], List[MCResult]]:
    """Run the with/without sediment-box scenarios for every workflow."""
    gum_results, mc_results = [], []
    for _, wf in workflows.items():
        for include, label in ((True, "With sediment-box sampling"),
                               (False, "Without sediment-box sampling")):
            gum_results.append(propagate_gum(wf, include, scenario=label))
            if run_monte_carlo:
                mc_results.append(
                    propagate_mc(wf, include, n_draws=n_draws, seed=seed, scenario=label)
                )
    return gum_results, mc_results


def scenario_table(gum_results: Sequence[GUMResult]) -> List[dict]:
    """Flatten GUM results into the scenario summary table (guidance Table 3)."""
    rows = []
    for r in gum_results:
        rows.append(
            {
                "Workflow": r.workflow,
                "Scenario": r.scenario,
                "f_cov": r.f_cov,
                "C_targeted": r.c_targeted,
                "C_total": r.c_total,
                "u_rel (%)": 100 * r.u_rel,
                "U_rel k=2 (%)": 100 * r.U_rel,
                "U_abs k=2": r.U_abs,
                "Top contributor": r.top_contributor,
                "Variance from provisional inputs (%)": 100 * r.provisional_share,
            }
        )
    return rows


def budget_table(workflow: Workflow, gum: GUMResult) -> List[dict]:
    """Full per-term budget table for one workflow/scenario."""
    by_name = {t.name: t for t in workflow.active_terms(True)}
    rows = []
    for name, contrib in gum.contributions.items():
        t = by_name[name]
        rows.append(
            {
                "Error source": name,
                "Symbol": t.symbol,
                "Group": t.group,
                "Distribution": t.dist,
                "u_rel input (%)": 100 * t.u_rel,
                "Sensitivity |c x/y|": t.c,
                "Contribution (%)": 100 * contrib,
                "Variance contribution (%)": 100 * gum.variance_contributions[name],
                "Provisional": t.provisional,
                "Source": t.source,
            }
        )
    return sorted(rows, key=lambda r: -r["Variance contribution (%)"])


def to_json(workflows: Dict[str, Workflow], path: str) -> None:
    """Serialise the input datasheet so the dashboard and paper stay in sync."""
    payload = {
        name: {
            "description": wf.description,
            "c_targeted": wf.c_targeted,
            "f_cov": wf.f_cov,
            "f_cov_u_rel": wf.f_cov_u_rel,
            "f_cov_source": wf.f_cov_source,
            "terms": wf.to_records(),
        }
        for name, wf in workflows.items()
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


if __name__ == "__main__":  # pragma: no cover
    import doctest

    failures, _ = doctest.testmod(verbose=False)
    if failures:
        raise SystemExit(f"{failures} doctest failure(s)")

    wfs = default_workflows(include_number=True)
    gum, mc = compare_scenarios(wfs, run_monte_carlo=True, n_draws=100_000)

    print("\n=== SCENARIO SUMMARY (GUM) ===")
    for row in scenario_table(gum):
        print(
            f"{row['Workflow']:<34} {row['Scenario']:<30} "
            f"u_rel={row['u_rel (%)']:6.2f}%  U(k=2)={row['U_rel k=2 (%)']:7.2f}%  "
            f"top={row['Top contributor']}"
        )

    print("\n=== GUM vs MONTE CARLO ===")
    for m in mc:
        print(
            f"{m.workflow:<34} {m.scenario:<30} "
            f"GUM u_rel={100*m.gum_u_rel:6.2f}%  MC u_rel={100*m.u_rel:6.2f}%  "
            f"95% MC interval [{m.p2_5:.3f}, {m.p97_5:.3f}]  skew={m.skewness:.2f}"
        )

    print("\n=== FTIR BUDGET, WITHOUT SEDIMENT BOX ===")
    g = propagate_gum(wfs["FTIR"], include_optional=False)
    for row in budget_table(wfs["FTIR"], g):
        flag = " [provisional]" if row["Provisional"] else ""
        print(
            f"  {row['Error source']:<42} u={row['u_rel input (%)']:6.2f}%  "
            f"var={row['Variance contribution (%)']:6.2f}%{flag}"
        )
