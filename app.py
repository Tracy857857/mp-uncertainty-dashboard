"""
Microplastic total-mass uncertainty dashboard
=============================================

Streamlit front end for `mp_uncertainty.py`.

Run with:
    pip install streamlit pandas numpy plotly
    streamlit run app.py

What changed relative to the first version of this dashboard
------------------------------------------------------------
The original app read a flat CSV of `urel` values, squared them, summed within
a workflow and reported sqrt(sum) with k = 2.  That is correct only if every
input is a plain multiplicative factor with a sensitivity coefficient of 1, all
inputs are independent, and the model is close enough to linear for a first-order
expansion to hold.  None of those hold for this budget:

  * the sediment-box efficiency is a DIVISOR with a 44% relative uncertainty,
    so 1/eta is strongly right-skewed and first-order GUM understates the
    upper tail;
  * blank correction is SUBTRACTIVE, so its sensitivity coefficient is
    u(B_bar)/(M_s - M_b), not 1;
  * polymer coverage completeness f_cov is a measurand-completeness correction
    that also changes the reported total mass, not only its uncertainty;
  * counting uncertainty is Poisson on the effective particle number, not a
    flat 10% RSD.

This version therefore runs both first-order GUM and Monte Carlo (JCGM 101),
reports variance contributions and Sobol indices side by side, and flags which
share of the variance still rests on provisional scenario values.
"""

from __future__ import annotations

import importlib.util
import io
import math

# pandas' Styler.background_gradient needs matplotlib, but it applies the
# gradient lazily at RENDER time, so wrapping the call in try/except does not
# catch the ImportError. Probe for the module up front instead. matplotlib is
# purely cosmetic here; without it the tables render fine, just without shading.
_HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None

import numpy as np
import pandas as pd
import streamlit as st

import plotly.express as px
import plotly.graph_objects as go

from mp_uncertainty import (
    K_COVERAGE,
    PYROLYSIS_OPTIONS,
    SHAPE_MODEL_U_REL,
    SUBSAMPLING_OPTIONS,
    Term,
    Workflow,
    blank_u_rel,
    budget_table,
    build_ftir_workflow,
    build_thermal_workflow,
    build_ftir_number_workflow,
    effective_n_from_masses,
    poisson_u_rel,
    propagate_gum,
    propagate_mc,
    scenario_table,
    u_rel_from_factor,
    u_rel_from_range,
)

st.set_page_config(
    page_title="Microplastic total-mass uncertainty",
    layout="wide",
    initial_sidebar_state="expanded",
)

ACCENT = {
    "uFTIR image-derived mass": "#2b7bba",
    "Thermal indirect marker-based mass": "#c1683a",
    "uFTIR image-derived particle number": "#7fb2dd",
}


# ---------------------------------------------------------------------------
# Sidebar: workflow configuration
# ---------------------------------------------------------------------------

st.sidebar.title("Configuration")
st.sidebar.caption(
    "Defaults follow the revised input datasheet. Every value can be overridden; "
    "terms still resting on scenario defaults are flagged in the results."
)

with st.sidebar.expander("Scenario", expanded=True):
    include_sediment = st.checkbox(
        "Include sediment-box sampling efficiency", value=True,
        help="Guidance section 9.1: treat the sediment box as a scenario, not a "
             "routine correction. Unchecking gives the downstream analytical budget.",
    )
    k = st.select_slider("Coverage factor k", options=[1.0, 1.645, 2.0, 3.0], value=K_COVERAGE)
    run_mc = st.checkbox("Run Monte Carlo propagation", value=True)
    n_draws = st.select_slider(
        "Monte Carlo draws", options=[20_000, 50_000, 100_000, 200_000, 500_000], value=100_000
    )
    seed = st.number_input("Random seed", value=20260728, step=1)

with st.sidebar.expander("uFTIR workflow", expanded=False):
    subsampling = st.selectbox(
        "Subsampling / partial filter", list(SUBSAMPLING_OPTIONS), index=0,
        help="Guidance section 13. Omit the term entirely if the full filter was scanned.",
    )
    st.caption(SUBSAMPLING_OPTIONS[subsampling][1])

    st.markdown("**Counting / raw image mass**")
    count_mode = st.radio(
        "Counting uncertainty from", ["Poisson on effective N", "Fixed RSD"],
        index=0, horizontal=True, label_visibility="collapsed",
    )
    if count_mode == "Poisson on effective N":
        n_eff = st.number_input(
            "Effective particle number N_eff", min_value=1.0, value=100.0, step=10.0,
            help="Kish effective sample size for mass, (sum m)^2 / sum m^2. Equals the "
                 "particle count when masses are equal, and falls towards 1 when a few "
                 "large particles carry the mass.",
        )
        ftir_count_u, ftir_n_eff = None, n_eff
        st.caption(f"u_rel = 1/sqrt(N_eff) = {100 * poisson_u_rel(n_eff):.2f}%")
    else:
        ftir_count_u = st.number_input(
            "Counting RSD (%)", min_value=0.0, value=10.0, step=0.5) / 100
        ftir_n_eff = None

    st.markdown("**Blank correction**")
    blank_mode = st.radio(
        "Blank uncertainty from", ["Procedural blanks", "Fixed RSD"],
        index=1, horizontal=True, label_visibility="collapsed",
    )
    ftir_blank_from, ftir_blank_u = None, 0.05
    if blank_mode == "Procedural blanks":
        c1, c2 = st.columns(2)
        m_s = c1.number_input("Sample signal M_s", min_value=0.0, value=1000.0)
        m_b = c2.number_input("Mean blank M_b", min_value=0.0, value=100.0)
        sd_b = c1.number_input("Blank SD", min_value=0.0, value=40.0)
        n_b = int(c2.number_input("n blanks", min_value=1, value=5, step=1))
        try:
            ftir_blank_from = dict(sample_signal=m_s, blank_mean=m_b, blank_sd=sd_b, n_blanks=n_b)
            st.caption(f"u_rel = u(B_bar)/(M_s - M_b) = {100 * blank_u_rel(**ftir_blank_from):.2f}%")
        except ValueError as exc:
            st.error(str(exc))
            ftir_blank_from = None
    else:
        ftir_blank_u = st.number_input(
            "Blank RSD (%)", min_value=0.0, value=5.0, step=0.5) / 100

    ftir_id_u = st.number_input(
        "FTIR polymer identification RSD (%)", min_value=0.0, value=5.0, step=0.5,
        help="Provisional. Guidance section 12 asks for a validated confusion matrix "
             "instead of a generic >95%-correct claim.") / 100

    st.markdown("**2D-to-3D mass model, shape mixture**")
    st.caption(
        "Guidance sections 14 and 17: the 0.9% fragment error must not be applied "
        "to fibres, films, foams or pellets. Enter the MASS fraction per shape class."
    )
    shape_fracs, shape_us = {}, {}
    for shape, default_u in SHAPE_MODEL_U_REL.items():
        c1, c2 = st.columns([1, 1])
        frac = c1.number_input(
            f"{shape} mass fraction", min_value=0.0, max_value=1.0,
            value=1.0 if shape == "fragment" else 0.0, step=0.05, key=f"f_{shape}")
        u_s = c2.number_input(
            f"{shape} model RSD (%)", min_value=0.0,
            value=100 * default_u, step=0.5, key=f"u_{shape}") / 100
        if frac > 0:
            shape_fracs[shape] = frac
        shape_us[shape] = u_s
    total_frac = sum(shape_fracs.values())
    if not math.isclose(total_frac, 1.0, abs_tol=1e-6):
        st.warning(f"Shape mass fractions sum to {total_frac:.3f}; they will be renormalised.")
        shape_fracs = {s: v / total_frac for s, v in shape_fracs.items()} if total_frac > 0 else {"fragment": 1.0}

    c1, c2 = st.columns(2)
    ftir_fcov = c1.number_input(
        "f_cov (FTIR)", min_value=0.01, max_value=1.0, value=0.89, step=0.01)
    ftir_fcov_u = c2.number_input(
        "u(f_cov) absolute", min_value=0.0, max_value=0.9, value=0.105, step=0.005,
        help="ABSOLUTE standard uncertainty. The relative contribution is u/f_cov.")
    st.caption(f"u_rel(f_cov) = {100 * ftir_fcov_u / ftir_fcov:.2f}%")

with st.sidebar.expander("Thermal workflow", expanded=False):
    pyrolysis = st.selectbox("Pyrolysis / loading", list(PYROLYSIS_OPTIONS), index=0)
    recovery_mode = st.radio(
        "Extraction/transfer recovery", ["point", "range"], index=0, horizontal=True,
        help="'point' uses the datasheet's 70% +/- 4.2%; 'range' derives a rectangular "
             "standard uncertainty from the Xu et al. 2023 span 60.7-79.1%.",
    )
    mismatch_mode = st.radio(
        "Polymer-standard mismatch as", ["Relative SD", "Factor-of-error"],
        index=0, horizontal=True,
        help="Guidance section 15.4: a factor-of-k error is a multiplicative interval, "
             "not a symmetric RSD. Use the lognormal conversion for factor inputs.",
    )
    if mismatch_mode == "Relative SD":
        mismatch_u = st.number_input(
            "Polymer-standard mismatch RSD (%)", min_value=0.0, value=20.0, step=1.0) / 100
    else:
        k_factor = st.number_input(
            "Factor k at 95% coverage", min_value=1.01, value=1.5, step=0.05)
        mismatch_u = u_rel_from_factor(k_factor)
        st.caption(f"lognormal u_rel = sqrt(exp(sigma^2) - 1) = {100 * mismatch_u:.2f}%")

    st.markdown("**Polymer coverage completeness**")
    c1, c2 = st.columns(2)
    th_lo = c1.number_input("f_cov low", min_value=0.01, max_value=1.0, value=0.75, step=0.01)
    th_hi = c2.number_input("f_cov high", min_value=0.01, max_value=1.0, value=0.90, step=0.01)
    th_dist = st.selectbox(
        "Range interpreted as", ["rectangular", "triangular", "normal95", "normal1sd"], index=0)
    if th_hi <= th_lo:
        st.error("f_cov high must exceed f_cov low.")
        th_lo, th_hi = 0.75, 0.90
    _v, _u = u_rel_from_range(th_lo, th_hi, th_dist)
    st.caption(f"f_cov = {_v:.3f}, u_rel = {100 * _u:.2f}%")

with st.sidebar.expander("Number-based endpoints", expanded=False):
    include_number = st.checkbox(
        "Add uFTIR number-based endpoint", value=True,
        help="Adds an extra endpoint reporting particle NUMBER concentration "
             "alongside the existing MASS endpoint, using image-derived "
             "particle counts directly. There is no thermal number-based "
             "endpoint: thermal/Py-GC-MS methods never image individual "
             "particles, so a particle count from that workflow would only "
             "ever be a modelled scenario, not a measurement.",
    )
    st.markdown("**uFTIR — particle counting**")
    ftir_num_count_mode = st.radio(
        "Counting uncertainty from", ["Poisson on raw N", "Fixed RSD"],
        index=0, horizontal=True, label_visibility="collapsed", key="ftir_num_count_mode",
    )
    if ftir_num_count_mode == "Poisson on raw N":
        ftir_n_particles = st.number_input(
            "Blank-corrected particle count N", min_value=1.0, value=400.0, step=10.0,
            help="Every particle is weighted equally for a NUMBER endpoint, so "
                 "N_eff = N here (contrast the Kish effective N used for mass).",
        )
        ftir_num_count_u = None
        st.caption(f"u_rel = 1/sqrt(N) = {100 * poisson_u_rel(ftir_n_particles):.2f}%")
    else:
        ftir_num_count_u = st.number_input(
            "Counting RSD (%)", min_value=0.0, value=10.0, step=0.5,
            key="ftir_num_count_rsd") / 100
        ftir_n_particles = None


# ---------------------------------------------------------------------------
# Build workflows
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def _build(_cfg: dict):
    ftir = build_ftir_workflow(
        subsampling=_cfg["subsampling"],
        shape_mass_fractions=_cfg["shape_fracs"],
        shape_u_rel=_cfg["shape_us"],
        counting_u_rel=_cfg["ftir_count_u"],
        n_effective_particles=_cfg["ftir_n_eff"],
        blank_u_rel_value=_cfg["ftir_blank_u"],
        blank_from=_cfg["ftir_blank_from"],
        id_u_rel=_cfg["ftir_id_u"],
        f_cov=_cfg["ftir_fcov"],
        f_cov_u_abs=_cfg["ftir_fcov_u"],
    )
    thermal = build_thermal_workflow(
        pyrolysis=_cfg["pyrolysis"],
        recovery_mode=_cfg["recovery_mode"],
        standard_mismatch_u_rel=_cfg["mismatch_u"],
        f_cov_range=(_cfg["th_lo"], _cfg["th_hi"]),
        f_cov_dist=_cfg["th_dist"],
    )
    result = {"FTIR": ftir, "Thermal": thermal}
    if _cfg["include_number"]:
        result["FTIR (number)"] = build_ftir_number_workflow(
            subsampling=_cfg["subsampling"],
            counting_u_rel=_cfg["ftir_num_count_u"],
            n_particles=_cfg["ftir_n_particles"],
            blank_u_rel_value=_cfg["ftir_blank_u"],
            blank_from=_cfg["ftir_blank_from"],
            id_u_rel=_cfg["ftir_id_u"],
        )
    return result


cfg = dict(
    subsampling=subsampling, shape_fracs=shape_fracs, shape_us=shape_us,
    ftir_count_u=ftir_count_u, ftir_n_eff=ftir_n_eff,
    ftir_blank_u=ftir_blank_u, ftir_blank_from=ftir_blank_from, ftir_id_u=ftir_id_u,
    ftir_fcov=ftir_fcov, ftir_fcov_u=ftir_fcov_u,
    pyrolysis=pyrolysis, recovery_mode=recovery_mode, mismatch_u=mismatch_u,
    th_lo=th_lo, th_hi=th_hi, th_dist=th_dist,
    include_number=include_number,
    ftir_num_count_u=ftir_num_count_u, ftir_n_particles=ftir_n_particles,
)
workflows = _build(cfg)

scenario_label = "With sediment-box sampling" if include_sediment else "Without sediment-box sampling"
gum = {key: propagate_gum(wf, include_sediment, scenario=scenario_label, k=k)
       for key, wf in workflows.items()}

mc = {}
if run_mc:
    with st.spinner(f"Running {n_draws:,} Monte Carlo draws per workflow..."):
        mc = {key: propagate_mc(wf, include_sediment, n_draws=int(n_draws),
                                seed=int(seed), scenario=scenario_label)
              for key, wf in workflows.items()}


# ---------------------------------------------------------------------------
# Header and headline metrics
# ---------------------------------------------------------------------------

st.title("Microplastic total-mass uncertainty")
st.markdown(
    f"**Scenario: {scenario_label}.** Estimated total mass is "
    r"$C_{\mathrm{total}} = C_{\mathrm{targeted}} / f_{\mathrm{cov}}$, "
    "and relative standard uncertainties are combined as "
    r"$u_{c,\mathrm{rel}}^2 = \sum_i (c_i u_{\mathrm{rel},i})^2$ "
    "with explicit sensitivity coefficients $c_i$."
)

cols = st.columns(len(workflows))
for col, (key, wf) in zip(cols, workflows.items()):
    g = gum[key]
    with col:
        st.subheader(wf.name)
        c1, c2, c3 = st.columns(3)
        c1.metric("u_rel", f"{100 * g.u_rel:.1f}%")
        c2.metric(f"U (k={g.k:g})", f"{100 * g.U_rel:.1f}%")
        c3.metric("f_cov", f"{g.f_cov:.3f}")
        st.caption(f"Dominant source: **{g.top_contributor}** "
                   f"({100 * g.variance_contributions[g.top_contributor]:.1f}% of variance)")
        share = g.provisional_share
        (st.warning if share > 0.5 else st.info)(
            f"{100 * share:.0f}% of the variance still comes from provisional "
            "scenario values rather than laboratory validation data."
        )

tab_budget, tab_rank, tab_mc, tab_compare, tab_inputs = st.tabs(
    ["Uncertainty budget", "Contribution ranking", "GUM vs Monte Carlo",
     "Scenario comparison", "Inputs and traceability"]
)


# ---------------------------------------------------------------------------
# Tab 1: per-term budget tables
# ---------------------------------------------------------------------------

with tab_budget:
    for key, wf in workflows.items():
        st.markdown(f"### {wf.name}")
        df = pd.DataFrame(budget_table(wf, gum[key]))
        styled = df.drop(columns=["Source"]).style.format({
            "u_rel input (%)": "{:.2f}",
            "Sensitivity |c x/y|": "{:.2f}",
            "Contribution (%)": "{:.2f}",
            "Variance contribution (%)": "{:.2f}",
        })
        if _HAS_MATPLOTLIB:
            styled = styled.background_gradient(
                subset=["Variance contribution (%)"], cmap="Oranges")
        st.dataframe(styled, use_container_width=True, hide_index=True)

        by_group = (df.groupby("Group")["Variance contribution (%)"]
                      .sum().sort_values(ascending=False)
                      .rename("share").reset_index())
        st.caption("Variance by group: " + " · ".join(
            f"{row.Group} {row.share:.1f}%" for row in by_group.itertuples()))


# ---------------------------------------------------------------------------
# Tab 2: variance-based contribution ranking
# ---------------------------------------------------------------------------

with tab_rank:
    st.markdown(
        "Contributions are **variance-based** "
        r"($(c_i u_i)^2 / u_c^2$), not linear fractions of the summed absolute "
        "uncertainties. Under variance accounting the dominant source becomes more "
        "dominant, and the ranking can change."
    )

    def _variance_frame(include_box: bool) -> pd.DataFrame:
        rows = []
        for key, wf in workflows.items():
            g = propagate_gum(
                wf, include_box,
                scenario="With sediment-box sampling" if include_box
                else "Without sediment-box sampling",
                k=k,
            )
            for name, v in g.variance_contributions.items():
                rows.append({"Workflow": wf.name, "Error source": name,
                             "Variance contribution (%)": 100 * v})
        return pd.DataFrame(rows)

    dfr_with = _variance_frame(True)
    dfr_without = _variance_frame(False)

    fig_with = px.bar(
        dfr_with, x="Workflow", y="Variance contribution (%)", color="Error source",
        title="Variance contributions — With sediment-box sampling", height=620,
    )
    fig_with.update_layout(legend=dict(orientation="v", x=1.02, y=1))
    st.plotly_chart(fig_with, use_container_width=True)

    fig_without = px.bar(
        dfr_without, x="Workflow", y="Variance contribution (%)", color="Error source",
        title="Variance contributions — Without sediment-box sampling", height=620,
    )
    fig_without.update_layout(legend=dict(orientation="v", x=1.02, y=1))
    st.plotly_chart(fig_without, use_container_width=True)

    if run_mc:
        st.markdown("#### First-order GUM variance share vs Sobol indices")
        st.caption(
            "For a nearly linear model the two agree. Divergence, or a total-order "
            "index well above the first-order index, means the term is large enough "
            "for the model to behave non-linearly and Monte Carlo should be preferred."
        )
        rows = []
        for key, wf in workflows.items():
            m = mc[key]
            for name, v in gum[key].variance_contributions.items():
                rows.append({
                    "Workflow": wf.name, "Error source": name,
                    "GUM variance share (%)": 100 * v,
                    "Sobol S1 (%)": 100 * m.sobol_first.get(name, float("nan")),
                    "Sobol S_T (%)": 100 * m.sobol_total.get(name, float("nan")),
                })
        st.dataframe(
            pd.DataFrame(rows).sort_values(
                ["Workflow", "GUM variance share (%)"], ascending=[True, False]
            ).style.format({c: "{:.2f}" for c in
                            ["GUM variance share (%)", "Sobol S1 (%)", "Sobol S_T (%)"]}),
            use_container_width=True, hide_index=True,
        )


# ---------------------------------------------------------------------------
# Tab 3: GUM vs Monte Carlo
# ---------------------------------------------------------------------------

with tab_mc:
    if not run_mc:
        st.info("Enable Monte Carlo propagation in the sidebar.")
    else:
        st.markdown(
            "Monte Carlo (JCGM 101) is preferred when uncertainty is multiplicative, "
            "counts are low, factor-of-error inputs are used, or mass is dominated by "
            "a few large particles. The sediment-box efficiency is the clearest case: "
            "it enters as a divisor with a 44% relative uncertainty, so the distribution "
            "of the result is strongly right-skewed and a symmetric $y \\pm ku_c$ "
            "interval misrepresents both tails."
        )
        rows = []
        for key, wf in workflows.items():
            m, g = mc[key], gum[key]
            rows.append({
                "Workflow": wf.name,
                "C_total (nominal)": wf.c_total,
                "GUM u_rel (%)": 100 * g.u_rel,
                "MC u_rel (%)": 100 * m.u_rel,
                "GUM interval low": wf.c_total - g.U_rel * wf.c_total,
                "GUM interval high": wf.c_total + g.U_rel * wf.c_total,
                "MC 2.5th pct": m.p2_5,
                "MC 97.5th pct": m.p97_5,
                "MC median": m.median,
                "Skewness": m.skewness,
            })
        dfm = pd.DataFrame(rows)
        st.dataframe(
            dfm.style.format({c: "{:.3f}" for c in dfm.columns if c != "Workflow"}),
            use_container_width=True, hide_index=True,
        )

        fig = go.Figure()
        for i, r in enumerate(rows):
            colour = ACCENT.get(r["Workflow"], "#666")
            fig.add_trace(go.Scatter(
                x=[r["GUM interval low"], r["GUM interval high"]], y=[i + 0.15] * 2,
                mode="lines+markers", name=f"{r['Workflow']} — GUM k={k:g}",
                line=dict(color=colour, width=10), opacity=0.45,
            ))
            fig.add_trace(go.Scatter(
                x=[r["MC 2.5th pct"], r["MC 97.5th pct"]], y=[i - 0.15] * 2,
                mode="lines+markers", name=f"{r['Workflow']} — MC 95%",
                line=dict(color=colour, width=10),
            ))
            fig.add_trace(go.Scatter(
                x=[r["C_total (nominal)"]], y=[i], mode="markers",
                marker=dict(color="black", size=11, symbol="diamond"),
                name=f"{r['Workflow']} — nominal", showlegend=False,
            ))
        fig.update_layout(
            title="Coverage intervals for estimated total microplastic mass",
            xaxis_title="Estimated total mass (illustrative units)",
            yaxis=dict(tickmode="array", tickvals=list(range(len(rows))),
                       ticktext=[r["Workflow"] for r in rows]),
            height=380,
        )
        st.plotly_chart(fig, use_container_width=True)

        if any(r["GUM interval low"] < 0 for r in rows):
            st.warning(
                "A symmetric GUM interval extends below zero, which is physically "
                "impossible for a mass concentration. Report the Monte Carlo "
                "percentile interval instead (guidance section 19.3)."
            )


# ---------------------------------------------------------------------------
# Tab 4: scenario comparison
# ---------------------------------------------------------------------------

with tab_compare:
    st.markdown(
        "The with/without sediment-box pair separates the sampling question from the "
        "**downstream analytical uncertainty budget**, which is where the two "
        "workflows can actually be compared."
    )
    all_gum = []
    for key, wf in workflows.items():
        for inc, label in ((True, "With sediment-box sampling"),
                           (False, "Without sediment-box sampling")):
            all_gum.append(propagate_gum(wf, inc, scenario=label, k=k))
    dfs = pd.DataFrame(scenario_table(all_gum))
    st.dataframe(
        dfs.style.format({
            "f_cov": "{:.3f}", "C_targeted": "{:.3f}", "C_total": "{:.3f}",
            "u_rel (%)": "{:.2f}", "U_rel k=2 (%)": "{:.2f}", "U_abs k=2": "{:.3f}",
            "Variance from provisional inputs (%)": "{:.0f}",
        }),
        use_container_width=True, hide_index=True,
    )

    fig = px.bar(
        dfs, x="Workflow", y="u_rel (%)", color="Scenario", barmode="group",
        title="Relative standard uncertainty by scenario", height=420,
        text=dfs["u_rel (%)"].map("{:.1f}%".format),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.download_button(
        "Download scenario summary (CSV)",
        dfs.to_csv(index=False).encode("utf-8"),
        file_name="uncertainty_scenario_summary.csv", mime="text/csv",
    )


# ---------------------------------------------------------------------------
# Tab 5: inputs and traceability
# ---------------------------------------------------------------------------

with tab_inputs:
    st.markdown(
        "Every term carries its evidence source and a **provisional** flag. "
        "Provisional terms are scenario values, not laboratory validation data, and "
        "must be replaced before the budget is presented as a final result."
    )
    rows = []
    for key, wf in workflows.items():
        for t in wf.active_terms(True):
            rows.append({
                "Workflow": wf.name, "Error source": t.name, "Symbol": t.symbol,
                "Group": t.group, "u_rel (%)": 100 * t.u_rel,
                "Distribution": t.dist, "Sensitivity": t.c,
                "Optional": t.scenario_optional, "Provisional": t.provisional,
                "Source": t.source, "Note": t.note,
            })
    dfi = pd.DataFrame(rows)
    st.dataframe(
        dfi.style.format({"u_rel (%)": "{:.2f}", "Sensitivity": "{:.2f}"}),
        use_container_width=True, hide_index=True,
    )
    st.download_button(
        "Download input datasheet (CSV)",
        dfi.to_csv(index=False).encode("utf-8"),
        file_name="uncertainty_inputs_used.csv", mime="text/csv",
    )

    st.markdown("#### Still outstanding")
    st.markdown(
        """
- **Field representativeness / spatial-temporal variability** is deliberately outside
  this budget. State that explicitly rather than letting it hide inside analytical precision.
- **FTIR classification** needs a validated confusion matrix by polymer and size class
  (`classification_u_rel_from_confusion` in `mp_uncertainty.py` accepts one).
- **Thermal calibration** should be decomposed into slope, intercept and residual terms
  with their covariance, rather than a single pooled repeatability RSD.
- **LOD/LOQ censored data** are not yet handled; blanks approaching the sample signal
  need a censored or probabilistic treatment, not truncation at zero.
- **Correlations between error sources** are assumed zero. `Workflow.correlations`
  accepts a correlation dictionary if that assumption is relaxed.
- **Shape-specific mass-model errors** other than fragments are placeholders pending
  the Chen et al. (2024) shape table.
"""
    )
