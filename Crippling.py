"""
Crippling Stress Analysis Tool — Streamlit Web Application
==========================================================
Web-based aerospace structural analysis tool implementing:
  • Niu Method (Airframe Structural Design, Section 5.3)
  • Needham Method (Bruhn Section C7.2 & Needham, 1954)
  • Gerard Method (Bruhn Sections C7.4, C7.6 & Gerard, 1958)
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

import diagrams
import solver

# =============================================================================
# PAGE CONFIGURATION & STYLING
# =============================================================================

st.set_page_config(
    page_title="Crippling Stress Analysis Tool",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #FFFFFF;
    }
    .app-header {
        background: linear-gradient(135deg, #102A43 0%, #1565C0 100%);
        padding: 1.25rem 1.6rem;
        border-radius: 12px;
        color: #FFFFFF;
        margin-bottom: 1.1rem;
        box-shadow: 0 4px 14px rgba(16, 42, 67, 0.12);
    }
    .app-header h1 {
        margin: 0;
        font-size: 1.65rem;
        font-weight: 700;
        letter-spacing: 0.3px;
        color: #FFFFFF;
    }
    .app-header p {
        margin: 0.35rem 0 0 0;
        font-size: 0.94rem;
        color: #DBEAFE;
    }
    .section-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1.05rem 1.2rem;
        margin-bottom: 0.9rem;
    }
    .formula-box {
        background-color: #F8FAFC;
        border-left: 4px solid #1565C0;
        border-top: 1px solid #E2E8F0;
        border-right: 1px solid #E2E8F0;
        border-bottom: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 0.85rem 1.1rem;
        margin: 0.5rem 0 0.9rem 0;
    }
    .result-banner {
        background: linear-gradient(135deg, #ECFDF5 0%, #F0FDF4 100%);
        border: 1.5px solid #86EFAC;
        border-radius: 10px;
        padding: 0.95rem 1.2rem;
        margin: 0.6rem 0;
    }
    .result-banner-title {
        font-size: 0.86rem;
        font-weight: 600;
        color: #166534;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .result-banner-val {
        font-size: 1.85rem;
        font-weight: 800;
        color: #14532D;
        margin-top: 0.1rem;
    }
    div[data-testid="stMetric"] {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 9px;
        padding: 0.7rem 0.9rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        border-bottom: 2px solid #E2E8F0;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 0.65rem 1.15rem;
        font-weight: 600;
        border-radius: 8px 8px 0 0;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# =============================================================================
# CACHED STATIC ENGINEERING GUIDE DIAGRAMS (300 DPI)
# =============================================================================

@st.cache_data(show_spinner=False)
def get_niu_breakdown_png() -> bytes:
    return diagrams.fig_to_png_bytes(diagrams.draw_niu_breakdown(), dpi=260)


@st.cache_data(show_spinner=False)
def get_needham_guide_png() -> bytes:
    return diagrams.fig_to_png_bytes(diagrams.draw_needham_guide(), dpi=260)


@st.cache_data(show_spinner=False)
def get_gerard_g_guide_png() -> bytes:
    return diagrams.fig_to_png_bytes(diagrams.draw_gerard_g_guide(), dpi=260)


# =============================================================================
# DEFAULT SESSION STATE & WORKED EXAMPLES
# =============================================================================

def _init_state():
    defaults: Dict[str, Any] = {
        # Niu state
        "niu_material": "7075-T6 Extrusion",
        "niu_fcy": 70.0,
        "niu_df": pd.DataFrame([
            {"Edge Type": "One Edge Free", "b (in)": 0.75, "t (in)": 0.063},
            {"Edge Type": "No Edge Free", "b (in)": 1.50, "t (in)": 0.063},
            {"Edge Type": "One Edge Free", "b (in)": 0.75, "t (in)": 0.063},
        ]),
        "niu_editor_key": 0,

        # Needham state
        "needham_E": 10500.0,
        "needham_fcy": 66.0,
        "needham_area_weight": True,
        "needham_df": pd.DataFrame([
            {"Edge Condition": "One Edge Free", "a (in)": 0.75, "b (in)": 0.75, "t (in)": 0.050},
            {"Edge Condition": "One Edge Free", "a (in)": 0.75, "b (in)": 0.75, "t (in)": 0.050},
        ]),
        "needham_editor_key": 0,

        # Gerard state
        "gerard_section": "2 Corner Sections (Zee, J, Channels)",
        "gerard_g": 2.0,
        "gerard_A": 0.22,
        "gerard_t": 0.063,
        "gerard_E": 10500.0,
        "gerard_fcy": 70.0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


def _apply_imported_project(data: Dict[str, Any]):
    method = data.get("method", "")
    if method == "Niu":
        if data.get("material") in solver.NIU_CHART_DATA:
            st.session_state["niu_material"] = data["material"]
        if data.get("fcy"):
            st.session_state["niu_fcy"] = float(data["fcy"])
        segs = data.get("segments", [])
        if segs:
            st.session_state["niu_df"] = pd.DataFrame([
                {
                    "Edge Type": "One Edge Free" if "One" in s["edge"] else "No Edge Free",
                    "b (in)": float(s["b"]),
                    "t (in)": float(s["t"]),
                }
                for s in segs
            ])
            st.session_state["niu_editor_key"] += 1
        return "Niu Method"

    if method == "Needham":
        if data.get("E"):
            st.session_state["needham_E"] = float(data["E"])
        if data.get("fcy"):
            st.session_state["needham_fcy"] = float(data["fcy"])
        units = data.get("units", [])
        if units:
            st.session_state["needham_df"] = pd.DataFrame([
                {
                    "Edge Condition": u["edge"],
                    "a (in)": float(u["a"]),
                    "b (in)": float(u["b"]),
                    "t (in)": float(u["t"]),
                }
                for u in units
            ])
            st.session_state["needham_editor_key"] += 1
        return "Needham Method"

    if method == "Gerard":
        if data.get("section_type") in solver.GERARD_CONFIG:
            st.session_state["gerard_section"] = data["section_type"]
        if data.get("g") is not None:
            st.session_state["gerard_g"] = float(data["g"])
        if data.get("A"):
            st.session_state["gerard_A"] = float(data["A"])
        if data.get("t"):
            st.session_state["gerard_t"] = float(data["t"])
        if data.get("E"):
            st.session_state["gerard_E"] = float(data["E"])
        if data.get("fcy"):
            st.session_state["gerard_fcy"] = float(data["fcy"])
        return "Gerard Method"

    raise ValueError("Unsupported project method.")


# =============================================================================
# HEADER & SIDEBAR
# =============================================================================

st.markdown(
    """
    <div class="app-header">
        <h1>✈️ Crippling Stress Analysis Tool</h1>
        <p>Aerospace Thin-Walled Compression Member Analysis &nbsp;·&nbsp; Niu (Sec. 5.3) &nbsp;|&nbsp; Needham (Bruhn C7.2) &nbsp;|&nbsp; Gerard (Bruhn C7.4 / C7.6)</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### 📂 Project Import / Reset")
    uploaded = st.file_uploader(
        "Import Saved Project (.json or legacy .txt)",
        type=["json", "txt"],
        help="Load a JSON project exported from this web app or a TXT report saved from the desktop Tkinter tool.",
    )
    if uploaded is not None:
        file_sig = f"{uploaded.name}_{uploaded.size}"
        if st.session_state.get("_last_loaded_file") != file_sig:
            try:
                raw_text = uploaded.getvalue().decode("utf-8", errors="replace")
                parsed = solver.parse_legacy_txt_project(raw_text)
                loaded_tab = _apply_imported_project(parsed)
                st.session_state["_last_loaded_file"] = file_sig
                st.success(f"Loaded **{loaded_tab}** data from `{uploaded.name}`.")
            except Exception as exc:
                st.error(f"Could not parse file: {exc}")

    if st.button("🔄 Reset All Inputs to Defaults", use_container_width=True):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()

    st.divider()
    st.markdown("### 🧭 Quick Method Selector")
    st.markdown(
        """
        - **Niu Method**: Best for **extruded or formed aluminum** sections broken into flat elements ($b_i, t_i$) with known alloy curves.
        - **Needham Method**: Best for **formed sheet-metal** sections decomposed into **basic angle units** ($a, b, t$) with any $E, F_{cy}$.
        - **Gerard Method**: Best for **whole cross-sections** using total area $A$, thickness $t$, and the section cut/flange factor $g$.
        """
    )
    st.divider()
    st.caption("Units: Length in **in**, Area in **in²**, Stress & Modulus in **ksi**.")


# =============================================================================
# MAIN TABS
# =============================================================================

tab_niu, tab_needham, tab_gerard, tab_ref = st.tabs([
    "📐 1. Niu Method",
    "📏 2. Needham Method",
    "📊 3. Gerard Method",
    "📚 4. Formulas & Reference",
])


# -----------------------------------------------------------------------------
# TAB 1: NIU METHOD
# -----------------------------------------------------------------------------
with tab_niu:
    st.markdown("#### Niu Segment-by-Segment Crippling Analysis")
    st.caption("Reference: M. C.-Y. Niu, *Airframe Structural Design*, Section 5.3 (Figures 5.3.2 & 5.3.3).")

    # Worked example presets
    p_col1, p_col2, p_col3, p_col4 = st.columns([1.3, 1.3, 1.3, 2.0])
    with p_col1:
        if st.button("Load Example: Extruded Z", use_container_width=True, key="niu_ex_z"):
            st.session_state["niu_material"] = "7075-T6 Extrusion"
            st.session_state["niu_fcy"] = 70.0
            st.session_state["niu_df"] = pd.DataFrame([
                {"Edge Type": "One Edge Free", "b (in)": 0.75, "t (in)": 0.063},
                {"Edge Type": "No Edge Free", "b (in)": 1.50, "t (in)": 0.063},
                {"Edge Type": "One Edge Free", "b (in)": 0.75, "t (in)": 0.063},
            ])
            st.session_state["niu_editor_key"] += 1
            st.rerun()
    with p_col2:
        if st.button("Load Example: Extruded J-Lip", use_container_width=True, key="niu_ex_j"):
            st.session_state["niu_material"] = "2024-T3 or T4 Extrusion"
            st.session_state["niu_fcy"] = 38.0
            st.session_state["niu_df"] = pd.DataFrame([
                {"Edge Type": "One Edge Free", "b (in)": 0.65, "t (in)": 0.090},
                {"Edge Type": "One Edge Free", "b (in)": 0.85, "t (in)": 0.050},
                {"Edge Type": "No Edge Free", "b (in)": 1.80, "t (in)": 0.063},
                {"Edge Type": "No Edge Free", "b (in)": 0.60, "t (in)": 0.063},
                {"Edge Type": "One Edge Free", "b (in)": 0.35, "t (in)": 0.063},
            ])
            st.session_state["niu_editor_key"] += 1
            st.rerun()
    with p_col3:
        if st.button("Load Example: Formed Channel", use_container_width=True, key="niu_ex_ch"):
            st.session_state["niu_material"] = "2024-T3 Clad Sheet and Plates"
            st.session_state["niu_fcy"] = 37.0
            st.session_state["niu_df"] = pd.DataFrame([
                {"Edge Type": "One Edge Free", "b (in)": 0.60, "t (in)": 0.040},
                {"Edge Type": "No Edge Free", "b (in)": 1.40, "t (in)": 0.040},
                {"Edge Type": "One Edge Free", "b (in)": 0.60, "t (in)": 0.040},
            ])
            st.session_state["niu_editor_key"] += 1
            st.rerun()

    col_left, col_right = st.columns([1.05, 1.0], gap="large")

    with col_left:
        st.markdown("##### 1. Material & Compressive Yield Stress")
        mat_options = list(solver.NIU_CHART_DATA.keys())
        mat_idx = mat_options.index(st.session_state["niu_material"])
        sel_mat = st.selectbox(
            "Material & Manufacturing Form",
            options=mat_options,
            index=mat_idx,
            key="niu_mat_select",
        )
        if sel_mat != st.session_state["niu_material"]:
            st.session_state["niu_material"] = sel_mat
            st.session_state["niu_fcy"] = solver.NIU_CHART_DATA[sel_mat]["default_fcy"]

        fcy_col1, fcy_col2 = st.columns([1.4, 1.0])
        with fcy_col1:
            niu_fcy = st.number_input(
                "Compressive Yield Stress, Fcy (ksi)",
                min_value=1.0,
                max_value=300.0,
                value=float(st.session_state["niu_fcy"]),
                step=0.5,
                format="%.2f",
                help="Acts as the upper stress cap (plateau cut-off). Override with MMPDS A/B-basis Fcy as needed.",
            )
            st.session_state["niu_fcy"] = niu_fcy
        with fcy_col2:
            def_fcy = solver.NIU_CHART_DATA[sel_mat]["default_fcy"]
            st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
            if st.button(f"Use Chart Fcy ({def_fcy:.0f} ksi)", use_container_width=True):
                st.session_state["niu_fcy"] = def_fcy
                st.rerun()

        st.markdown("##### 2. Segment Breakdown Table")
        st.caption("Add or delete rows directly using the table controls (`+` at bottom or select rows to delete).")
        edited_niu = st.data_editor(
            st.session_state["niu_df"],
            key=f"niu_table_{st.session_state['niu_editor_key']}",
            num_rows="dynamic",
            use_container_width=True,
            hide_index=False,
            column_config={
                "Edge Type": st.column_config.SelectboxColumn(
                    "Edge Type",
                    options=["One Edge Free", "No Edge Free"],
                    required=True,
                    default="One Edge Free",
                ),
                "b (in)": st.column_config.NumberColumn(
                    "b (in)", min_value=0.001, max_value=100.0, step=0.05, format="%.4f", required=True
                ),
                "t (in)": st.column_config.NumberColumn(
                    "t (in)", min_value=0.001, max_value=10.0, step=0.005, format="%.4f", required=True
                ),
            },
        )

    with col_right:
        st.markdown("##### Segment Geometry Guide ($b_i, t_i$)")
        st.image(
            get_niu_breakdown_png(),
            caption="Typical segment breakdown for Extruded (left) and Formed Sheet (right) sections.",
            use_container_width=True,
        )
        with st.container():
            st.markdown('<div class="formula-box">', unsafe_allow_html=True)
            st.markdown("**Governing Equation (Area-Weighted Section Crippling Stress):**")
            st.latex(
                r"F_{cc} = \frac{b_1 t_1 F_{cc1} + b_2 t_2 F_{cc2} + \cdots + b_n t_n F_{ccn}}{b_1 t_1 + b_2 t_2 + \cdots + b_n t_n} = \frac{\sum_{i=1}^{n} b_i t_i F_{cci}}{\sum_{i=1}^{n} b_i t_i}"
            )
            st.markdown("</div>", unsafe_allow_html=True)

    # Live Calculation for Niu
    st.divider()
    st.markdown("##### 3. Calculation Results & Interactive Chart")

    clean_niu_rows = edited_niu.dropna(subset=["Edge Type", "b (in)", "t (in)"])
    if len(clean_niu_rows) == 0:
        st.info("Enter at least one valid segment (b > 0 and t > 0) in the table above to calculate $F_{cc}$.")
    else:
        try:
            seg_dicts = [
                {"edge": r["Edge Type"], "b": float(r["b (in)"]), "t": float(r["t (in)"])}
                for _, r in clean_niu_rows.iterrows()
            ]
            niu_res = solver.solve_niu(sel_mat, niu_fcy, seg_dicts)

            # KPI Banner & Metrics
            m1, m2, m3 = st.columns([1.4, 1.0, 1.0])
            with m1:
                st.markdown(
                    f"""
                    <div class="result-banner">
                        <div class="result-banner-title">Total Section Crippling Stress (Niu)</div>
                        <div class="result-banner-val">Fcc = {niu_res.fcc_total:.2f} ksi</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with m2:
                st.metric("Total Cross-Section Area", f"{niu_res.total_area:.4f} in²")
            with m3:
                st.metric("Crippling Load Capacity (Pcc)", f"{niu_res.total_load_contrib:.2f} kips")

            for w in niu_res.warnings:
                st.warning(w)

            # Segment-by-segment results table
            res_df = pd.DataFrame([
                {
                    "Seg #": f"#{s.index}",
                    "Edge Type": s.edge,
                    "b (in)": round(s.b, 4),
                    "t (in)": round(s.t, 4),
                    "b/t": round(s.bt, 2),
                    "Area Ai (in²)": round(s.area, 4),
                    "Fcc,i (ksi)": round(s.fcc, 2),
                    "Ai · Fcc,i (kips)": round(s.load_contrib, 3),
                    "Regime": s.status,
                }
                for s in niu_res.segments
            ])
            st.dataframe(res_df, use_container_width=True, hide_index=True)

            # High-res live chart with operating points
            niu_fig = diagrams.draw_niu_chart(solver.NIU_CHART_DATA[sel_mat]["form"], niu_res)
            niu_chart_png = diagrams.fig_to_png_bytes(niu_fig, dpi=260)
            st.image(
                niu_chart_png,
                caption=f"Interactive Niu Crippling Chart — {sel_mat} with plotted segment operating points.",
                use_container_width=True,
            )

            # Export buttons
            e1, e2, e3 = st.columns(3)
            with e1:
                st.download_button(
                    "📄 Download TXT Report",
                    data=solver.format_niu_report(niu_res),
                    file_name="niu_crippling_report.txt",
                    mime="text/plain",
                    use_container_width=True,
                )
            with e2:
                proj_json = json.dumps({
                    "method": "Niu",
                    "material": sel_mat,
                    "fcy": niu_fcy,
                    "segments": seg_dicts,
                }, indent=2)
                st.download_button(
                    "💾 Save Project (.json)",
                    data=proj_json,
                    file_name="niu_project.json",
                    mime="application/json",
                    use_container_width=True,
                )
            with e3:
                st.download_button(
                    "🖼️ Download Chart (PNG)",
                    data=niu_chart_png,
                    file_name="niu_crippling_chart.png",
                    mime="image/png",
                    use_container_width=True,
                )

        except Exception as exc:
            st.error(f"Input Error: {exc}")


# -----------------------------------------------------------------------------
# TAB 2: NEEDHAM METHOD
# -----------------------------------------------------------------------------
with tab_needham:
    st.markdown("#### Needham Basic Angle Units Crippling Analysis")
    st.caption("Reference: E. F. Bruhn, *Analysis and Design of Flight Vehicle Structures*, Section C7.2 & R. A. Needham (April 1954).")

    # Worked Example Presets
    np1, np2, np3, np4 = st.columns([1.3, 1.3, 1.3, 2.0])
    with np1:
        if st.button("Load Example: Formed Channel", use_container_width=True, key="need_ex_ch"):
            st.session_state["needham_E"] = 10500.0
            st.session_state["needham_fcy"] = 66.0
            st.session_state["needham_df"] = pd.DataFrame([
                {"Edge Condition": "One Edge Free", "a (in)": 0.75, "b (in)": 0.75, "t (in)": 0.050},
                {"Edge Condition": "One Edge Free", "a (in)": 0.75, "b (in)": 0.75, "t (in)": 0.050},
            ])
            st.session_state["needham_editor_key"] += 1
            st.rerun()
    with np2:
        if st.button("Load Example: Single Angle", use_container_width=True, key="need_ex_ang"):
            st.session_state["needham_E"] = 10700.0
            st.session_state["needham_fcy"] = 40.0
            st.session_state["needham_df"] = pd.DataFrame([
                {"Edge Condition": "Two Edges Free", "a (in)": 1.00, "b (in)": 1.00, "t (in)": 0.063},
            ])
            st.session_state["needham_editor_key"] += 1
            st.rerun()
    with np3:
        if st.button("Load Example: Closed Box (4 Units)", use_container_width=True, key="need_ex_box"):
            st.session_state["needham_E"] = 10500.0
            st.session_state["needham_fcy"] = 69.0
            st.session_state["needham_df"] = pd.DataFrame([
                {"Edge Condition": "No Edge Free", "a (in)": 0.80, "b (in)": 1.00, "t (in)": 0.050},
                {"Edge Condition": "No Edge Free", "a (in)": 0.80, "b (in)": 1.00, "t (in)": 0.050},
                {"Edge Condition": "No Edge Free", "a (in)": 0.80, "b (in)": 1.00, "t (in)": 0.050},
                {"Edge Condition": "No Edge Free", "a (in)": 0.80, "b (in)": 1.00, "t (in)": 0.050},
            ])
            st.session_state["needham_editor_key"] += 1
            st.rerun()

    ncol_l, ncol_r = st.columns([1.05, 1.0], gap="large")

    with ncol_l:
        st.markdown("##### 1. Material Properties")
        preset_n = st.selectbox(
            "Quick-Fill Material Preset (Optional)",
            options=list(solver.MATERIAL_PRESETS.keys()),
            key="needham_preset_sel",
        )
        if preset_n != "Custom" and st.session_state.get("_last_needham_preset") != preset_n:
            st.session_state["needham_E"] = solver.MATERIAL_PRESETS[preset_n]["E"]
            st.session_state["needham_fcy"] = solver.MATERIAL_PRESETS[preset_n]["Fcy"]
            st.session_state["_last_needham_preset"] = preset_n

        mc1, mc2 = st.columns(2)
        with mc1:
            need_E = st.number_input(
                "Elastic Modulus, E (ksi)",
                min_value=100.0, max_value=100000.0,
                value=float(st.session_state["needham_E"]),
                step=100.0, format="%.1f",
            )
            st.session_state["needham_E"] = need_E
        with mc2:
            need_fcy = st.number_input(
                "Yield Stress, Fcy (ksi)",
                min_value=1.0, max_value=300.0,
                value=float(st.session_state["needham_fcy"]),
                step=0.5, format="%.2f",
            )
            st.session_state["needham_fcy"] = need_fcy

        st.markdown("##### 2. Angle Units Table")
        edited_need = st.data_editor(
            st.session_state["needham_df"],
            key=f"needham_table_{st.session_state['needham_editor_key']}",
            num_rows="dynamic",
            use_container_width=True,
            hide_index=False,
            column_config={
                "Edge Condition": st.column_config.SelectboxColumn(
                    "Edge Condition",
                    options=["Two Edges Free", "One Edge Free", "No Edge Free"],
                    required=True,
                    default="One Edge Free",
                ),
                "a (in)": st.column_config.NumberColumn(
                    "a (in)", min_value=0.001, max_value=100.0, step=0.05, format="%.4f", required=True
                ),
                "b (in)": st.column_config.NumberColumn(
                    "b (in)", min_value=0.001, max_value=100.0, step=0.05, format="%.4f", required=True
                ),
                "t (in)": st.column_config.NumberColumn(
                    "t (in)", min_value=0.001, max_value=10.0, step=0.005, format="%.4f", required=True
                ),
            },
        )
        use_area_w = st.checkbox(
            "Weight section average by full unit area A_i = (a_i + b_i)·t_i (Recommended for variable-thickness sections)",
            value=bool(st.session_state["needham_area_weight"]),
            help="Identical to (a_i + b_i) weighting when all angle units share the same thickness t.",
        )
        st.session_state["needham_area_weight"] = use_area_w

    with ncol_r:
        st.markdown("##### Angle Units Decomposition Guide")
        st.image(
            get_needham_guide_png(),
            caption="Decomposing angles, channels, and closed boxes into Basic Angle Units (a, b, t).",
            use_container_width=True,
        )
        st.markdown('<div class="formula-box">', unsafe_allow_html=True)
        st.markdown("**Needham Analytical Equations:**")
        st.latex(
            r"F_{cc} = \frac{C_e \sqrt{F_{cy}\,E}}{(b'/t)^{0.75}}, \qquad \frac{b'}{t} = \frac{a + b}{2t}, \qquad F_{cc,\text{total}} = \frac{\sum A_i F_{cci}}{\sum A_i}"
        )
        st.markdown(
            "Edge restraint coefficients: &nbsp; "
            "$C_e = 0.316$ *(Two Edges Free)* &nbsp;|&nbsp; "
            "$C_e = 0.342$ *(One Edge Free)* &nbsp;|&nbsp; "
            "$C_e = 0.366$ *(No Edge Free)*"
        )
        st.markdown("</div>", unsafe_allow_html=True)

    st.divider()
    st.markdown("##### 3. Calculation Results & Interactive Chart")

    clean_need = edited_need.dropna(subset=["Edge Condition", "a (in)", "b (in)", "t (in)"])
    if len(clean_need) == 0:
        st.info("Enter at least one valid angle unit (a, b, t > 0) to compute crippling stress.")
    else:
        try:
            unit_dicts = [
                {
                    "edge": r["Edge Condition"],
                    "a": float(r["a (in)"]),
                    "b": float(r["b (in)"]),
                    "t": float(r["t (in)"]),
                }
                for _, r in clean_need.iterrows()
            ]
            need_res = solver.solve_needham(need_E, need_fcy, unit_dicts, use_area_weighting=use_area_w)

            nm1, nm2, nm3 = st.columns([1.4, 1.0, 1.0])
            with nm1:
                st.markdown(
                    f"""
                    <div class="result-banner">
                        <div class="result-banner-title">Recommended Design Value (Conservative Min)</div>
                        <div class="result-banner-val">Fcc = {need_res.fcc_recommended:.2f} ksi</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with nm2:
                st.metric("Fcc (Formula)", f"{need_res.fcc_formula:.2f} ksi")
            with nm3:
                st.metric("Fcc (Graph Reading)", f"{need_res.fcc_graph:.2f} ksi")

            for w in need_res.warnings:
                st.warning(w)

            need_df = pd.DataFrame([
                {
                    "Unit #": f"#{u.index}",
                    "Edge Condition": u.edge,
                    "Ce": u.ce,
                    "b'/t": round(u.bp_t, 2),
                    "Cut-off (b'/t)": round(u.cutoff_bp_t, 2),
                    "Area Ai (in²)": round(u.area, 4),
                    "Fcc Formula (ksi)": round(u.fcc_formula, 2),
                    "Fcc Graph (ksi)": round(u.fcc_graph, 2),
                    "Status": u.status,
                }
                for u in need_res.units
            ])
            st.dataframe(need_df, use_container_width=True, hide_index=True)

            need_fig = diagrams.draw_needham_chart(need_res)
            need_chart_png = diagrams.fig_to_png_bytes(need_fig, dpi=260)
            st.image(
                need_chart_png,
                caption="Needham Dimensionless Crippling Curve (Bruhn Fig. C7.2) with plotted angle units.",
                use_container_width=True,
            )

            ne1, ne2, ne3 = st.columns(3)
            with ne1:
                st.download_button(
                    "📄 Download TXT Report",
                    data=solver.format_needham_report(need_res),
                    file_name="needham_crippling_report.txt",
                    mime="text/plain",
                    use_container_width=True,
                )
            with ne2:
                proj_json = json.dumps({
                    "method": "Needham",
                    "E": need_E,
                    "fcy": need_fcy,
                    "units": unit_dicts,
                }, indent=2)
                st.download_button(
                    "💾 Save Project (.json)",
                    data=proj_json,
                    file_name="needham_project.json",
                    mime="application/json",
                    use_container_width=True,
                )
            with ne3:
                st.download_button(
                    "🖼️ Download Chart (PNG)",
                    data=need_chart_png,
                    file_name="needham_crippling_chart.png",
                    mime="image/png",
                    use_container_width=True,
                )

        except Exception as exc:
            st.error(f"Input Error: {exc}")


# -----------------------------------------------------------------------------
# TAB 3: GERARD METHOD
# -----------------------------------------------------------------------------
with tab_gerard:
    st.markdown("#### Gerard Whole-Section Crippling Analysis")
    st.caption("Reference: E. F. Bruhn, Sections C7.4, C7.6 (Table C7.1, Figs. C7.7–C7.9) & G. Gerard (January 1958).")

    # Worked example presets
    gp1, gp2, gp3, gp4 = st.columns([1.3, 1.3, 1.3, 2.0])
    with gp1:
        if st.button("Load Example: Zee / Channel", use_container_width=True, key="ger_ex_z"):
            st.session_state["gerard_section"] = "2 Corner Sections (Zee, J, Channels)"
            st.session_state["gerard_A"] = 0.22
            st.session_state["gerard_t"] = 0.063
            st.session_state["gerard_E"] = 10500.0
            st.session_state["gerard_fcy"] = 70.0
            st.rerun()
    with gp2:
        if st.button("Load Example: Equal Angle", use_container_width=True, key="ger_ex_ang"):
            st.session_state["gerard_section"] = "Angles"
            st.session_state["gerard_g"] = 2.0
            st.session_state["gerard_A"] = 0.18
            st.session_state["gerard_t"] = 0.063
            st.session_state["gerard_E"] = 10700.0
            st.session_state["gerard_fcy"] = 42.0
            st.rerun()
    with gp3:
        if st.button("Load Example: T-Section", use_container_width=True, key="ger_ex_t"):
            st.session_state["gerard_section"] = "Tee, Cruciform and H Sections"
            st.session_state["gerard_g"] = 3.0
            st.session_state["gerard_A"] = 0.28
            st.session_state["gerard_t"] = 0.063
            st.session_state["gerard_E"] = 10500.0
            st.session_state["gerard_fcy"] = 70.0
            st.rerun()

    gcol_l, gcol_r = st.columns([1.0, 1.08], gap="large")

    with gcol_l:
        st.markdown("##### 1. Section Type & Geometry")
        sec_options = list(solver.GERARD_CONFIG.keys())
        sec_idx = sec_options.index(st.session_state["gerard_section"])
        sel_sec = st.selectbox(
            "Type of Cross-Section (Bruhn Table C7.1)",
            options=sec_options,
            index=sec_idx,
        )
        cfg = solver.GERARD_CONFIG[sel_sec]
        if sel_sec != st.session_state["gerard_section"]:
            st.session_state["gerard_section"] = sel_sec
            if cfg["default_g"] is not None:
                st.session_state["gerard_g"] = float(cfg["default_g"])

        st.info(
            f"**{cfg['fig_ref']}** · Cut-off limit: **{cfg['cutoff_factor']:.1f} × Fcy**  \n"
            f"{cfg['note']}"
        )

        # g-factor input (with quick presets if applicable)
        if cfg["uses_g"]:
            gc1, gc2 = st.columns([1.2, 1.4])
            with gc1:
                ger_g = st.number_input(
                    "g-factor (Flanges + Cuts)",
                    min_value=1.0, max_value=100.0,
                    value=float(st.session_state["gerard_g"]),
                    step=1.0, format="%.1f",
                    help="Count the number of flanges plus the number of cuts required to decompose the section into basic angles or tees.",
                )
                st.session_state["gerard_g"] = ger_g
            with gc2:
                st.markdown("**Quick g-factor Presets:**")
                if cfg["case_key"] == "Distorted":
                    q1, q2, q3 = st.columns(3)
                    if q1.button("Angle (2)", use_container_width=True):
                        st.session_state["gerard_g"] = 2.0
                        st.rerun()
                    if q2.button("Plate (3)", use_container_width=True):
                        st.session_state["gerard_g"] = 3.0
                        st.rerun()
                    if q3.button("Tube (12)", use_container_width=True):
                        st.session_state["gerard_g"] = 12.0
                        st.rerun()
                else:
                    q1, q2, q3 = st.columns(3)
                    if q1.button("Tee (3)", use_container_width=True):
                        st.session_state["gerard_g"] = 3.0
                        st.rerun()
                    if q2.button("Cruc. (4)", use_container_width=True):
                        st.session_state["gerard_g"] = 4.0
                        st.rerun()
                    if q3.button("H-Sec (7)", use_container_width=True):
                        st.session_state["gerard_g"] = 7.0
                        st.rerun()
        else:
            ger_g = None
            st.text_input(
                "g-factor",
                value="Not required for 2-Corner Sections (Fig. C7.9)",
                disabled=True,
            )

        ga1, ga2 = st.columns(2)
        with ga1:
            ger_A = st.number_input(
                "Total Section Area, A (in²)",
                min_value=0.001, max_value=100.0,
                value=float(st.session_state["gerard_A"]),
                step=0.02, format="%.4f",
            )
            st.session_state["gerard_A"] = ger_A
        with ga2:
            ger_t = st.number_input(
                "Thickness, t (in)",
                min_value=0.001, max_value=10.0,
                value=float(st.session_state["gerard_t"]),
                step=0.005, format="%.4f",
            )
            st.session_state["gerard_t"] = ger_t

        st.markdown("##### 2. Material Properties")
        preset_g = st.selectbox(
            "Quick-Fill Material Preset (Optional)",
            options=list(solver.MATERIAL_PRESETS.keys()),
            key="gerard_preset_sel",
        )
        if preset_g != "Custom" and st.session_state.get("_last_gerard_preset") != preset_g:
            st.session_state["gerard_E"] = solver.MATERIAL_PRESETS[preset_g]["E"]
            st.session_state["gerard_fcy"] = solver.MATERIAL_PRESETS[preset_g]["Fcy"]
            st.session_state["_last_gerard_preset"] = preset_g

        gm1, gm2 = st.columns(2)
        with gm1:
            ger_E = st.number_input(
                "Elastic Modulus, E (ksi)",
                min_value=100.0, max_value=100000.0,
                value=float(st.session_state["gerard_E"]),
                step=100.0, format="%.1f",
                key="ger_E_input",
            )
            st.session_state["gerard_E"] = ger_E
        with gm2:
            ger_fcy = st.number_input(
                "Yield Stress, Fcy (ksi)",
                min_value=1.0, max_value=300.0,
                value=float(st.session_state["gerard_fcy"]),
                step=0.5, format="%.2f",
                key="ger_fcy_input",
            )
            st.session_state["gerard_fcy"] = ger_fcy

    with gcol_r:
        st.markdown("##### Method of Cutting Simple Elements to Determine $g$")
        st.image(
            get_gerard_g_guide_png(),
            caption="Gerard g-factor guide (Bruhn Fig. C7.6): g = number of flanges + number of cuts.",
            use_container_width=True,
        )

        # Dynamic typeset LaTeX formula matching selected section type
        st.markdown('<div class="formula-box">', unsafe_allow_html=True)
        st.markdown(f"**Active Gerard Formula ({cfg['fig_ref']}):**")
        if cfg["case_key"] == "Distorted":
            st.latex(
                r"F_{cc} = 0.56\,F_{cy}\left[\left(\frac{g\,t^2}{A}\right)\left(\frac{E}{F_{cy}}\right)^{1/2}\right]^{0.85}, \qquad F_{cc,\max} = "
                + f"{cfg['cutoff_factor']:.1f}" + r"\,F_{cy}"
            )
        elif cfg["case_key"] == "Straight":
            st.latex(
                r"F_{cc} = 0.67\,F_{cy}\left[\left(\frac{g\,t^2}{A}\right)\left(\frac{E}{F_{cy}}\right)^{1/2}\right]^{0.40}, \qquad F_{cc,\max} = "
                + f"{cfg['cutoff_factor']:.1f}" + r"\,F_{cy}"
            )
        else:
            st.latex(
                r"F_{cc} = 3.2\,F_{cy}\left[\left(\frac{t^2}{A}\right)\left(\frac{E}{F_{cy}}\right)^{1/3}\right]^{0.75}, \qquad F_{cc,\max} = "
                + f"{cfg['cutoff_factor']:.1f}" + r"\,F_{cy}"
            )
        st.markdown("</div>", unsafe_allow_html=True)

    st.divider()
    st.markdown("##### 3. Calculation Results & Interactive Log-Log Chart")

    try:
        ger_res = solver.solve_gerard(
            section_type=sel_sec,
            A=ger_A,
            t=ger_t,
            E=ger_E,
            fcy=ger_fcy,
            g=ger_g,
        )

        gk1, gk2, gk3, gk4 = st.columns([1.45, 1.0, 1.0, 1.0])
        with gk1:
            st.markdown(
                f"""
                <div class="result-banner">
                    <div class="result-banner-title">Recommended Design Value (Incl. Cut-off)</div>
                    <div class="result-banner-val">Fcc = {ger_res.fcc_recommended:.2f} ksi</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with gk2:
            st.metric("Fcc (Formula, raw)", f"{ger_res.fcc_formula_raw:.2f} ksi")
        with gk3:
            st.metric("Fcc (Graph, raw)", f"{ger_res.fcc_graph_raw:.2f} ksi")
        with gk4:
            st.metric(
                f"Cut-off ({ger_res.cutoff_factor:.1f}·Fcy)",
                f"{ger_res.fcc_max_cutoff:.2f} ksi",
                delta="Applied" if ger_res.cutoff_applied else "Not governing",
                delta_color="inverse" if ger_res.cutoff_applied else "off",
            )

        if ger_res.cutoff_applied:
            st.warning(
                f"**Table C7.1 Cut-off Applied:** Raw crippling stress exceeds "
                f"{ger_res.cutoff_factor:.1f} × Fcy = **{ger_res.fcc_max_cutoff:.2f} ksi**. "
                f"Design value is capped at **{ger_res.fcc_recommended:.2f} ksi**."
            )
        for w in ger_res.warnings:
            st.warning(w)

        ger_fig = diagrams.draw_gerard_chart(ger_res.case_key, ger_res)
        ger_chart_png = diagrams.fig_to_png_bytes(ger_fig, dpi=260)
        st.image(
            ger_chart_png,
            caption=f"{ger_res.fig_ref} with Table C7.1 cut-off line and live section operating point.",
            use_container_width=True,
        )

        ge1, ge2, ge3 = st.columns(3)
        with ge1:
            st.download_button(
                "📄 Download TXT Report",
                data=solver.format_gerard_report(ger_res),
                file_name="gerard_crippling_report.txt",
                mime="text/plain",
                use_container_width=True,
            )
        with ge2:
            proj_json = json.dumps({
                "method": "Gerard",
                "section_type": sel_sec,
                "g": ger_g,
                "A": ger_A,
                "t": ger_t,
                "E": ger_E,
                "fcy": ger_fcy,
            }, indent=2)
            st.download_button(
                "💾 Save Project (.json)",
                data=proj_json,
                file_name="gerard_project.json",
                mime="application/json",
                use_container_width=True,
            )
        with ge3:
            st.download_button(
                "🖼️ Download Chart (PNG)",
                data=ger_chart_png,
                file_name=f"gerard_{ger_res.case_key.lower()}_chart.png",
                mime="image/png",
                use_container_width=True,
            )

    except Exception as exc:
        st.error(f"Input Error: {exc}")


# -----------------------------------------------------------------------------
# TAB 4: METHODOLOGY & FORMULA REFERENCE
# -----------------------------------------------------------------------------
with tab_ref:
    st.markdown("#### Complete Reference of Equations & Cut-Off Limits")

    st.markdown("##### 1. Niu Method — *Airframe Structural Design*, Section 5.3")
    st.latex(
        r"F_{cc} = \frac{b_1 t_1 F_{cc1} + b_2 t_2 F_{cc2} + \cdots}{b_1 t_1 + b_2 t_2 + \cdots} = \frac{\sum b_n t_n F_{ccn}}{\sum b_n t_n}"
    )
    st.markdown(
        "Each flat element's $F_{cci}$ is read from the log-log alloy curves (Fig. 5.3.2 for extrusions; "
        "Fig. 5.3.3 for formed sheet & plates) based on $b_i / t_i$ and edge support (`One Edge Free` vs. `No Edge Free`), "
        "capped at compressive yield stress $F_{cy}$."
    )

    st.divider()
    st.markdown("##### 2. Needham Method — *Bruhn* Section C7.2 (Needham, April 1954)")
    st.latex(
        r"F_{cc} = \frac{C_e \sqrt{F_{cy}\,E}}{(b'/t)^{0.75}}, \qquad \frac{b'}{t} = \frac{a + b}{2t}, \qquad F_{cc} \le F_{cy}"
    )
    st.table(pd.DataFrame([
        {"Angle Unit Edge Condition": "Two Edges Free (e.g. standalone angle)", "Ce": 0.316},
        {"Angle Unit Edge Condition": "One Edge Free (e.g. channel or Z-section)", "Ce": 0.342},
        {"Angle Unit Edge Condition": "No Edge Free (e.g. closed box / rectangular tube)", "Ce": 0.366},
    ]))

    st.divider()
    st.markdown("##### 3. Gerard Method — *Bruhn* Sections C7.4 & C7.6 (Gerard, January 1958)")
    c_f1, c_f2, c_f3 = st.columns(3)
    with c_f1:
        st.markdown("**Distorted Unloaded Edges (Fig. C7.7)**")
        st.latex(r"\frac{F_{cs}}{F_{cy}} = 0.56\left[\frac{g t^2}{A}\left(\frac{E}{F_{cy}}\right)^{1/2}\right]^{0.85}")
    with c_f2:
        st.markdown("**Straight Unloaded Edges (Fig. C7.8)**")
        st.latex(r"\frac{F_{cs}}{F_{cy}} = 0.67\left[\frac{g t^2}{A}\left(\frac{E}{F_{cy}}\right)^{1/2}\right]^{0.40}")
    with c_f3:
        st.markdown("**Two-Corner Sections (Fig. C7.9)**")
        st.latex(r"\frac{F_{cs}}{F_{cy}} = 3.2\left[\frac{t^2}{A}\left(\frac{E}{F_{cy}}\right)^{1/3}\right]^{0.75}")

    st.markdown("**Bruhn Table C7.1 — Gerard Maximum Crippling Stress Cut-Off Values**")
    st.table(pd.DataFrame([
        {"Section Type": k, "Chart": v["fig_ref"], "Uses g?": "Yes" if v["uses_g"] else "No", "Cut-off Limit": f"{v['cutoff_factor']:.1f} × Fcy"}
        for k, v in solver.GERARD_CONFIG.items()
    ]))
