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
from typing import Any, Dict, List

import numpy as np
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
# CACHED STATIC ENGINEERING GUIDE DIAGRAMS (HIGH-RES)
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


@st.cache_data(show_spinner=False)
def get_blank_niu_chart_png(form: str) -> bytes:
    return diagrams.fig_to_png_bytes(diagrams.draw_niu_chart(form, None), dpi=260)


@st.cache_data(show_spinner=False)
def get_blank_needham_chart_png() -> bytes:
    return diagrams.fig_to_png_bytes(diagrams.draw_needham_chart(None), dpi=260)


@st.cache_data(show_spinner=False)
def get_blank_gerard_chart_png(case_key: str) -> bytes:
    return diagrams.fig_to_png_bytes(diagrams.draw_gerard_chart(case_key, None), dpi=260)


# =============================================================================
# EMPTY TABLE BUILDERS & SESSION STATE INITIALIZATION
# =============================================================================

def _make_empty_niu_df(n_rows: int) -> pd.DataFrame:
    return pd.DataFrame({
        "Edge Type": pd.Series([None] * n_rows, dtype="object"),
        "b (in)": pd.Series([np.nan] * n_rows, dtype="float64"),
        "t (in)": pd.Series([np.nan] * n_rows, dtype="float64"),
    })


def _make_empty_needham_df(n_rows: int) -> pd.DataFrame:
    return pd.DataFrame({
        "Edge Condition": pd.Series([None] * n_rows, dtype="object"),
        "a (in)": pd.Series([np.nan] * n_rows, dtype="float64"),
        "b (in)": pd.Series([np.nan] * n_rows, dtype="float64"),
        "t (in)": pd.Series([np.nan] * n_rows, dtype="float64"),
    })


def _resize_df(current_df: pd.DataFrame, target_n: int, empty_builder) -> pd.DataFrame:
    """Resize dataframe to target_n rows while preserving existing user entries."""
    cur_n = len(current_df)
    if target_n == cur_n:
        return current_df.reset_index(drop=True)
    if target_n < cur_n:
        return current_df.iloc[:target_n].reset_index(drop=True)
    extra = empty_builder(target_n - cur_n)
    return pd.concat([current_df.reset_index(drop=True), extra], ignore_index=True)


def _init_state():
    defaults: Dict[str, Any] = {
        "import_ver": 0,

        # Niu state (all user inputs start empty)
        "niu_material": None,
        "niu_fcy": None,
        "niu_row_count": 2,
        "niu_df": _make_empty_niu_df(2),
        "niu_latest_df": _make_empty_niu_df(2),
        "niu_editor_key": 0,

        # Needham state (all user inputs start empty)
        "needham_E": None,
        "needham_fcy": None,
        "needham_area_weight": True,
        "needham_row_count": 2,
        "needham_df": _make_empty_needham_df(2),
        "needham_latest_df": _make_empty_needham_df(2),
        "needham_editor_key": 0,

        # Gerard state (all user inputs start empty)
        "gerard_section": None,
        "gerard_g": None,
        "gerard_A": None,
        "gerard_t": None,
        "gerard_E": None,
        "gerard_fcy": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


def _apply_imported_project(data: Dict[str, Any]) -> str:
    method = data.get("method", "")
    st.session_state["import_ver"] += 1

    if method == "Niu":
        if data.get("material") in solver.NIU_CHART_DATA:
            st.session_state["niu_material"] = data["material"]
        if data.get("fcy") is not None:
            st.session_state["niu_fcy"] = float(data["fcy"])
        segs = data.get("segments", [])
        if segs:
            df = pd.DataFrame({
                "Edge Type": pd.Series(
                    ["One Edge Free" if "One" in s["edge"] else "No Edge Free" for s in segs],
                    dtype="object",
                ),
                "b (in)": pd.Series([float(s["b"]) for s in segs], dtype="float64"),
                "t (in)": pd.Series([float(s["t"]) for s in segs], dtype="float64"),
            })
            st.session_state["niu_df"] = df
            st.session_state["niu_latest_df"] = df.copy()
            st.session_state["niu_row_count"] = len(df)
            st.session_state["niu_editor_key"] += 1
        return "Niu Method"

    if method == "Needham":
        if data.get("E") is not None:
            st.session_state["needham_E"] = float(data["E"])
        if data.get("fcy") is not None:
            st.session_state["needham_fcy"] = float(data["fcy"])
        units = data.get("units", [])
        if units:
            df = pd.DataFrame({
                "Edge Condition": pd.Series([u["edge"] for u in units], dtype="object"),
                "a (in)": pd.Series([float(u["a"]) for u in units], dtype="float64"),
                "b (in)": pd.Series([float(u["b"]) for u in units], dtype="float64"),
                "t (in)": pd.Series([float(u["t"]) for u in units], dtype="float64"),
            })
            st.session_state["needham_df"] = df
            st.session_state["needham_latest_df"] = df.copy()
            st.session_state["needham_row_count"] = len(df)
            st.session_state["needham_editor_key"] += 1
        return "Needham Method"

    if method == "Gerard":
        if data.get("section_type") in solver.GERARD_CONFIG:
            st.session_state["gerard_section"] = data["section_type"]
        st.session_state["gerard_g"] = float(data["g"]) if data.get("g") is not None else None
        st.session_state["gerard_A"] = float(data["A"]) if data.get("A") is not None else None
        st.session_state["gerard_t"] = float(data["t"]) if data.get("t") is not None else None
        st.session_state["gerard_E"] = float(data["E"]) if data.get("E") is not None else None
        st.session_state["gerard_fcy"] = float(data["fcy"]) if data.get("fcy") is not None else None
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

    if st.button("🔄 Clear All Inputs", use_container_width=True):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()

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

ver = st.session_state["import_ver"]


# -----------------------------------------------------------------------------
# TAB 1: NIU METHOD
# -----------------------------------------------------------------------------
with tab_niu:
    st.markdown("#### Niu Segment-by-Segment Crippling Analysis")
    st.caption("Reference: M. C.-Y. Niu, *Airframe Structural Design*, Section 5.3 (Figures 5.3.2 & 5.3.3).")

    col_left, col_right = st.columns([1.05, 1.0], gap="large")

    with col_left:
        st.markdown("##### 1. Material & Compressive Yield Stress")
        mat_options = list(solver.NIU_CHART_DATA.keys())
        mat_idx = mat_options.index(st.session_state["niu_material"]) if st.session_state["niu_material"] in mat_options else None
        sel_mat = st.selectbox(
            "Material & Manufacturing Form",
            options=mat_options,
            index=mat_idx,
            placeholder="Select material...",
            key=f"niu_mat_select_{ver}",
        )
        st.session_state["niu_material"] = sel_mat

        niu_fcy = st.number_input(
            "Compressive Yield Stress, Fcy (ksi)",
            min_value=0.1,
            max_value=300.0,
            value=st.session_state["niu_fcy"],
            step=0.5,
            format="%.2f",
            placeholder="Enter Fcy (ksi)",
            key=f"niu_fcy_input_{ver}",
        )
        st.session_state["niu_fcy"] = niu_fcy

        st.markdown("##### 2. Segment Breakdown Table")
        n_segs = st.number_input(
            "Number of Segments",
            min_value=1,
            max_value=50,
            value=int(st.session_state["niu_row_count"]),
            step=1,
            key=f"niu_count_input_{ver}",
        )
        if int(n_segs) != int(st.session_state["niu_row_count"]):
            base_df = st.session_state["niu_latest_df"]
            resized = _resize_df(base_df, int(n_segs), _make_empty_niu_df)
            st.session_state["niu_df"] = resized
            st.session_state["niu_latest_df"] = resized.copy()
            st.session_state["niu_row_count"] = int(n_segs)
            st.session_state["niu_editor_key"] += 1
            st.rerun()

        st.caption("Fill in each segment below. You can also add/delete rows directly using the table controls.")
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
                ),
                "b (in)": st.column_config.NumberColumn(
                    "b (in)", min_value=0.0001, max_value=100.0, step=0.05, format="%.4f", required=True
                ),
                "t (in)": st.column_config.NumberColumn(
                    "t (in)", min_value=0.0001, max_value=10.0, step=0.005, format="%.4f", required=True
                ),
            },
        )
        st.session_state["niu_latest_df"] = edited_niu.copy()

    with col_right:
        st.markdown("##### Segment Geometry Guide ($b_i, t_i$)")
        st.image(
            get_niu_breakdown_png(),
            caption="Typical segment breakdown for Extruded (left) and Formed Sheet (right) sections.",
            use_container_width=True,
        )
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
    if sel_mat is None or niu_fcy is None or len(clean_niu_rows) == 0:
        st.info("Select a **Material**, enter **Fcy (ksi)**, and complete at least one segment row (`Edge Type`, `b`, `t`) to calculate $F_{cc}$.")
        if sel_mat is not None:
            st.image(
                get_blank_niu_chart_png(solver.NIU_CHART_DATA[sel_mat]["form"]),
                caption=f"Niu Reference Chart — {sel_mat}.",
                use_container_width=True,
            )
    else:
        try:
            seg_dicts = [
                {"edge": r["Edge Type"], "b": float(r["b (in)"]), "t": float(r["t (in)"])}
                for _, r in clean_niu_rows.iterrows()
            ]
            niu_res = solver.solve_niu(sel_mat, float(niu_fcy), seg_dicts)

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

            niu_fig = diagrams.draw_niu_chart(solver.NIU_CHART_DATA[sel_mat]["form"], niu_res)
            niu_chart_png = diagrams.fig_to_png_bytes(niu_fig, dpi=260)
            st.image(
                niu_chart_png,
                caption=f"Interactive Niu Crippling Chart — {sel_mat} with plotted segment operating points.",
                use_container_width=True,
            )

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
                    "fcy": float(niu_fcy),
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

    ncol_l, ncol_r = st.columns([1.05, 1.0], gap="large")

    with ncol_l:
        st.markdown("##### 1. Material Properties")
        mc1, mc2 = st.columns(2)
        with mc1:
            need_E = st.number_input(
                "Elastic Modulus, E (ksi)",
                min_value=1.0,
                max_value=100000.0,
                value=st.session_state["needham_E"],
                step=100.0,
                format="%.1f",
                placeholder="Enter E (ksi)",
                key=f"need_E_input_{ver}",
            )
            st.session_state["needham_E"] = need_E
        with mc2:
            need_fcy = st.number_input(
                "Yield Stress, Fcy (ksi)",
                min_value=0.1,
                max_value=300.0,
                value=st.session_state["needham_fcy"],
                step=0.5,
                format="%.2f",
                placeholder="Enter Fcy (ksi)",
                key=f"need_fcy_input_{ver}",
            )
            st.session_state["needham_fcy"] = need_fcy

        st.markdown("##### 2. Angle Units Table")
        n_angles = st.number_input(
            "Number of Angles",
            min_value=1,
            max_value=50,
            value=int(st.session_state["needham_row_count"]),
            step=1,
            key=f"need_count_input_{ver}",
        )
        if int(n_angles) != int(st.session_state["needham_row_count"]):
            base_df = st.session_state["needham_latest_df"]
            resized = _resize_df(base_df, int(n_angles), _make_empty_needham_df)
            st.session_state["needham_df"] = resized
            st.session_state["needham_latest_df"] = resized.copy()
            st.session_state["needham_row_count"] = int(n_angles)
            st.session_state["needham_editor_key"] += 1
            st.rerun()

        st.caption("Fill in each angle unit below. You can also add/delete rows directly using the table controls.")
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
                ),
                "a (in)": st.column_config.NumberColumn(
                    "a (in)", min_value=0.0001, max_value=100.0, step=0.05, format="%.4f", required=True
                ),
                "b (in)": st.column_config.NumberColumn(
                    "b (in)", min_value=0.0001, max_value=100.0, step=0.05, format="%.4f", required=True
                ),
                "t (in)": st.column_config.NumberColumn(
                    "t (in)", min_value=0.0001, max_value=10.0, step=0.005, format="%.4f", required=True
                ),
            },
        )
        st.session_state["needham_latest_df"] = edited_need.copy()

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
    if need_E is None or need_fcy is None or len(clean_need) == 0:
        st.info("Enter **E (ksi)**, **Fcy (ksi)**, and complete at least one angle unit row (`Edge Condition`, `a`, `b`, `t`) to calculate $F_{cc}$.")
        st.image(
            get_blank_needham_chart_png(),
            caption="Needham Dimensionless Crippling Curve (Bruhn Fig. C7.2).",
            use_container_width=True,
        )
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
            need_res = solver.solve_needham(float(need_E), float(need_fcy), unit_dicts, use_area_weighting=use_area_w)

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
                    "E": float(need_E),
                    "fcy": float(need_fcy),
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

    gcol_l, gcol_r = st.columns([1.0, 1.08], gap="large")

    with gcol_l:
        st.markdown("##### 1. Section Type & Geometry")
        sec_options = list(solver.GERARD_CONFIG.keys())
        sec_idx = sec_options.index(st.session_state["gerard_section"]) if st.session_state["gerard_section"] in sec_options else None
        sel_sec = st.selectbox(
            "Type of Cross-Section (Bruhn Table C7.1)",
            options=sec_options,
            index=sec_idx,
            placeholder="Select cross-section type...",
            key=f"gerard_sec_select_{ver}",
        )
        st.session_state["gerard_section"] = sel_sec
        cfg = solver.GERARD_CONFIG[sel_sec] if sel_sec is not None else None

        if cfg is not None:
            st.info(
                f"**{cfg['fig_ref']}** · Cut-off limit: **{cfg['cutoff_factor']:.1f} × Fcy**  \n"
                f"{cfg['note']}"
            )

        uses_g = True if cfg is None else bool(cfg["uses_g"])
        if uses_g:
            ger_g = st.number_input(
                "g-factor (Flanges + Cuts)",
                min_value=1.0,
                max_value=100.0,
                value=st.session_state["gerard_g"],
                step=1.0,
                format="%.1f",
                placeholder="Enter g-factor",
                help="Count the number of flanges plus the number of cuts required to decompose the section into basic angles or tees.",
                key=f"ger_g_input_{ver}",
            )
            st.session_state["gerard_g"] = ger_g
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
                min_value=0.0001,
                max_value=100.0,
                value=st.session_state["gerard_A"],
                step=0.02,
                format="%.4f",
                placeholder="Enter A (in²)",
                key=f"ger_A_input_{ver}",
            )
            st.session_state["gerard_A"] = ger_A
        with ga2:
            ger_t = st.number_input(
                "Thickness, t (in)",
                min_value=0.0001,
                max_value=10.0,
                value=st.session_state["gerard_t"],
                step=0.005,
                format="%.4f",
                placeholder="Enter t (in)",
                key=f"ger_t_input_{ver}",
            )
            st.session_state["gerard_t"] = ger_t

        st.markdown("##### 2. Material Properties")
        gm1, gm2 = st.columns(2)
        with gm1:
            ger_E = st.number_input(
                "Elastic Modulus, E (ksi)",
                min_value=1.0,
                max_value=100000.0,
                value=st.session_state["gerard_E"],
                step=100.0,
                format="%.1f",
                placeholder="Enter E (ksi)",
                key=f"ger_E_input_{ver}",
            )
            st.session_state["gerard_E"] = ger_E
        with gm2:
            ger_fcy = st.number_input(
                "Yield Stress, Fcy (ksi)",
                min_value=0.1,
                max_value=300.0,
                value=st.session_state["gerard_fcy"],
                step=0.5,
                format="%.2f",
                placeholder="Enter Fcy (ksi)",
                key=f"ger_fcy_input_{ver}",
            )
            st.session_state["gerard_fcy"] = ger_fcy

    with gcol_r:
        st.markdown("##### Method of Cutting Simple Elements to Determine $g$")
        st.image(
            get_gerard_g_guide_png(),
            caption="Gerard g-factor guide (Bruhn Fig. C7.6): g = number of flanges + number of cuts.",
            use_container_width=True,
        )

        if cfg is not None:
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

    ready_gerard = (
        sel_sec is not None
        and ger_A is not None
        and ger_t is not None
        and ger_E is not None
        and ger_fcy is not None
        and (not uses_g or ger_g is not None)
    )

    if not ready_gerard:
        st.info("Select a **Cross-Section Type** and enter all required geometry (`g`, `A`, `t`) and material (`E`, `Fcy`) values to calculate $F_{cc}$.")
        if cfg is not None:
            st.image(
                get_blank_gerard_chart_png(cfg["case_key"]),
                caption=f"{cfg['fig_ref']} Reference Chart.",
                use_container_width=True,
            )
    else:
        try:
            ger_res = solver.solve_gerard(
                section_type=sel_sec,
                A=float(ger_A),
                t=float(ger_t),
                E=float(ger_E),
                fcy=float(ger_fcy),
                g=float(ger_g) if ger_g is not None else None,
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
                    "g": float(ger_g) if ger_g is not None else None,
                    "A": float(ger_A),
                    "t": float(ger_t),
                    "E": float(ger_E),
                    "fcy": float(ger_fcy),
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
