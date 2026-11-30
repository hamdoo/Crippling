"""
Crippling Stress Analysis Tool — Streamlit Web Application (v5.1 Desktop)
=========================================================================
Desktop-optimized aerospace structural analysis web tool implementing:
  • Niu Method (Airframe Structural Design, Section 5.3)
  • Needham Method (Bruhn Section C7.2 & Needham, 1954)
  • Gerard Method (Bruhn Sections C7.4, C7.6 & Gerard, 1958)
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

import diagrams
import solver

APP_VERSION = "v5.1"

# =============================================================================
# PAGE CONFIGURATION & DESKTOP STYLING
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
    .block-container {
        padding-left: 2.2rem !important;
        padding-right: 2.2rem !important;
    }
    .app-header {
        background: linear-gradient(135deg, #102A43 0%, #1565C0 100%);
        padding: 1.2rem 1.6rem;
        border-radius: 12px;
        color: #FFFFFF;
        margin-bottom: 1.1rem;
        box-shadow: 0 4px 14px rgba(16, 42, 67, 0.12);
    }
    .app-header h1 {
        margin: 0;
        font-size: 1.6rem;
        font-weight: 700;
        letter-spacing: 0.3px;
        color: #FFFFFF;
    }
    .app-header p {
        margin: 0.35rem 0 0 0;
        font-size: 0.94rem;
        color: #DBEAFE;
    }
    .ver-pill {
        display: inline-block;
        background: rgba(255, 255, 255, 0.18);
        border: 1px solid rgba(255, 255, 255, 0.35);
        color: #FFFFFF;
        font-size: 0.76rem;
        font-weight: 600;
        padding: 0.12rem 0.55rem;
        border-radius: 999px;
        margin-left: 0.55rem;
        vertical-align: middle;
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
        padding: 0.65rem 1.2rem;
        font-weight: 600;
        border-radius: 8px 8px 0 0;
    }
    .stTabs [aria-selected="true"] {
        background-color: #EFF6FF;
        color: #1565C0;
    }
    .tbl-hdr {
        background-color: #F1F5F9;
        border: 1px solid #CBD5E1;
        border-radius: 6px;
        height: 38px;
        padding: 0 0.3rem;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 0.83rem;
        font-weight: 700;
        color: #1E293B;
        text-align: center;
        white-space: nowrap !important;
        word-break: keep-all !important;
        overflow-wrap: normal !important;
        margin-bottom: 0.35rem;
    }
    .tbl-idx {
        height: 38px;
        padding: 0 0.25rem;
        display: flex;
        align-items: center;
        justify-content: center;
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 6px;
        font-size: 0.85rem;
        font-weight: 700;
        color: #334155;
        white-space: nowrap !important;
        word-break: keep-all !important;
        overflow-wrap: normal !important;
    }
    /* Tighter inter-column spacing inside input forms so all columns stay wide & horizontal */
    div[data-testid="stForm"] [data-testid="stHorizontalBlock"] {
        gap: 0.5rem !important;
    }
    /* Crisp green Run Calculation submit button */
    div[data-testid="stFormSubmitButton"] > button {
        background-color: #2E7D32 !important;
        color: #FFFFFF !important;
        border: 1px solid #1B5E20 !important;
        font-weight: 700 !important;
        font-size: 0.98rem !important;
        padding: 0.55rem 1.2rem !important;
    }
    div[data-testid="stFormSubmitButton"] > button:hover {
        background-color: #1B5E20 !important;
        border-color: #14532D !important;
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
# HIGH-PRECISION 5-DECIMAL INPUT PARSER & FORMATTER
# =============================================================================

_DIGIT_TRANS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩٫", "01234567890123456789.")


def parse_positive_decimal(
    raw: Optional[str],
    field_name: str,
    max_decimals: int = 5,
) -> Tuple[Optional[float], Optional[str]]:
    """
    Parse a positive decimal number typed into a text box, supporting up to
    `max_decimals` (default 5) digits after the decimal point.
    Also normalizes Persian/Arabic numerals and decimal separators.
    Returns (float_value, error_message). Empty string returns (None, None).
    """
    if raw is None:
        return None, None
    s = str(raw).strip().translate(_DIGIT_TRANS)
    if not s:
        return None, None

    # Allow comma as decimal separator if no dot is present (e.g. "0,06325")
    if "," in s and "." not in s:
        s = s.replace(",", ".")

    try:
        val = float(s)
    except ValueError:
        return None, f"{field_name}: '{raw}' is not a valid number."

    if not math.isfinite(val) or val <= 0:
        return None, f"{field_name}: value must be greater than 0."

    # Check decimal precision (ignore scientific notation or trailing zeros)
    if "." in s and "e" not in s.lower():
        frac = s.split(".", 1)[1].rstrip("0")
        if len(frac) > max_decimals:
            return None, f"{field_name}: enter at most {max_decimals} decimal places (e.g. 0.06325)."

    return val, None


def fmt_input_5(val: Optional[float]) -> str:
    """Format a float for pre-filling an input box cleanly with up to 5 decimals."""
    if val is None:
        return ""
    s = f"{float(val):.5f}".rstrip("0").rstrip(".")
    return s if s else "0"


# =============================================================================
# SESSION STATE INITIALIZATION (PURE SINGLE-SOURCE-OF-TRUTH KEYS)
# =============================================================================

def _init_state():
    defaults: Dict[str, Any] = {
        "import_ver": 0,
        "niu_n_default": 2,
        "needham_n_default": 2,
        "niu_calculated": False,
        "needham_calculated": False,
        "gerard_calculated": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


def _apply_imported_project(data: Dict[str, Any]) -> str:
    """Populate fresh widget keys for an imported JSON or legacy TXT project."""
    method = data.get("method", "")
    st.session_state["import_ver"] += 1
    v = st.session_state["import_ver"]

    if method == "Niu":
        if data.get("material") in solver.NIU_CHART_DATA:
            st.session_state[f"niu_mat_{v}"] = data["material"]
        if data.get("fcy") is not None:
            st.session_state[f"niu_fcy_{v}"] = fmt_input_5(float(data["fcy"]))
        segs = data.get("segments", [])
        if segs:
            st.session_state["niu_n_default"] = len(segs)
            st.session_state[f"niu_count_{v}"] = len(segs)
            for i, s in enumerate(segs):
                edge = "One Edge Free" if "One" in str(s["edge"]) else "No Edge Free"
                st.session_state[f"niu_edge_{v}_{i}"] = edge
                st.session_state[f"niu_b_{v}_{i}"] = fmt_input_5(float(s["b"]))
                st.session_state[f"niu_t_{v}_{i}"] = fmt_input_5(float(s["t"]))
        st.session_state["niu_calculated"] = True
        return "Niu Method"

    if method == "Needham":
        if data.get("E") is not None:
            st.session_state[f"need_E_{v}"] = fmt_input_5(float(data["E"]))
        if data.get("fcy") is not None:
            st.session_state[f"need_fcy_{v}"] = fmt_input_5(float(data["fcy"]))
        units = data.get("units", [])
        if units:
            st.session_state["needham_n_default"] = len(units)
            st.session_state[f"need_count_{v}"] = len(units)
            for i, u in enumerate(units):
                st.session_state[f"need_edge_{v}_{i}"] = str(u["edge"])
                st.session_state[f"need_a_{v}_{i}"] = fmt_input_5(float(u["a"]))
                st.session_state[f"need_b_{v}_{i}"] = fmt_input_5(float(u["b"]))
                st.session_state[f"need_t_{v}_{i}"] = fmt_input_5(float(u["t"]))
        st.session_state["needham_calculated"] = True
        return "Needham Method"

    if method == "Gerard":
        if data.get("section_type") in solver.GERARD_CONFIG:
            st.session_state[f"ger_sec_{v}"] = data["section_type"]
        if data.get("g") is not None:
            st.session_state[f"ger_g_{v}"] = fmt_input_5(float(data["g"]))
        if data.get("A") is not None:
            st.session_state[f"ger_A_{v}"] = fmt_input_5(float(data["A"]))
        if data.get("t") is not None:
            st.session_state[f"ger_t_{v}"] = fmt_input_5(float(data["t"]))
        if data.get("E") is not None:
            st.session_state[f"ger_E_{v}"] = fmt_input_5(float(data["E"]))
        if data.get("fcy") is not None:
            st.session_state[f"ger_fcy_{v}"] = fmt_input_5(float(data["fcy"]))
        st.session_state["gerard_calculated"] = True
        return "Gerard Method"

    raise ValueError("Unsupported project method.")


# =============================================================================
# HEADER & SIDEBAR
# =============================================================================

st.markdown(
    f"""
    <div class="app-header">
        <h1>✈️ Crippling Stress Analysis Tool <span class="ver-pill">{APP_VERSION}</span></h1>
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
    st.caption("Decimal Precision: Accepts up to **5 decimal places** (e.g. `0.06325`).")
    st.caption(f"Build: **{APP_VERSION} (Desktop)**")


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

    col_left, col_right = st.columns([1.22, 1.0], gap="medium")

    with col_left:
        st.markdown("##### 1. Material & Segment Count")
        mat_options = list(solver.NIU_CHART_DATA.keys())
        sel_mat = st.selectbox(
            "Material & Manufacturing Form",
            options=mat_options,
            index=None,
            placeholder="Select material...",
            key=f"niu_mat_{ver}",
        )

        n_segs = int(
            st.number_input(
                "Number of Segments",
                min_value=1,
                max_value=50,
                value=int(st.session_state["niu_n_default"]),
                step=1,
                key=f"niu_count_{ver}",
                help="Set the number of segments first, then fill the table below and click Run Calculation.",
            )
        )

        st.markdown("##### 2. Yield Stress & Segment Breakdown Table")
        edge_opts_niu = ["One Edge Free", "No Edge Free"]
        niu_col_spec = [0.85, 2.25, 1.35, 1.35]

        with st.form(key=f"niu_form_{ver}", clear_on_submit=False):
            niu_fcy_raw = st.text_input(
                "Compressive Yield Stress, Fcy (ksi)",
                placeholder="Enter Fcy (ksi) — up to 5 decimals",
                key=f"niu_fcy_{ver}",
            )

            h_cols = st.columns(niu_col_spec, gap="small")
            for col_w, title in zip(h_cols, ["Seg.", "Edge Condition", "b (in)", "t (in)"]):
                col_w.markdown(f'<div class="tbl-hdr">{title}</div>', unsafe_allow_html=True)

            raw_niu_rows: List[Tuple[int, Optional[str], str, str]] = []
            for idx in range(n_segs):
                rc = st.columns(niu_col_spec, gap="small")
                rc[0].markdown(f'<div class="tbl-idx">#{idx + 1}</div>', unsafe_allow_html=True)
                edge_val = rc[1].selectbox(
                    f"Edge Condition #{idx + 1}",
                    options=edge_opts_niu,
                    index=None,
                    placeholder="Select...",
                    label_visibility="collapsed",
                    key=f"niu_edge_{ver}_{idx}",
                )
                b_raw = rc[2].text_input(
                    f"b (in) #{idx + 1}",
                    placeholder="0.00000",
                    label_visibility="collapsed",
                    key=f"niu_b_{ver}_{idx}",
                )
                t_raw = rc[3].text_input(
                    f"t (in) #{idx + 1}",
                    placeholder="0.00000",
                    label_visibility="collapsed",
                    key=f"niu_t_{ver}_{idx}",
                )
                raw_niu_rows.append((idx + 1, edge_val, b_raw, t_raw))

            niu_submit = st.form_submit_button("▶ RUN CALCULATION", use_container_width=True)
            if niu_submit:
                st.session_state["niu_calculated"] = True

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

    # Calculation Results for Niu
    st.divider()
    st.markdown("##### 3. Calculation Results & Interactive Chart")

    if not st.session_state["niu_calculated"]:
        st.info("Select a **Material**, fill in **Fcy** and segment rows (`Edge Condition`, `b`, `t`), then click **▶ RUN CALCULATION**.")
        if sel_mat is not None:
            st.image(
                get_blank_niu_chart_png(solver.NIU_CHART_DATA[sel_mat]["form"]),
                caption=f"Niu Reference Chart — {sel_mat}.",
                use_container_width=True,
            )
    else:
        errors: List[str] = []
        if sel_mat is None:
            errors.append("Please select a **Material & Manufacturing Form**.")

        niu_fcy, err_fcy = parse_positive_decimal(niu_fcy_raw, "Yield Stress Fcy")
        if err_fcy:
            errors.append(err_fcy)
        elif niu_fcy is None:
            errors.append("Please enter **Compressive Yield Stress, Fcy (ksi)**.")

        valid_niu_segs: List[Dict[str, Any]] = []
        for seg_num, edge_v, b_s, t_s in raw_niu_rows:
            row_blank = (edge_v is None) and (not str(b_s).strip()) and (not str(t_s).strip())
            if row_blank:
                continue
            if edge_v is None:
                errors.append(f"Segment #{seg_num}: select an **Edge Condition**.")
            b_v, err_b = parse_positive_decimal(b_s, f"Segment #{seg_num} b (in)")
            if err_b:
                errors.append(err_b)
            elif b_v is None:
                errors.append(f"Segment #{seg_num}: enter width **b (in)**.")
            t_v, err_t = parse_positive_decimal(t_s, f"Segment #{seg_num} t (in)")
            if err_t:
                errors.append(err_t)
            elif t_v is None:
                errors.append(f"Segment #{seg_num}: enter thickness **t (in)**.")
            if edge_v is not None and b_v is not None and t_v is not None:
                valid_niu_segs.append({"edge": edge_v, "b": b_v, "t": t_v})

        if not valid_niu_segs and not errors:
            errors.append("Please complete at least one segment row.")

        if errors:
            for e_msg in errors:
                st.error(e_msg)
        else:
            try:
                niu_res = solver.solve_niu(sel_mat, float(niu_fcy), valid_niu_segs)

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
                    st.metric("Total Cross-Section Area", f"{niu_res.total_area:.5f} in²")
                with m3:
                    st.metric("Crippling Load Capacity (Pcc)", f"{niu_res.total_load_contrib:.3f} kips")

                for w in niu_res.warnings:
                    st.warning(w)

                res_df = pd.DataFrame([
                    {
                        "Seg #": f"#{s.index}",
                        "Edge Condition": s.edge,
                        "b (in)": s.b,
                        "t (in)": s.t,
                        "b/t": s.bt,
                        "Area Ai (in²)": s.area,
                        "Fcc,i (ksi)": s.fcc,
                        "Ai · Fcc,i (kips)": s.load_contrib,
                        "Regime": s.status,
                    }
                    for s in niu_res.segments
                ])
                st.dataframe(
                    res_df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "b (in)": st.column_config.NumberColumn("b (in)", format="%.5f"),
                        "t (in)": st.column_config.NumberColumn("t (in)", format="%.5f"),
                        "b/t": st.column_config.NumberColumn("b/t", format="%.3f"),
                        "Area Ai (in²)": st.column_config.NumberColumn("Area Ai (in²)", format="%.5f"),
                        "Fcc,i (ksi)": st.column_config.NumberColumn("Fcc,i (ksi)", format="%.2f"),
                        "Ai · Fcc,i (kips)": st.column_config.NumberColumn("Ai · Fcc,i (kips)", format="%.3f"),
                    },
                )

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
                        "segments": valid_niu_segs,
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
                st.error(f"Calculation Error: {exc}")


# -----------------------------------------------------------------------------
# TAB 2: NEEDHAM METHOD
# -----------------------------------------------------------------------------
with tab_needham:
    st.markdown("#### Needham Basic Angle Units Crippling Analysis")
    st.caption("Reference: E. F. Bruhn, *Analysis and Design of Flight Vehicle Structures*, Section C7.2 & R. A. Needham (April 1954).")

    ncol_l, ncol_r = st.columns([1.28, 1.0], gap="medium")

    with ncol_l:
        st.markdown("##### 1. Angle Units Count")
        n_angles = int(
            st.number_input(
                "Number of Angles",
                min_value=1,
                max_value=50,
                value=int(st.session_state["needham_n_default"]),
                step=1,
                key=f"need_count_{ver}",
                help="Set the number of angle units first, then fill the table below and click Run Calculation.",
            )
        )

        st.markdown("##### 2. Material Properties & Angle Units Table")
        edge_opts_need = ["Two Edges Free", "One Edge Free", "No Edge Free"]
        need_col_spec = [0.82, 2.18, 1.08, 1.08, 1.08]

        with st.form(key=f"needham_form_{ver}", clear_on_submit=False):
            mc1, mc2 = st.columns(2)
            with mc1:
                need_E_raw = st.text_input(
                    "Elastic Modulus, E (ksi)",
                    placeholder="Enter E (ksi) — up to 5 decimals",
                    key=f"need_E_{ver}",
                )
            with mc2:
                need_fcy_raw = st.text_input(
                    "Yield Stress, Fcy (ksi)",
                    placeholder="Enter Fcy (ksi) — up to 5 decimals",
                    key=f"need_fcy_{ver}",
                )

            nh_cols = st.columns(need_col_spec, gap="small")
            for col_w, title in zip(nh_cols, ["Unit", "Edge Condition", "a (in)", "b (in)", "t (in)"]):
                col_w.markdown(f'<div class="tbl-hdr">{title}</div>', unsafe_allow_html=True)

            raw_need_rows: List[Tuple[int, Optional[str], str, str, str]] = []
            for idx in range(n_angles):
                rc = st.columns(need_col_spec, gap="small")
                rc[0].markdown(f'<div class="tbl-idx">#{idx + 1}</div>', unsafe_allow_html=True)
                edge_val = rc[1].selectbox(
                    f"Edge Condition #{idx + 1}",
                    options=edge_opts_need,
                    index=None,
                    placeholder="Select...",
                    label_visibility="collapsed",
                    key=f"need_edge_{ver}_{idx}",
                )
                a_raw = rc[2].text_input(
                    f"a (in) #{idx + 1}",
                    placeholder="0.00000",
                    label_visibility="collapsed",
                    key=f"need_a_{ver}_{idx}",
                )
                b_raw = rc[3].text_input(
                    f"b (in) #{idx + 1}",
                    placeholder="0.00000",
                    label_visibility="collapsed",
                    key=f"need_b_{ver}_{idx}",
                )
                t_raw = rc[4].text_input(
                    f"t (in) #{idx + 1}",
                    placeholder="0.00000",
                    label_visibility="collapsed",
                    key=f"need_t_{ver}_{idx}",
                )
                raw_need_rows.append((idx + 1, edge_val, a_raw, b_raw, t_raw))

            use_area_w = st.checkbox(
                "Weight section average by full unit area Ai = (ai + bi)·ti (Recommended for variable-thickness sections)",
                value=True,
                key=f"need_area_w_{ver}",
                help="Identical to (ai + bi) weighting when all angle units share the same thickness t.",
            )

            need_submit = st.form_submit_button("▶ RUN CALCULATION", use_container_width=True)
            if need_submit:
                st.session_state["needham_calculated"] = True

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

    if not st.session_state["needham_calculated"]:
        st.info("Enter **E (ksi)**, **Fcy (ksi)**, complete the angle unit rows (`Edge Condition`, `a`, `b`, `t`), then click **▶ RUN CALCULATION**.")
        st.image(
            get_blank_needham_chart_png(),
            caption="Needham Dimensionless Crippling Curve (Bruhn Fig. C7.2).",
            use_container_width=True,
        )
    else:
        errors_n: List[str] = []
        need_E, err_e = parse_positive_decimal(need_E_raw, "Elastic Modulus E")
        if err_e:
            errors_n.append(err_e)
        elif need_E is None:
            errors_n.append("Please enter **Elastic Modulus, E (ksi)**.")

        need_fcy, err_f = parse_positive_decimal(need_fcy_raw, "Yield Stress Fcy")
        if err_f:
            errors_n.append(err_f)
        elif need_fcy is None:
            errors_n.append("Please enter **Yield Stress, Fcy (ksi)**.")

        valid_need_units: List[Dict[str, Any]] = []
        for unit_num, edge_v, a_s, b_s, t_s in raw_need_rows:
            row_blank = (
                (edge_v is None)
                and (not str(a_s).strip())
                and (not str(b_s).strip())
                and (not str(t_s).strip())
            )
            if row_blank:
                continue
            if edge_v is None:
                errors_n.append(f"Angle Unit #{unit_num}: select an **Edge Condition**.")
            a_v, err_a = parse_positive_decimal(a_s, f"Angle Unit #{unit_num} a (in)")
            if err_a:
                errors_n.append(err_a)
            elif a_v is None:
                errors_n.append(f"Angle Unit #{unit_num}: enter **a (in)**.")
            b_v, err_b = parse_positive_decimal(b_s, f"Angle Unit #{unit_num} b (in)")
            if err_b:
                errors_n.append(err_b)
            elif b_v is None:
                errors_n.append(f"Angle Unit #{unit_num}: enter **b (in)**.")
            t_v, err_t = parse_positive_decimal(t_s, f"Angle Unit #{unit_num} t (in)")
            if err_t:
                errors_n.append(err_t)
            elif t_v is None:
                errors_n.append(f"Angle Unit #{unit_num}: enter **t (in)**.")
            if edge_v is not None and a_v is not None and b_v is not None and t_v is not None:
                valid_need_units.append({"edge": edge_v, "a": a_v, "b": b_v, "t": t_v})

        if not valid_need_units and not errors_n:
            errors_n.append("Please complete at least one angle unit row.")

        if errors_n:
            for e_msg in errors_n:
                st.error(e_msg)
        else:
            try:
                need_res = solver.solve_needham(
                    float(need_E), float(need_fcy), valid_need_units, use_area_weighting=use_area_w
                )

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
                        "a (in)": u.a,
                        "b (in)": u.b,
                        "t (in)": u.t,
                        "b'/t": u.bp_t,
                        "Cut-off (b'/t)": u.cutoff_bp_t,
                        "Area Ai (in²)": u.area,
                        "Fcc Formula (ksi)": u.fcc_formula,
                        "Fcc Graph (ksi)": u.fcc_graph,
                        "Status": u.status,
                    }
                    for u in need_res.units
                ])
                st.dataframe(
                    need_df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Ce": st.column_config.NumberColumn("Ce", format="%.3f"),
                        "a (in)": st.column_config.NumberColumn("a (in)", format="%.5f"),
                        "b (in)": st.column_config.NumberColumn("b (in)", format="%.5f"),
                        "t (in)": st.column_config.NumberColumn("t (in)", format="%.5f"),
                        "b'/t": st.column_config.NumberColumn("b'/t", format="%.3f"),
                        "Cut-off (b'/t)": st.column_config.NumberColumn("Cut-off (b'/t)", format="%.3f"),
                        "Area Ai (in²)": st.column_config.NumberColumn("Area Ai (in²)", format="%.5f"),
                        "Fcc Formula (ksi)": st.column_config.NumberColumn("Fcc Formula (ksi)", format="%.2f"),
                        "Fcc Graph (ksi)": st.column_config.NumberColumn("Fcc Graph (ksi)", format="%.2f"),
                    },
                )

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
                        "units": valid_need_units,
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
                st.error(f"Calculation Error: {exc}")


# -----------------------------------------------------------------------------
# TAB 3: GERARD METHOD
# -----------------------------------------------------------------------------
with tab_gerard:
    st.markdown("#### Gerard Whole-Section Crippling Analysis")
    st.caption("Reference: E. F. Bruhn, Sections C7.4, C7.6 (Table C7.1, Figs. C7.7–C7.9) & G. Gerard (January 1958).")

    gcol_l, gcol_r = st.columns([1.0, 1.08], gap="large")

    with gcol_l:
        st.markdown("##### 1. Section Type")
        sec_options = list(solver.GERARD_CONFIG.keys())
        sel_sec = st.selectbox(
            "Type of Cross-Section (Bruhn Table C7.1)",
            options=sec_options,
            index=None,
            placeholder="Select cross-section type...",
            key=f"ger_sec_{ver}",
        )
        cfg = solver.GERARD_CONFIG[sel_sec] if sel_sec is not None else None

        if cfg is not None:
            st.info(
                f"**{cfg['fig_ref']}** · Cut-off limit: **{cfg['cutoff_factor']:.1f} × Fcy**  \n"
                f"{cfg['note']}"
            )

        st.markdown("##### 2. Geometry & Material Properties")
        uses_g = True if cfg is None else bool(cfg["uses_g"])

        with st.form(key=f"gerard_form_{ver}", clear_on_submit=False):
            if uses_g:
                ger_g_raw = st.text_input(
                    "g-factor (Flanges + Cuts)",
                    placeholder="Enter g-factor — up to 5 decimals",
                    help="Count the number of flanges plus the number of cuts required to decompose the section into basic angles or tees.",
                    key=f"ger_g_{ver}",
                )
            else:
                ger_g_raw = None
                st.text_input(
                    "g-factor",
                    value="Not required for 2-Corner Sections (Fig. C7.9)",
                    disabled=True,
                )

            ga1, ga2 = st.columns(2)
            with ga1:
                ger_A_raw = st.text_input(
                    "Total Section Area, A (in²)",
                    placeholder="Enter A (in²) — up to 5 decimals",
                    key=f"ger_A_{ver}",
                )
            with ga2:
                ger_t_raw = st.text_input(
                    "Thickness, t (in)",
                    placeholder="Enter t (in) — up to 5 decimals",
                    key=f"ger_t_{ver}",
                )

            gm1, gm2 = st.columns(2)
            with gm1:
                ger_E_raw = st.text_input(
                    "Elastic Modulus, E (ksi)",
                    placeholder="Enter E (ksi) — up to 5 decimals",
                    key=f"ger_E_{ver}",
                )
            with gm2:
                ger_fcy_raw = st.text_input(
                    "Yield Stress, Fcy (ksi)",
                    placeholder="Enter Fcy (ksi) — up to 5 decimals",
                    key=f"ger_fcy_{ver}",
                )

            ger_submit = st.form_submit_button("▶ RUN CALCULATION", use_container_width=True)
            if ger_submit:
                st.session_state["gerard_calculated"] = True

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

    if not st.session_state["gerard_calculated"]:
        st.info("Select a **Cross-Section Type**, enter geometry (`g`, `A`, `t`) and material (`E`, `Fcy`) values, then click **▶ RUN CALCULATION**.")
        if cfg is not None:
            st.image(
                get_blank_gerard_chart_png(cfg["case_key"]),
                caption=f"{cfg['fig_ref']} Reference Chart.",
                use_container_width=True,
            )
    else:
        errors_g: List[str] = []
        if sel_sec is None:
            errors_g.append("Please select a **Type of Cross-Section**.")

        ger_g: Optional[float] = None
        if uses_g:
            ger_g, err_g = parse_positive_decimal(ger_g_raw, "g-factor")
            if err_g:
                errors_g.append(err_g)
            elif ger_g is None:
                errors_g.append("Please enter **g-factor**.")

        ger_A, err_A = parse_positive_decimal(ger_A_raw, "Section Area A")
        if err_A:
            errors_g.append(err_A)
        elif ger_A is None:
            errors_g.append("Please enter **Total Section Area, A (in²)**.")

        ger_t, err_t = parse_positive_decimal(ger_t_raw, "Thickness t")
        if err_t:
            errors_g.append(err_t)
        elif ger_t is None:
            errors_g.append("Please enter **Thickness, t (in)**.")

        ger_E, err_E = parse_positive_decimal(ger_E_raw, "Elastic Modulus E")
        if err_E:
            errors_g.append(err_E)
        elif ger_E is None:
            errors_g.append("Please enter **Elastic Modulus, E (ksi)**.")

        ger_fcy, err_fcy = parse_positive_decimal(ger_fcy_raw, "Yield Stress Fcy")
        if err_fcy:
            errors_g.append(err_fcy)
        elif ger_fcy is None:
            errors_g.append("Please enter **Yield Stress, Fcy (ksi)**.")

        if errors_g:
            for e_msg in errors_g:
                st.error(e_msg)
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
                st.error(f"Calculation Error: {exc}")


# -----------------------------------------------------------------------------
# TAB 4: METHODOLOGY & FORMULA REFERENCE
# -----------------------------------------------------------------------------
with tab_ref:
    st.markdown("#### Complete Reference of Equations & Cut-Off Limits")

    st.markdown("##### 1. Niu Method — *Airframe Structural Design*, Section 5.3")
    st.markdown('<div class="formula-box">', unsafe_allow_html=True)
    st.latex(
        r"F_{cc} = \frac{b_1 t_1 F_{cc1} + b_2 t_2 F_{cc2} + \cdots}{b_1 t_1 + b_2 t_2 + \cdots} = \frac{\sum b_n t_n F_{ccn}}{\sum b_n t_n}"
    )
    st.markdown("</div>", unsafe_allow_html=True)
    st.markdown(
        "Each flat element's $F_{cci}$ is read from the log-log alloy curves (Fig. 5.3.2 for extrusions; "
        "Fig. 5.3.3 for formed sheet & plates) based on $b_i / t_i$ and edge support (`One Edge Free` vs. `No Edge Free`), "
        "capped at compressive yield stress $F_{cy}$."
    )

    st.divider()
    st.markdown("##### 2. Needham Method — *Bruhn* Section C7.2 (Needham, April 1954)")
    st.markdown('<div class="formula-box">', unsafe_allow_html=True)
    st.latex(
        r"F_{cc} = \frac{C_e \sqrt{F_{cy}\,E}}{(b'/t)^{0.75}}, \qquad \frac{b'}{t} = \frac{a + b}{2t}, \qquad F_{cc} \le F_{cy}"
    )
    st.markdown("</div>", unsafe_allow_html=True)
    st.dataframe(
        pd.DataFrame([
            {"Angle Unit Edge Condition": "Two Edges Free (e.g. standalone angle)", "Ce": 0.316},
            {"Angle Unit Edge Condition": "One Edge Free (e.g. channel or Z-section)", "Ce": 0.342},
            {"Angle Unit Edge Condition": "No Edge Free (e.g. closed box / rectangular tube)", "Ce": 0.366},
        ]),
        use_container_width=True,
        hide_index=True,
    )

    st.divider()
    st.markdown("##### 3. Gerard Method — *Bruhn* Sections C7.4 & C7.6 (Gerard, January 1958)")
    c_f1, c_f2, c_f3 = st.columns(3)
    with c_f1:
        st.markdown('<div class="formula-box">', unsafe_allow_html=True)
        st.markdown("**Distorted Unloaded Edges (Fig. C7.7)**")
        st.latex(r"\frac{F_{cs}}{F_{cy}} = 0.56\left[\frac{g t^2}{A}\left(\frac{E}{F_{cy}}\right)^{1/2}\right]^{0.85}")
        st.markdown("</div>", unsafe_allow_html=True)
    with c_f2:
        st.markdown('<div class="formula-box">', unsafe_allow_html=True)
        st.markdown("**Straight Unloaded Edges (Fig. C7.8)**")
        st.latex(r"\frac{F_{cs}}{F_{cy}} = 0.67\left[\frac{g t^2}{A}\left(\frac{E}{F_{cy}}\right)^{1/2}\right]^{0.40}")
        st.markdown("</div>", unsafe_allow_html=True)
    with c_f3:
        st.markdown('<div class="formula-box">', unsafe_allow_html=True)
        st.markdown("**Two-Corner Sections (Fig. C7.9)**")
        st.latex(r"\frac{F_{cs}}{F_{cy}} = 3.2\left[\frac{t^2}{A}\left(\frac{E}{F_{cy}}\right)^{1/3}\right]^{0.75}")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("**Bruhn Table C7.1 — Gerard Maximum Crippling Stress Cut-Off Values**")
    st.dataframe(
        pd.DataFrame([
            {
                "Section Type": k,
                "Chart": v["fig_ref"],
                "Uses g?": "Yes" if v["uses_g"] else "No",
                "Cut-off Limit": f"{v['cutoff_factor']:.1f} × Fcy",
            }
            for k, v in solver.GERARD_CONFIG.items()
        ]),
        use_container_width=True,
        hide_index=True,
    )
