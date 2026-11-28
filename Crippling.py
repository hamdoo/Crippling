"""
Crippling Stress Analysis Tool — Streamlit Web Application
==========================================================
Mobile-responsive aerospace structural analysis web tool implementing:
  • Niu Method (Airframe Structural Design, Section 5.3)
  • Needham Method (Bruhn Section C7.2 & Needham, 1954)
  • Gerard Method (Bruhn Sections C7.4, C7.6 & Gerard, 1958)
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st

import diagrams
import solver

# =============================================================================
# PAGE CONFIGURATION & RESPONSIVE MOBILE/DESKTOP STYLING
# =============================================================================

st.set_page_config(
    page_title="Crippling Stress Analysis Tool",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="auto",
)

CUSTOM_CSS = """
<style>
    /* Base white engineering canvas */
    .stApp {
        background-color: #FFFFFF;
    }

    /* Header banner */
    .app-header {
        background: linear-gradient(135deg, #102A43 0%, #1565C0 100%);
        padding: 1.15rem 1.5rem;
        border-radius: 12px;
        color: #FFFFFF;
        margin-bottom: 1rem;
        box-shadow: 0 4px 14px rgba(16, 42, 67, 0.12);
    }
    .app-header h1 {
        margin: 0;
        font-size: 1.55rem;
        font-weight: 700;
        letter-spacing: 0.25px;
        color: #FFFFFF;
        line-height: 1.25;
    }
    .app-header p {
        margin: 0.3rem 0 0 0;
        font-size: 0.92rem;
        color: #DBEAFE;
        line-height: 1.35;
    }

    /* Formula callout with horizontal scroll guard for narrow mobile screens */
    .formula-box {
        background-color: #F8FAFC;
        border-left: 4px solid #1565C0;
        border-top: 1px solid #E2E8F0;
        border-right: 1px solid #E2E8F0;
        border-bottom: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        margin: 0.5rem 0 0.85rem 0;
        overflow-x: auto;
        -webkit-overflow-scrolling: touch;
    }
    [data-testid="stLatex"] {
        overflow-x: auto;
        overflow-y: hidden;
        max-width: 100%;
        -webkit-overflow-scrolling: touch;
        padding-bottom: 4px;
    }

    /* Result KPI banner */
    .result-banner {
        background: linear-gradient(135deg, #ECFDF5 0%, #F0FDF4 100%);
        border: 1.5px solid #86EFAC;
        border-radius: 10px;
        padding: 0.9rem 1.15rem;
        margin: 0.5rem 0;
    }
    .result-banner-title {
        font-size: 0.82rem;
        font-weight: 600;
        color: #166534;
        text-transform: uppercase;
        letter-spacing: 0.45px;
    }
    .result-banner-val {
        font-size: 1.8rem;
        font-weight: 800;
        color: #14532D;
        margin-top: 0.1rem;
        line-height: 1.2;
    }

    /* Metrics styling */
    div[data-testid="stMetric"] {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 9px;
        padding: 0.65rem 0.85rem;
    }

    /* Clean single-row scrollable / responsive tabs */
    .stTabs [data-baseweb="tab-list"] {
        display: flex;
        flex-wrap: nowrap;
        overflow-x: auto;
        -webkit-overflow-scrolling: touch;
        scrollbar-width: none;
        gap: 6px;
        border-bottom: 2px solid #E2E8F0;
        padding-bottom: 2px;
    }
    .stTabs [data-baseweb="tab-list"]::-webkit-scrollbar {
        display: none;
    }
    .stTabs [data-baseweb="tab"] {
        flex: 0 0 auto;
        white-space: nowrap;
        padding: 0.6rem 1.1rem;
        font-weight: 600;
        border-radius: 8px 8px 0 0;
        min-height: 44px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #EFF6FF;
        color: #1565C0;
    }

    /* Card header badge for mobile-friendly input cards */
    .card-badge {
        display: inline-block;
        background-color: #EFF6FF;
        color: #1565C0;
        border: 1px solid #BFDBFE;
        font-weight: 700;
        font-size: 0.84rem;
        padding: 0.15rem 0.6rem;
        border-radius: 999px;
        margin-bottom: 0.25rem;
    }

    /* Prevent horizontal overflow on tables */
    .stTable {
        overflow-x: auto;
        display: block;
        width: 100%;
        -webkit-overflow-scrolling: touch;
    }

    /* =========================================================
       MOBILE & SMALL TABLET OPTIMIZATIONS (<= 768px)
       ========================================================= */
    @media (max-width: 768px) {
        .block-container {
            padding-top: 2.2rem !important;
            padding-left: 0.7rem !important;
            padding-right: 0.7rem !important;
            padding-bottom: 2.5rem !important;
        }
        .app-header {
            padding: 0.9rem 1rem;
            border-radius: 10px;
            margin-bottom: 0.75rem;
        }
        .app-header h1 {
            font-size: 1.22rem;
        }
        .app-header p {
            font-size: 0.78rem;
        }

        /* Fit all 4 concise tabs evenly on one mobile row */
        .stTabs [data-baseweb="tab-list"] {
            gap: 4px;
        }
        .stTabs [data-baseweb="tab"] {
            flex: 1 0 auto;
            justify-content: center;
            padding: 0.5rem 0.55rem !important;
            font-size: 0.84rem !important;
            min-height: 44px;
        }

        /* Prevent iOS Safari auto-zoom on input focus (>= 16px) */
        input, select, textarea,
        div[data-baseweb="input"] input,
        div[data-baseweb="select"] span {
            font-size: 16px !important;
        }

        /* Comfortable touch targets for buttons & controls */
        .stButton > button,
        .stDownloadButton > button {
            min-height: 44px !important;
            font-size: 0.92rem !important;
        }

        /* Compact KPI banner & metrics on narrow screens */
        .result-banner {
            padding: 0.75rem 0.95rem;
        }
        .result-banner-val {
            font-size: 1.48rem;
        }
        div[data-testid="stMetric"] {
            padding: 0.55rem 0.7rem;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.25rem !important;
        }

        /* Compact formula box */
        .formula-box {
            padding: 0.65rem 0.75rem;
        }

        /* Horizontal radio pills wrap cleanly */
        div[role="radiogroup"] {
            gap: 0.5rem;
            flex-wrap: wrap;
        }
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
# DATA CONVERSION HELPERS (BIDIRECTIONAL SYNC: CARDS <-> TABLE)
# =============================================================================

def _clean_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        return None if math.isnan(f) else f
    except (TypeError, ValueError):
        return None


def _clean_str(val: Any) -> Optional[str]:
    if val is None:
        return None
    if isinstance(val, float) and math.isnan(val):
        return None
    s = str(val).strip()
    return s if s else None


def _make_empty_niu_rows(n_rows: int) -> List[Dict[str, Any]]:
    return [{"edge": None, "b": None, "t": None} for _ in range(n_rows)]


def _make_empty_needham_rows(n_rows: int) -> List[Dict[str, Any]]:
    return [{"edge": None, "a": None, "b": None, "t": None} for _ in range(n_rows)]


def _niu_rows_to_df(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame({
        "Edge Type": pd.Series([_clean_str(r.get("edge")) for r in rows], dtype="object"),
        "b (in)": pd.Series([_clean_float(r.get("b")) if _clean_float(r.get("b")) is not None else np.nan for r in rows], dtype="float64"),
        "t (in)": pd.Series([_clean_float(r.get("t")) if _clean_float(r.get("t")) is not None else np.nan for r in rows], dtype="float64"),
    })


def _df_to_niu_rows(df: pd.DataFrame) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for _, r in df.iterrows():
        out.append({
            "edge": _clean_str(r.get("Edge Type")),
            "b": _clean_float(r.get("b (in)")),
            "t": _clean_float(r.get("t (in)")),
        })
    return out


def _needham_rows_to_df(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame({
        "Edge Condition": pd.Series([_clean_str(r.get("edge")) for r in rows], dtype="object"),
        "a (in)": pd.Series([_clean_float(r.get("a")) if _clean_float(r.get("a")) is not None else np.nan for r in rows], dtype="float64"),
        "b (in)": pd.Series([_clean_float(r.get("b")) if _clean_float(r.get("b")) is not None else np.nan for r in rows], dtype="float64"),
        "t (in)": pd.Series([_clean_float(r.get("t")) if _clean_float(r.get("t")) is not None else np.nan for r in rows], dtype="float64"),
    })


def _df_to_needham_rows(df: pd.DataFrame) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for _, r in df.iterrows():
        out.append({
            "edge": _clean_str(r.get("Edge Condition")),
            "a": _clean_float(r.get("a (in)")),
            "b": _clean_float(r.get("b (in)")),
            "t": _clean_float(r.get("t (in)")),
        })
    return out


def _resize_rows(rows: List[Dict[str, Any]], target_n: int, empty_factory) -> List[Dict[str, Any]]:
    cur_n = len(rows)
    if target_n == cur_n:
        return [dict(r) for r in rows]
    if target_n < cur_n:
        return [dict(r) for r in rows[:target_n]]
    return [dict(r) for r in rows] + empty_factory(target_n - cur_n)


def _short_edge_label(edge: str) -> str:
    if "Two" in edge:
        return "2 Free"
    if "One" in edge:
        return "1 Free"
    return "No Free"


# =============================================================================
# SESSION STATE INITIALIZATION (ALL USER FIELDS START EMPTY)
# =============================================================================

def _init_state():
    init_niu_rows = _make_empty_niu_rows(2)
    init_need_rows = _make_empty_needham_rows(2)
    defaults: Dict[str, Any] = {
        "import_ver": 0,

        # Niu state
        "niu_material": None,
        "niu_fcy": None,
        "niu_rows": init_niu_rows,
        "niu_table_seed_df": _niu_rows_to_df(init_niu_rows),
        "niu_rev": 0,
        "niu_count_anchor": 2,
        "niu_input_mode": "📱 Cards (Mobile)",

        # Needham state
        "needham_E": None,
        "needham_fcy": None,
        "needham_area_weight": True,
        "needham_rows": init_need_rows,
        "needham_table_seed_df": _needham_rows_to_df(init_need_rows),
        "needham_rev": 0,
        "needham_count_anchor": 2,
        "needham_input_mode": "📱 Cards (Mobile)",

        # Gerard state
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
            rows = [
                {
                    "edge": "One Edge Free" if "One" in s["edge"] else "No Edge Free",
                    "b": float(s["b"]),
                    "t": float(s["t"]),
                }
                for s in segs
            ]
            st.session_state["niu_rows"] = rows
            st.session_state["niu_table_seed_df"] = _niu_rows_to_df(rows)
            st.session_state["niu_count_anchor"] = len(rows)
            st.session_state["niu_rev"] += 1
        return "Niu Method"

    if method == "Needham":
        if data.get("E") is not None:
            st.session_state["needham_E"] = float(data["E"])
        if data.get("fcy") is not None:
            st.session_state["needham_fcy"] = float(data["fcy"])
        units = data.get("units", [])
        if units:
            rows = [
                {
                    "edge": u["edge"],
                    "a": float(u["a"]),
                    "b": float(u["b"]),
                    "t": float(u["t"]),
                }
                for u in units
            ]
            st.session_state["needham_rows"] = rows
            st.session_state["needham_table_seed_df"] = _needham_rows_to_df(rows)
            st.session_state["needham_count_anchor"] = len(rows)
            st.session_state["needham_rev"] += 1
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
        <p>Niu (Sec. 5.3) &nbsp;|&nbsp; Needham (Bruhn C7.2) &nbsp;|&nbsp; Gerard (Bruhn C7.4 / C7.6)</p>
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
# MAIN TABS (CONCISE LABELS FOR SINGLE-ROW MOBILE FIT)
# =============================================================================

tab_niu, tab_needham, tab_gerard, tab_ref = st.tabs([
    "📐 Niu",
    "📏 Needham",
    "📊 Gerard",
    "📚 Reference",
])

ver = st.session_state["import_ver"]


# -----------------------------------------------------------------------------
# TAB 1: NIU METHOD
# -----------------------------------------------------------------------------
with tab_niu:
    st.markdown("#### Niu Segment-by-Segment Crippling Analysis")
    st.caption("Reference: M. C.-Y. Niu, *Airframe Structural Design*, Section 5.3 (Figs. 5.3.2 & 5.3.3).")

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

        st.markdown("##### 2. Segment Definition")
        ctrl1, ctrl2 = st.columns([1.0, 1.35])
        with ctrl1:
            n_segs = st.number_input(
                "Number of Segments",
                min_value=1,
                max_value=50,
                value=int(st.session_state["niu_count_anchor"]),
                step=1,
                key=f"niu_count_input_{ver}_{st.session_state['niu_rev']}",
            )
        with ctrl2:
            mode_options = ["📱 Cards (Mobile)", "🖥️ Table (Desktop)"]
            niu_mode = st.radio(
                "Input View",
                options=mode_options,
                index=mode_options.index(st.session_state["niu_input_mode"]),
                horizontal=True,
                key="niu_mode_radio",
            )

        # Handle mode switch (sync seed df & anchor from canonical rows)
        if niu_mode != st.session_state["niu_input_mode"]:
            st.session_state["niu_input_mode"] = niu_mode
            st.session_state["niu_table_seed_df"] = _niu_rows_to_df(st.session_state["niu_rows"])
            st.session_state["niu_count_anchor"] = max(1, len(st.session_state["niu_rows"]))
            st.session_state["niu_rev"] += 1
            st.rerun()

        # Handle explicit segment count change via Number of Segments control
        if int(n_segs) != int(st.session_state["niu_count_anchor"]):
            resized = _resize_rows(st.session_state["niu_rows"], int(n_segs), _make_empty_niu_rows)
            st.session_state["niu_rows"] = resized
            st.session_state["niu_table_seed_df"] = _niu_rows_to_df(resized)
            st.session_state["niu_count_anchor"] = int(n_segs)
            st.session_state["niu_rev"] += 1
            st.rerun()

        niu_rev = st.session_state["niu_rev"]
        edge_opts_niu = ["One Edge Free", "No Edge Free"]

        if st.session_state["niu_input_mode"] == "📱 Cards (Mobile)":
            updated_rows: List[Dict[str, Any]] = []
            delete_idx: Optional[int] = None

            for idx, row in enumerate(st.session_state["niu_rows"]):
                with st.container(border=True):
                    hdr_c1, hdr_c2 = st.columns([4.0, 1.0])
                    with hdr_c1:
                        st.markdown(f'<span class="card-badge">Segment #{idx + 1}</span>', unsafe_allow_html=True)
                    with hdr_c2:
                        if len(st.session_state["niu_rows"]) > 1:
                            if st.button("🗑️", key=f"niu_del_{niu_rev}_{idx}", help=f"Remove Segment #{idx + 1}", use_container_width=True):
                                delete_idx = idx

                    cur_edge = _clean_str(row.get("edge"))
                    e_idx = edge_opts_niu.index(cur_edge) if cur_edge in edge_opts_niu else None
                    edge_val = st.selectbox(
                        "Edge Type",
                        options=edge_opts_niu,
                        index=e_idx,
                        placeholder="Select edge type...",
                        key=f"niu_c_edge_{niu_rev}_{idx}",
                    )
                    dim_c1, dim_c2 = st.columns(2)
                    with dim_c1:
                        b_val = st.number_input(
                            "Width, b (in)",
                            min_value=0.0001,
                            max_value=100.0,
                            value=_clean_float(row.get("b")),
                            step=0.05,
                            format="%.4f",
                            placeholder="Enter b (in)",
                            key=f"niu_c_b_{niu_rev}_{idx}",
                        )
                    with dim_c2:
                        t_val = st.number_input(
                            "Thickness, t (in)",
                            min_value=0.0001,
                            max_value=10.0,
                            value=_clean_float(row.get("t")),
                            step=0.005,
                            format="%.4f",
                            placeholder="Enter t (in)",
                            key=f"niu_c_t_{niu_rev}_{idx}",
                        )
                    updated_rows.append({"edge": edge_val, "b": b_val, "t": t_val})

            st.session_state["niu_rows"] = updated_rows

            if delete_idx is not None:
                rem = [r for i, r in enumerate(updated_rows) if i != delete_idx]
                st.session_state["niu_rows"] = rem
                st.session_state["niu_table_seed_df"] = _niu_rows_to_df(rem)
                st.session_state["niu_count_anchor"] = len(rem)
                st.session_state["niu_rev"] += 1
                st.rerun()

            if st.button("➕ Add Segment", key=f"niu_add_btn_{niu_rev}", use_container_width=True):
                grown = updated_rows + _make_empty_niu_rows(1)
                st.session_state["niu_rows"] = grown
                st.session_state["niu_table_seed_df"] = _niu_rows_to_df(grown)
                st.session_state["niu_count_anchor"] = len(grown)
                st.session_state["niu_rev"] += 1
                st.rerun()
        else:
            st.caption("Tap a cell to edit, or use `+` at the bottom of the table to add rows.")
            edited_niu = st.data_editor(
                st.session_state["niu_table_seed_df"],
                key=f"niu_table_{niu_rev}",
                num_rows="dynamic",
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Edge Type": st.column_config.SelectboxColumn(
                        "Edge Type",
                        options=edge_opts_niu,
                        width="medium",
                        required=True,
                    ),
                    "b (in)": st.column_config.NumberColumn(
                        "b (in)",
                        min_value=0.0001,
                        max_value=100.0,
                        step=0.05,
                        format="%.4f",
                        width="small",
                        required=True,
                    ),
                    "t (in)": st.column_config.NumberColumn(
                        "t (in)",
                        min_value=0.0001,
                        max_value=10.0,
                        step=0.005,
                        format="%.4f",
                        width="small",
                        required=True,
                    ),
                },
            )
            st.session_state["niu_rows"] = _df_to_niu_rows(edited_niu)

    with col_right:
        with st.expander("📐 Segment Geometry Guide (bᵢ, tᵢ) & Equation", expanded=True):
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

    valid_niu_segs = [
        {"edge": r["edge"], "b": float(r["b"]), "t": float(r["t"])}
        for r in st.session_state["niu_rows"]
        if r.get("edge") is not None and r.get("b") is not None and r.get("t") is not None
    ]

    if sel_mat is None or niu_fcy is None or len(valid_niu_segs) == 0:
        st.info("Select a **Material**, enter **Fcy (ksi)**, and complete at least one segment (`Edge Type`, `b`, `t`) to calculate $F_{cc}$.")
        if sel_mat is not None:
            st.image(
                get_blank_niu_chart_png(solver.NIU_CHART_DATA[sel_mat]["form"]),
                caption=f"Niu Reference Chart — {sel_mat}.",
                use_container_width=True,
            )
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
                st.metric("Total Area", f"{niu_res.total_area:.4f} in²")
            with m3:
                st.metric("Crippling Load (Pcc)", f"{niu_res.total_load_contrib:.2f} kips")

            for w in niu_res.warnings:
                st.warning(w)

            # Mobile-friendly compact summary table (fits narrow phone screens cleanly)
            compact_niu_df = pd.DataFrame([
                {
                    "#": s.index,
                    "Edge": _short_edge_label(s.edge),
                    "b/t": round(s.bt, 2),
                    "Fcc (ksi)": round(s.fcc, 2),
                }
                for s in niu_res.segments
            ])
            st.dataframe(
                compact_niu_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "#": st.column_config.NumberColumn("#", width="small"),
                    "Edge": st.column_config.TextColumn("Edge", width="small"),
                    "b/t": st.column_config.NumberColumn("b/t", format="%.2f", width="small"),
                    "Fcc (ksi)": st.column_config.NumberColumn("Fcc (ksi)", format="%.2f", width="small"),
                },
            )

            with st.expander("📋 Full Segment Details (b, t, Area, Load & Regime)", expanded=False):
                full_niu_df = pd.DataFrame([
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
                st.dataframe(full_niu_df, use_container_width=True, hide_index=True)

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

        st.markdown("##### 2. Angle Units Definition")
        nctrl1, nctrl2 = st.columns([1.0, 1.35])
        with nctrl1:
            n_angles = st.number_input(
                "Number of Angles",
                min_value=1,
                max_value=50,
                value=int(st.session_state["needham_count_anchor"]),
                step=1,
                key=f"need_count_input_{ver}_{st.session_state['needham_rev']}",
            )
        with nctrl2:
            mode_options = ["📱 Cards (Mobile)", "🖥️ Table (Desktop)"]
            need_mode = st.radio(
                "Input View",
                options=mode_options,
                index=mode_options.index(st.session_state["needham_input_mode"]),
                horizontal=True,
                key="needham_mode_radio",
            )

        if need_mode != st.session_state["needham_input_mode"]:
            st.session_state["needham_input_mode"] = need_mode
            st.session_state["needham_table_seed_df"] = _needham_rows_to_df(st.session_state["needham_rows"])
            st.session_state["needham_count_anchor"] = max(1, len(st.session_state["needham_rows"]))
            st.session_state["needham_rev"] += 1
            st.rerun()

        if int(n_angles) != int(st.session_state["needham_count_anchor"]):
            resized = _resize_rows(st.session_state["needham_rows"], int(n_angles), _make_empty_needham_rows)
            st.session_state["needham_rows"] = resized
            st.session_state["needham_table_seed_df"] = _needham_rows_to_df(resized)
            st.session_state["needham_count_anchor"] = int(n_angles)
            st.session_state["needham_rev"] += 1
            st.rerun()

        need_rev = st.session_state["needham_rev"]
        edge_opts_need = ["Two Edges Free", "One Edge Free", "No Edge Free"]

        if st.session_state["needham_input_mode"] == "📱 Cards (Mobile)":
            updated_u_rows: List[Dict[str, Any]] = []
            delete_u_idx: Optional[int] = None

            for idx, row in enumerate(st.session_state["needham_rows"]):
                with st.container(border=True):
                    hdr_c1, hdr_c2 = st.columns([4.0, 1.0])
                    with hdr_c1:
                        st.markdown(f'<span class="card-badge">Angle Unit #{idx + 1}</span>', unsafe_allow_html=True)
                    with hdr_c2:
                        if len(st.session_state["needham_rows"]) > 1:
                            if st.button("🗑️", key=f"need_del_{need_rev}_{idx}", help=f"Remove Angle Unit #{idx + 1}", use_container_width=True):
                                delete_u_idx = idx

                    cur_edge = _clean_str(row.get("edge"))
                    e_idx = edge_opts_need.index(cur_edge) if cur_edge in edge_opts_need else None
                    edge_val = st.selectbox(
                        "Edge Condition",
                        options=edge_opts_need,
                        index=e_idx,
                        placeholder="Select edge condition...",
                        key=f"need_c_edge_{need_rev}_{idx}",
                    )
                    dc1, dc2, dc3 = st.columns(3)
                    with dc1:
                        a_val = st.number_input(
                            "Flange a (in)",
                            min_value=0.0001,
                            max_value=100.0,
                            value=_clean_float(row.get("a")),
                            step=0.05,
                            format="%.4f",
                            placeholder="a (in)",
                            key=f"need_c_a_{need_rev}_{idx}",
                        )
                    with dc2:
                        b_val = st.number_input(
                            "Flange b (in)",
                            min_value=0.0001,
                            max_value=100.0,
                            value=_clean_float(row.get("b")),
                            step=0.05,
                            format="%.4f",
                            placeholder="b (in)",
                            key=f"need_c_b_{need_rev}_{idx}",
                        )
                    with dc3:
                        t_val = st.number_input(
                            "Thick. t (in)",
                            min_value=0.0001,
                            max_value=10.0,
                            value=_clean_float(row.get("t")),
                            step=0.005,
                            format="%.4f",
                            placeholder="t (in)",
                            key=f"need_c_t_{need_rev}_{idx}",
                        )
                    updated_u_rows.append({"edge": edge_val, "a": a_val, "b": b_val, "t": t_val})

            st.session_state["needham_rows"] = updated_u_rows

            if delete_u_idx is not None:
                rem = [r for i, r in enumerate(updated_u_rows) if i != delete_u_idx]
                st.session_state["needham_rows"] = rem
                st.session_state["needham_table_seed_df"] = _needham_rows_to_df(rem)
                st.session_state["needham_count_anchor"] = len(rem)
                st.session_state["needham_rev"] += 1
                st.rerun()

            if st.button("➕ Add Angle Unit", key=f"need_add_btn_{need_rev}", use_container_width=True):
                grown = updated_u_rows + _make_empty_needham_rows(1)
                st.session_state["needham_rows"] = grown
                st.session_state["needham_table_seed_df"] = _needham_rows_to_df(grown)
                st.session_state["needham_count_anchor"] = len(grown)
                st.session_state["needham_rev"] += 1
                st.rerun()
        else:
            st.caption("Tap a cell to edit, or use `+` at the bottom of the table to add rows.")
            edited_need = st.data_editor(
                st.session_state["needham_table_seed_df"],
                key=f"needham_table_{need_rev}",
                num_rows="dynamic",
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Edge Condition": st.column_config.SelectboxColumn(
                        "Edge Condition",
                        options=edge_opts_need,
                        width="medium",
                        required=True,
                    ),
                    "a (in)": st.column_config.NumberColumn(
                        "a (in)", min_value=0.0001, max_value=100.0, step=0.05, format="%.4f", width="small", required=True
                    ),
                    "b (in)": st.column_config.NumberColumn(
                        "b (in)", min_value=0.0001, max_value=100.0, step=0.05, format="%.4f", width="small", required=True
                    ),
                    "t (in)": st.column_config.NumberColumn(
                        "t (in)", min_value=0.0001, max_value=10.0, step=0.005, format="%.4f", width="small", required=True
                    ),
                },
            )
            st.session_state["needham_rows"] = _df_to_needham_rows(edited_need)

        use_area_w = st.checkbox(
            "Weight section average by full unit area Ai = (ai + bi)·ti (Recommended for variable-thickness sections)",
            value=bool(st.session_state["needham_area_weight"]),
            help="Identical to (ai + bi) weighting when all angle units share the same thickness t.",
        )
        st.session_state["needham_area_weight"] = use_area_w

    with ncol_r:
        with st.expander("📏 Angle Units Guide (a, b, t) & Equations", expanded=True):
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

    valid_need_units = [
        {"edge": r["edge"], "a": float(r["a"]), "b": float(r["b"]), "t": float(r["t"])}
        for r in st.session_state["needham_rows"]
        if r.get("edge") is not None and r.get("a") is not None and r.get("b") is not None and r.get("t") is not None
    ]

    if need_E is None or need_fcy is None or len(valid_need_units) == 0:
        st.info("Enter **E (ksi)**, **Fcy (ksi)**, and complete at least one angle unit (`Edge Condition`, `a`, `b`, `t`) to calculate $F_{cc}$.")
        st.image(
            get_blank_needham_chart_png(),
            caption="Needham Dimensionless Crippling Curve (Bruhn Fig. C7.2).",
            use_container_width=True,
        )
    else:
        try:
            need_res = solver.solve_needham(float(need_E), float(need_fcy), valid_need_units, use_area_weighting=use_area_w)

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
                st.metric("Fcc (Graph)", f"{need_res.fcc_graph:.2f} ksi")

            for w in need_res.warnings:
                st.warning(w)

            # Mobile-friendly compact summary table
            compact_need_df = pd.DataFrame([
                {
                    "#": u.index,
                    "Edge": _short_edge_label(u.edge),
                    "b'/t": round(u.bp_t, 2),
                    "Form. (ksi)": round(u.fcc_formula, 2),
                    "Graph (ksi)": round(u.fcc_graph, 2),
                }
                for u in need_res.units
            ])
            st.dataframe(
                compact_need_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "#": st.column_config.NumberColumn("#", width="small"),
                    "Edge": st.column_config.TextColumn("Edge", width="small"),
                    "b'/t": st.column_config.NumberColumn("b'/t", format="%.2f", width="small"),
                    "Form. (ksi)": st.column_config.NumberColumn("Form.", format="%.2f", width="small"),
                    "Graph (ksi)": st.column_config.NumberColumn("Graph", format="%.2f", width="small"),
                },
            )

            with st.expander("📋 Full Angle Unit Details (a, b, t, Ce, Cut-off, Area & Status)", expanded=False):
                full_need_df = pd.DataFrame([
                    {
                        "Unit #": f"#{u.index}",
                        "Edge Condition": u.edge,
                        "Ce": u.ce,
                        "a (in)": round(u.a, 4),
                        "b (in)": round(u.b, 4),
                        "t (in)": round(u.t, 4),
                        "b'/t": round(u.bp_t, 2),
                        "Cut-off (b'/t)": round(u.cutoff_bp_t, 2),
                        "Area Ai (in²)": round(u.area, 4),
                        "Fcc Formula (ksi)": round(u.fcc_formula, 2),
                        "Fcc Graph (ksi)": round(u.fcc_graph, 2),
                        "Status": u.status,
                    }
                    for u in need_res.units
                ])
                st.dataframe(full_need_df, use_container_width=True, hide_index=True)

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
        with st.expander("📊 g-Factor Cutting Guide & Active Formula", expanded=True):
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
                st.metric("Fcc (Formula)", f"{ger_res.fcc_formula_raw:.2f} ksi")
            with gk3:
                st.metric("Fcc (Graph)", f"{ger_res.fcc_graph_raw:.2f} ksi")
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
# TAB 4: METHODOLOGY & FORMULA REFERENCE (MOBILE-SAFE TABLES & EQUATIONS)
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
            {"Edge Condition": "Two Edges Free (standalone angle)", "Ce": 0.316},
            {"Edge Condition": "One Edge Free (channel / Z-section)", "Ce": 0.342},
            {"Edge Condition": "No Edge Free (closed box / tube)", "Ce": 0.366},
        ]),
        use_container_width=True,
        hide_index=True,
    )

    st.divider()
    st.markdown("##### 3. Gerard Method — *Bruhn* Sections C7.4 & C7.6 (Gerard, January 1958)")
    c_f1, c_f2, c_f3 = st.columns(3)
    with c_f1:
        st.markdown('<div class="formula-box">', unsafe_allow_html=True)
        st.markdown("**Distorted Edges (Fig. C7.7)**")
        st.latex(r"\frac{F_{cs}}{F_{cy}} = 0.56\left[\frac{g t^2}{A}\left(\frac{E}{F_{cy}}\right)^{1/2}\right]^{0.85}")
        st.markdown("</div>", unsafe_allow_html=True)
    with c_f2:
        st.markdown('<div class="formula-box">', unsafe_allow_html=True)
        st.markdown("**Straight Edges (Fig. C7.8)**")
        st.latex(r"\frac{F_{cs}}{F_{cy}} = 0.67\left[\frac{g t^2}{A}\left(\frac{E}{F_{cy}}\right)^{1/2}\right]^{0.40}")
        st.markdown("</div>", unsafe_allow_html=True)
    with c_f3:
        st.markdown('<div class="formula-box">', unsafe_allow_html=True)
        st.markdown("**Two-Corner (Fig. C7.9)**")
        st.latex(r"\frac{F_{cs}}{F_{cy}} = 3.2\left[\frac{t^2}{A}\left(\frac{E}{F_{cy}}\right)^{1/3}\right]^{0.75}")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("**Bruhn Table C7.1 — Gerard Maximum Crippling Stress Cut-Off Values**")
    st.dataframe(
        pd.DataFrame([
            {
                "Section Type": k,
                "Chart": v["fig_ref"].replace("Bruhn ", ""),
                "Uses g": "Yes" if v["uses_g"] else "No",
                "Cut-off": f"{v['cutoff_factor']:.1f} × Fcy",
            }
            for k, v in solver.GERARD_CONFIG.items()
        ]),
        use_container_width=True,
        hide_index=True,
    )
