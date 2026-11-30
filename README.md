# Crippling Stress Analysis Tool (v5.2 — Desktop Streamlit Web App)

A desktop-oriented web application for aerospace thin-walled compression member **crippling stress ($F_{cc}$)** analysis implementing three classical methods:

1. **Niu Method** — M. C.-Y. Niu, *Airframe Structural Design*, Section 5.3 (Figs. 5.3.2 & 5.3.3)
2. **Needham Method** — E. F. Bruhn, Section C7.2 & R. A. Needham (April 1954)
3. **Gerard Method** — E. F. Bruhn, Sections C7.4, C7.6 (Table C7.1, Figs. C7.7–C7.9) & G. Gerard (January 1958)

## Key Features (v5.2)
- **Guaranteed 5-Decimal Precision Inputs**: All numeric fields use validated decimal inputs supporting up to **5 decimal places** (e.g. `0.06325`) with zero 2-decimal truncation and automatic Persian/Arabic numeral support.
- **Instant Single-Click `Edge Condition` Dropdowns**: Native `st.selectbox` controls wrapped inside `st.form` open on the very first click and register on the first selection with zero mid-entry reruns.
- **Clean Empty-Start Desktop Workbench**: Every input starts empty; users set the exact number of segments or angles, fill the table smoothly, and click **▶ RUN CALCULATION**.
- **Native LaTeX Equations & High-Res 300 DPI Diagrams**: Live operating points overlaid directly on the engineering curves.
- **Full Import/Export**: Export `.txt` reports (5-decimal precision), `.json` projects, and `.png` charts; import `.json` or legacy desktop `.txt` files.

## Deploy / Update on GitHub & Streamlit Community Cloud
1. Replace `app.py` (and `solver.py`, `diagrams.py`, `README.md`) in your GitHub repository with the files from this folder.
2. Commit and push to `main`.
3. In Streamlit Community Cloud, wait ~30 seconds (or click **Manage app → Reboot app**). Confirm that **`v5.2`** appears in the top banner and sidebar.
