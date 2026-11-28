# Crippling Stress Analysis Tool (Streamlit Web App — Desktop Edition)

A clean, desktop-oriented web application for aerospace thin-walled compression member **crippling stress ($F_{cc}$)** analysis implementing three classical methods:

1. **Niu Method** — M. C.-Y. Niu, *Airframe Structural Design*, Section 5.3 (Figs. 5.3.2 & 5.3.3)
2. **Needham Method** — E. F. Bruhn, Section C7.2 & R. A. Needham (April 1954)
3. **Gerard Method** — E. F. Bruhn, Sections C7.4, C7.6 (Table C7.1, Figs. C7.7–C7.9) & G. Gerard (January 1958)

## Key Features
- **High-Precision 5-Decimal Inputs**: Every numeric input field (geometry, area, thickness, modulus, yield stress, and $g$-factor) supports up to **5 decimal places** (`0.00001`).
- **Single-Click Dropdown Tables**: Segment and angle unit tables use native single-click dropdowns in the `Edge Condition` column—options open immediately on the first click.
- **Desktop Workbench Layout**: Full side-by-side input tables, engineering guides, live calculation metrics, complete audit tables, and interactive 300 DPI charts.
- **Native LaTeX Equations**: All engineering formulas are typeset cleanly without image screenshots.
- **Clean Empty-Start Inputs**: Every input field and table row starts empty so users specify their exact count and parameters.
- **Full Import/Export**: Export `.txt` reports (5-decimal precision), `.json` projects, and `.png` charts; import `.json` or legacy desktop `.txt` files.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Community Cloud
1. Upload all files in this folder (including `.streamlit/config.toml`) to your GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**, select your repo and `app.py`, and click **Deploy**.
