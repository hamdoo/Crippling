# Crippling Stress Analysis Tool (Streamlit Web App)

A clean, responsive web application for aerospace thin-walled compression member **crippling stress ($F_{cc}$)** analysis implementing three classical methods:

1. **Niu Method** — M. C.-Y. Niu, *Airframe Structural Design*, Section 5.3 (Figs. 5.3.2 & 5.3.3)
2. **Needham Method** — E. F. Bruhn, Section C7.2 & R. A. Needham (April 1954)
3. **Gerard Method** — E. F. Bruhn, Sections C7.4, C7.6 (Table C7.1, Figs. C7.7–C7.9) & G. Gerard (January 1958)

## Key Features
- **Native LaTeX Equations**: All engineering formulas are typeset natively (no low-resolution formula screenshots).
- **High-Resolution Programmatic Engineering Diagrams**: Crisp 300 DPI Matplotlib drawings for segment breakdown, Needham angle units, Gerard $g$-factor cutting guide, and log-log charts—with **live user operating points** plotted directly on the curves.
- **Clean Empty-Start Tables & Inputs**: Every input field and table row starts empty; users specify the exact number of segments or angle units and enter their own geometry and material properties.
- **Engineering Validation & Cut-Off Warnings**: Automatic yield cut-off checks, Bruhn Table C7.1 cut-off indicators, and out-of-range extrapolation alerts.
- **Full Import/Export**: Export `.txt` engineering reports, `.json` project files, and high-res `.png` charts; import both `.json` and legacy desktop `.txt` reports.

## Repository Structure
```text
├── app.py                   # Streamlit web UI
├── solver.py                # Pure calculation engine, digitized databases & I/O
├── diagrams.py              # High-resolution engineering figures & live charts
├── requirements.txt         # Python dependencies for Streamlit Community Cloud
├── .streamlit/
│   └── config.toml          # Clean light theme configuration
└── assets/                  # Pre-rendered 300 DPI reference diagrams
```

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Community Cloud
1. Create a new GitHub repository and upload all files in this folder (keeping `.streamlit/config.toml` intact).
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your repository, branch (`main`), and set **Main file path** to `app.py`.
4. Click **Deploy** — your web app will be live in ~1–2 minutes.
