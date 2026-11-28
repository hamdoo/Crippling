# Crippling Stress Analysis Tool (Mobile-Responsive Streamlit Web App)

A clean, mobile-responsive web application for aerospace thin-walled compression member **crippling stress ($F_{cc}$)** analysis implementing three classical methods:

1. **Niu Method** — M. C.-Y. Niu, *Airframe Structural Design*, Section 5.3 (Figs. 5.3.2 & 5.3.3)
2. **Needham Method** — E. F. Bruhn, Section C7.2 & R. A. Needham (April 1954)
3. **Gerard Method** — E. F. Bruhn, Sections C7.4, C7.6 (Table C7.1, Figs. C7.7–C7.9) & G. Gerard (January 1958)

## Key Features
- **Mobile-First Tabs & Input Layouts**:
  - Concise single-row touch-friendly tabs (`Niu`, `Needham`, `Gerard`, `Reference`) that fit cleanly on smartphone screens.
  - **Dual Synchronized Input View**: Switch seamlessly between **📱 Cards (Mobile)** (large touch-friendly inputs per segment/angle) and **🖥️ Table (Desktop)** (`st.data_editor` with compact column widths) without losing any entered data.
  - **Compact Mobile Results Tables**: Essential results (`#`, `Edge`, `b/t`, `Fcc`) fit without horizontal scrolling, paired with an expandable full engineering audit table.
  - iOS Safari auto-zoom prevention (`16px` mobile inputs), 44px touch targets, horizontally scrollable LaTeX boxes, and auto-collapsing mobile sidebar.
- **Native LaTeX Equations & High-Res 300 DPI Engineering Diagrams**: Crisp programmatic charts with live user operating points overlaid.
- **Clean Empty-Start Inputs**: Every input field and segment/angle row starts empty so users enter their exact design parameters.
- **Full Import/Export**: Export `.txt` reports, `.json` projects, and `.png` charts; import `.json` or legacy desktop `.txt` files.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Community Cloud
1. Upload all files in this folder (including `.streamlit/config.toml`) to your GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**, select your repo and `app.py`, and click **Deploy**.
