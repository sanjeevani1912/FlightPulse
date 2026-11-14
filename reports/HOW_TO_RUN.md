# How to run FlightPulse on another computer

How to get the project running on a laptop or desktop that has nothing installed: a quick path for the dashboard (about 10 minutes, no data download) and a full path that reproduces every result. Run times quoted below were measured on an 8-core desktop.


## A0. What you need

| Item | Notes |
|---|---|
| A laptop with 8 GB RAM or more, about 3 GB free disk | The dashboard alone needs very little; the full pipeline peaks at about 3 GB of RAM |
| **Python 3.11 or newer** | From python.org (tick "Add Python to PATH" on Windows) |
| **Git** (optional) | From git-scm.com. Without Git you can download a zip from GitHub |
| A GitHub account | Only needed if the repository `sanjeevani1912/FlightPulse` is private; a public repository can be cloned without signing in |
| Internet | Only to download the code, the packages, and (for the full path) the 243 MB of data |

## A1. Get the code

**With Git** (a browser window asks you to sign in to GitHub the first time):
```bash
git clone https://github.com/sanjeevani1912/FlightPulse.git
cd FlightPulse
```
**Without Git:** open the repository on github.com while signed in, click **Code > Download ZIP**, unzip it, and open a terminal inside the unzipped folder.

## A2. Quick path: just the dashboard (about 10 minutes)

The repository already contains the small tables, the trained Model A, and the charts the dashboard needs, so you do **not** need to download the BTS data for this.

**Windows (PowerShell)**
```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\streamlit.exe run dashboard\app.py
```
**macOS / Linux**
```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/streamlit run dashboard/app.py
```
A browser tab opens at `http://localhost:8501`. If Streamlit asks for an email, press Enter.

If `pip install -r requirements.txt` fails on a package version (the file pins the exact versions used when the project was built), install the main packages without pins instead:
```bash
.venv/bin/python -m pip install pandas pyarrow scipy statsmodels scikit-learn xgboost shap matplotlib seaborn streamlit plotly requests psutil nbformat nbclient ipykernel
```
(on Windows use `.venv\Scripts\python.exe`).

## A3. See the notebooks

The nine notebooks in `notebooks/` already contain their outputs, so you can read them **without running anything**: open them on GitHub, or in VS Code (install the "Jupyter" extension and choose the `.venv` Python as the kernel).
To run them yourself: `.venv/bin/python -m pip install notebook`, then `.venv/bin/jupyter notebook notebooks/`. Several cells read `data/processed/*.parquet`; those files only exist after the full path (A4). Without them those cells print a message, and the saved outputs are still visible.

## A4. Full path: reproduce everything (about 30 to 90 minutes)

Run from the project folder (Windows: use `.venv\Scripts\python.exe` and backslashes; macOS/Linux: `.venv/bin/python`):
```bash
python scripts/00_download_data.py        # 8 BTS zip files, 243 MB (slow server: 5 to 40 minutes)
python scripts/01_load_raw.py             # about 1 minute
python scripts/02_quality_and_clean.py    # about 1 minute
python scripts/03_eda.py                  # about 1 minute
python scripts/04_metrics_stats.py        # about 2 minutes
python scripts/05_clustering.py           # under 1 minute
python scripts/06_features.py             # about 1 minute (includes the leakage test)
python scripts/07_train_models.py A       # about 6 minutes on an 8-core desktop
python scripts/07_train_models.py B       # about 9 minutes on an 8-core desktop
python scripts/09_explain.py A
python scripts/09_explain.py B
python scripts/10_export_dashboard_data.py
python scripts/11_make_summary.py
```
Those times were measured on an 8-core desktop; a typical laptop may take 2 to 4 times longer for the two model scripts. To limit CPU use set `FLIGHTPULSE_JOBS=2` (PowerShell: `$env:FLIGHTPULSE_JOBS=2`). Every script skips finished work, so if it is interrupted just run the same command again. Results should match the ones in this repository (seed 42), up to tiny differences from library versions.

If the BTS download is slow or fails, open each of these links in a browser, save the file **without unzipping or renaming** into `data/raw`, and carry on with the next script:
`https://www.transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2026_<m>.zip` for m = 1 to 8.

## A5. What to open, in what order

1. `README.md`: the one-page overview with the key results.
2. `reports/management_summary.md`: the one-page summary for a manager.
3. `notebooks/01` to `09`: the story phase by phase, with real outputs.
4. The dashboard (A2).
5. `reports/Flight_Delay_Project_Study_Guide.md`: explanations, recap questions and answers (Part 2 near the end).
6. `decision_log.md`: every decision with its reasons, and the limitations.

## A6. If something goes wrong

| Problem | Fix |
|---|---|
| `Missing files: ...` shown in the dashboard | You have an incomplete copy. Re-download the repository, or run scripts 00, 01, 02, 04 (A4) |
| Port 8501 already in use | Add `--server.port 8502` to the Streamlit command |
| `ModuleNotFoundError` | The virtual environment is not active or the install failed. Use the full path `.venv/.../python` as shown above and re-run the install |
| `pip` cannot find a pinned version | Use the unpinned install line in A2 |
| Dashboard looks white or unstyled | Run it from the project folder (the theme file is `.streamlit/config.toml`) |
| A script says `MISSING INPUT` | Run the previous script first (the order in A4) |
| Very slow model training | Use a smaller machine setting: `FLIGHTPULSE_JOBS=2`, or skip the full path and use the quick path |
