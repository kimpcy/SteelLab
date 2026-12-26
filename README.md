# SteelLab — Steel Property Explorer

**Materials Informatics | Python | Machine Learning | Bayesian Optimization**

An educational research prototype for screening steel compositions and exploring the trade-off between tensile strength and ductility.

**Status:** Research prototype; not validated for industrial design or manufacturing. Repository is private while the upstream experimental dataset's redistribution terms are being checked. Experimental data and fitted binaries are **not included**.

## Features
- Predict yield strength (MPa), ultimate tensile strength (MPa), and elongation (%) using 13 elemental weight percentages.
- Compare a baseline, Random Forest and Gaussian Process with grouped train/test separation and cross-validation.
- Tune Random Forest parameters, evaluate MAE/RMSE/R², and inspect held-out permutation importance.
- Perform **retrospective, discrete** Bayesian candidate selection via Gaussian-process expected improvement.
- Compare Bayesian selection against random search over 30 paired initializations; neither method is assumed superior.
- Explore the **observed** strength–ductility Pareto front (not newly synthesized alloys).
- Use a Streamlit dashboard to select known compositions, screen predictions, inspect validation and download a prediction CSV.

## Setup

Recommended: Python 3.12 (64-bit) on Windows.

```powershell
py -3.12 -m pip install -r requirements-dashboard.txt
py -3.12 -m pip install matminer
py -3.12 fetch_data.py
py -3.12 advanced.py
py -3.12 -m streamlit run app.py
```

Open the local Streamlit address printed in the terminal (often http://localhost:8501).

The `fetch_data.py` step requires internet access and downloads the dataset from **Matminer** into a local `data/` folder. Model training will write figures, metrics, and fitted models to local `advanced_results/`. These outputs are intentionally not committed.

For a simple modeling and Bayesian-search workflow:

```powershell
py -3.12 steel.py --csv data/steel_strength.csv --out experimental_results
```

For terminal prediction after advanced training:

```powershell
py -3.12 predict.py
```

### Testing

```powershell
py -3.12 -m unittest discover -s tests -v
```

**Important:** The repository version has been assembled from the tested local V3 source, but the complete remote GitHub checkout and fresh-install workflow have **not yet been verified end to end**.

## Data

Source: Matminer dataset `steel_strength` (312 records in the source dataset), originally compiled from Citrine. Matminer documentation: https://hackingmaterials.lbl.gov/matminer/dataset_summary.html

The 13 composition features are `c, mn, si, cr, ni, mo, v, n, nb, co, w, al, ti` in wt%.

No experimental raw CSV is distributed in this repository. Before sharing it, verify both the original data license and redistribution rights; independently downloaded records are not automatically ours to republish.

## Method and research limitations

- The composition-grouped 75/25 split helps limit leakage between identical compositions. This does not substitute for external validation by alloy family or production process.
- Property predictions omit heat treatment, processing route and microstructure; input range checks do not prove an unobserved multi-element composition is feasible.
- In the exploratory optimization, choices are limited to compositions already in the dataset. The search is simulated over historical measurements, not experimental synthesis or prospective alloy discovery.
- Illustrative multiobjective utility: `0.5 * (UTS / 2000) + 0.5 * (elongation / 20)`. Weights are not engineering constraints.
- Paired searches use equal evaluation budgets and common starting points; experimental results to date **do not show clear Bayesian superiority**.
- The observed Pareto front is descriptive and has access to the full retrospective set.
- R² is not percentage accuracy. Elongation MAE is in percentage **points**.
- Load only trusted `joblib` model files. Do not treat displayed values as certified material properties.

## Files
- `steel.py`: first-stage models and discrete Bayesian search.
- `advanced.py`: yield/UTS/elongation training, model selection, 30 repeated search comparisons, Pareto analysis.
- `app.py`, `dashboard_core.py`: interactive Streamlit predictor and result explorer.
- `fetch_data.py`: opt-in dataset download.
- `predict.py`: terminal interface.
- `tests/`: unit tests.
- `requirements*.txt`: Python dependencies.

## Use in a portfolio

This is a self-directed **educational** applied machine-learning project, not a peer-reviewed publication or an experimentally validated new steel alloy. Future research could add process information, calibrated prediction intervals, alloy family validation and prospective tests.
