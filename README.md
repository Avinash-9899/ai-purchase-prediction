# Customer Purchase Prediction

A reproducible local college-project application that prepares real customer purchase features from the UCI Online Retail dataset, trains four classification algorithms, compares their measured outcomes, and serves the results in a Streamlit dashboard. The project does not generate synthetic customers or synthetic model metrics.

## Dataset and attribution

The app uses the publicly available [UCI Online Retail dataset](https://doi.org/10.24432/C5BW33), distributed under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** license. It contains transactions from a UK-based, non-store online retailer between December 2010 and December 2011. See [`docs/DATASET.md`](docs/DATASET.md) for the full citation, license link, source archive, and preprocessing details.

The workbook is downloaded from UCI and kept locally at `data/raw/Online Retail.xlsx`. Raw and customer-level files are ignored by Git because the processed records include source customer identifiers. The dashboard hides those identifiers.

## Requirements and local setup

Python 3.11 is recommended. On Windows PowerShell, from the repository root:

```powershell
$python = "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe"
& $python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m src.download_data
python -m src.prepare_data
python -m src.train_models
streamlit run app.py
```

Open the localhost URL printed by Streamlit (by default `http://localhost:8501`). Data download and all preprocessing, fitting, scoring, and dashboard serving run locally. The initial download requires an internet connection; subsequent data preparation and model training use the saved workbook.

## Reproducible workflow

1. `python -m src.download_data` fetches the official UCI ZIP archive and safely extracts the workbook.
2. `python -m src.prepare_data` cleans purchase lines and writes customer-level features to `data/processed/customer_purchase_uci.csv`, plus source and cohort metadata to `reports/data_summary.json`.
3. `python -m src.train_models` uses all eligible customers and trains Logistic Regression, Decision Tree, Random Forest, and XGBoost. It writes the model comparison, validation curves, final test summary, and model artifacts.
4. `streamlit run app.py` opens the dashboard. It only uses the UCI processed data and matching saved model; it does not fall back to a demo dataset.

Test the pipeline with:

```powershell
pytest -q
```

## Method and interpretation

The label is whether a customer with historical purchase activity has at least one valid invoice in the 30 days after the prediction cutoff. Customer features use only transactions strictly before the cutoff, set 30 days before the last observed transaction. The exact cutoff is recorded in `reports/data_summary.json`. Every eligible customer is included; there is no upsampling or fixed-size customer sample. Customer identifiers are not model features.

Customers are divided into stratified, reproducible 70/15/15 train, validation, and test partitions. Candidate settings are selected by validation PR-AUC, the classification threshold is tuned using validation F1, and the held-out test partition is evaluated once for the selected model. Detailed aggregate outputs are in `reports/model_comparison.csv`, `reports/validation_curves.json`, and `reports/final_results.txt`. See [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) for feature definitions and evaluation details.

The verified project overview, results, reproducibility steps, and submission limitations are summarized in the [college submission report](docs/COLLEGE_SUBMISSION_REPORT.md).

## Limitations

This is transaction-based prediction—not browsing intent, add-to-cart behavior, cart abandonment, or causal campaign analysis. The source represents one retailer and a historical 2010–2011 period; it does not establish performance for a current retailer or population. Labels describe purchases within this dataset's final 30-day observation window. Model probabilities and suggested actions are estimates, and the dashboard's campaign calculator is explicitly hypothetical. See the dataset and methodology documents before interpreting or submitting results.
