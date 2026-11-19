"""Prepare leakage-safe customer purchase features from UCI Online Retail."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

DATASET_NAME = "UCI Online Retail"
DATASET_LABEL = "UCI Online Retail (real transactional data)"
DATASET_URL = "https://archive.ics.uci.edu/dataset/352/online+retail"
DATASET_ARCHIVE_URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
DATASET_LICENSE = "Creative Commons Attribution 4.0 International (CC BY 4.0)"
RAW_DATA = Path("data/raw/Online Retail.xlsx")
PROCESSED_DATA = Path("data/processed/customer_purchase_uci.csv")
DATA_SUMMARY = Path("reports/data_summary.json")
REPORT_PATH = Path("reports/model_comparison.csv")
CURVES_PATH = Path("reports/validation_curves.json")
FINAL_RESULTS_PATH = Path("reports/final_results.txt")
CUSTOMER_ID_COLUMN = "CustomerID"
TARGET_COLUMN = "purchase_next_30d"
PREDICTION_HORIZON = pd.Timedelta(days=30)
RAW_COLUMNS = {
    "InvoiceNo",
    "StockCode",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
}
FEATURE_COLUMNS = [
    "total_orders",
    "total_items",
    "total_spend",
    "unique_products",
    "active_days",
    "days_since_last_purchase",
    "history_days",
    "average_order_value",
    "average_items_per_order",
    "average_unit_price",
]


def load_transactions(path: str | Path = RAW_DATA) -> pd.DataFrame:
    """Load real UCI transactions and remove cancellations/invalid sales lines."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"UCI Online Retail workbook not found at {path}. Run "
            "`python -m src.download_data` to fetch the CC BY 4.0 source."
        )
    raw = pd.read_excel(path, engine="openpyxl")
    missing = RAW_COLUMNS.difference(raw.columns)
    if missing:
        raise ValueError(f"Online Retail workbook is missing columns: {', '.join(sorted(missing))}")
    raw_rows = len(raw)
    transactions = raw.drop_duplicates().copy()
    transactions["InvoiceNo"] = transactions["InvoiceNo"].astype("string").str.strip()
    transactions["StockCode"] = transactions["StockCode"].astype("string").str.strip()
    transactions["InvoiceDate"] = pd.to_datetime(transactions["InvoiceDate"], errors="coerce")
    for column in ("Quantity", "UnitPrice", "CustomerID"):
        transactions[column] = pd.to_numeric(transactions[column], errors="coerce")
    transactions = transactions.dropna(
        subset=["InvoiceNo", "StockCode", "InvoiceDate", "Quantity", "UnitPrice", "CustomerID"]
    )
    transactions = transactions.loc[
        ~transactions["InvoiceNo"].str.upper().str.startswith("C")
        & transactions["Quantity"].gt(0)
        & transactions["UnitPrice"].gt(0)
    ].copy()
    if transactions.empty:
        raise ValueError("The workbook contains no valid, non-cancelled customer purchases.")
    transactions[CUSTOMER_ID_COLUMN] = transactions[CUSTOMER_ID_COLUMN].astype("int64")
    transactions["_revenue"] = transactions["Quantity"] * transactions["UnitPrice"]
    transactions["_activity_date"] = transactions["InvoiceDate"].dt.normalize()
    transactions.attrs["raw_rows"] = raw_rows
    return transactions.sort_values("InvoiceDate").reset_index(drop=True)


def build_customer_dataset(transactions: pd.DataFrame) -> pd.DataFrame:
    """Use all eligible customers and a fixed 30-day future transaction label."""
    missing = RAW_COLUMNS.difference(transactions.columns)
    if missing:
        raise ValueError(f"Transactions are missing columns: {', '.join(sorted(missing))}")
    if transactions.empty:
        raise ValueError("Transactions contain no rows.")
    clean = transactions.copy()
    clean["InvoiceDate"] = pd.to_datetime(clean["InvoiceDate"], errors="coerce")
    clean = clean.dropna(subset=["InvoiceNo", "StockCode", "InvoiceDate", "Quantity", "UnitPrice", "CustomerID"])
    clean = clean.loc[
        ~clean["InvoiceNo"].astype(str).str.upper().str.startswith("C")
        & pd.to_numeric(clean["Quantity"], errors="coerce").gt(0)
        & pd.to_numeric(clean["UnitPrice"], errors="coerce").gt(0)
    ].copy()
    clean[CUSTOMER_ID_COLUMN] = pd.to_numeric(clean[CUSTOMER_ID_COLUMN], errors="coerce")
    clean = clean.dropna(subset=[CUSTOMER_ID_COLUMN])
    clean[CUSTOMER_ID_COLUMN] = clean[CUSTOMER_ID_COLUMN].astype("int64")
    clean["Quantity"] = pd.to_numeric(clean["Quantity"], errors="coerce")
    clean["UnitPrice"] = pd.to_numeric(clean["UnitPrice"], errors="coerce")
    clean["_revenue"] = clean["Quantity"] * clean["UnitPrice"]
    clean["_activity_date"] = clean["InvoiceDate"].dt.normalize()

    cutoff = clean["InvoiceDate"].max() - PREDICTION_HORIZON
    history = clean.loc[clean["InvoiceDate"] < cutoff].copy()
    future = clean.loc[
        clean["InvoiceDate"].between(cutoff, cutoff + PREDICTION_HORIZON, inclusive="both")
    ]
    if history.empty:
        raise ValueError("No historical purchases are available before the final 30-day window.")

    features = history.groupby(CUSTOMER_ID_COLUMN, sort=True).agg(
        total_orders=("InvoiceNo", "nunique"),
        total_items=("Quantity", "sum"),
        total_spend=("_revenue", "sum"),
        unique_products=("StockCode", "nunique"),
        active_days=("_activity_date", "nunique"),
        first_purchase=("InvoiceDate", "min"),
        last_purchase=("InvoiceDate", "max"),
        average_unit_price=("UnitPrice", "mean"),
    )
    orders = history.groupby([CUSTOMER_ID_COLUMN, "InvoiceNo"], sort=False).agg(
        order_value=("_revenue", "sum"),
        order_items=("Quantity", "sum"),
    )
    order_summary = orders.groupby(level=0).agg(
        average_order_value=("order_value", "mean"),
        average_items_per_order=("order_items", "mean"),
    )
    features = features.join(order_summary)
    features["days_since_last_purchase"] = (
        (cutoff - features["last_purchase"]).dt.total_seconds() / 86_400
    ).clip(lower=0)
    features["history_days"] = (
        (cutoff - features["first_purchase"]).dt.total_seconds() / 86_400
    ).clip(lower=0)
    features = features[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan).fillna(0)
    features[CUSTOMER_ID_COLUMN] = features.index.astype("int64")
    future_buyers = set(future[CUSTOMER_ID_COLUMN].unique())
    features[TARGET_COLUMN] = features[CUSTOMER_ID_COLUMN].isin(future_buyers).astype("int8")

    if features[TARGET_COLUMN].nunique() != 2:
        counts = features[TARGET_COLUMN].value_counts().to_dict()
        raise ValueError(
            "The final 30-day window must contain both purchasers and non-purchasers "
            f"to train; class counts are {counts}."
        )
    result = features[[CUSTOMER_ID_COLUMN, *FEATURE_COLUMNS, TARGET_COLUMN]].reset_index(drop=True)
    result.attrs["prediction_cutoff"] = cutoff.isoformat()
    result.attrs["eligible_customers"] = len(result)
    return result


def prepare_dataset(
    raw_path: str | Path = RAW_DATA,
    output_path: str | Path = PROCESSED_DATA,
) -> pd.DataFrame:
    """Build and persist features for every eligible real customer."""
    transactions = load_transactions(raw_path)
    data = build_customer_dataset(transactions)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_path, index=False)
    DATA_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "dataset_name": DATASET_NAME,
        "dataset_url": DATASET_URL,
        "license": DATASET_LICENSE,
        "synthetic": False,
        "source_rows": int(transactions.attrs.get("raw_rows", len(transactions))),
        "valid_purchase_lines": int(len(transactions)),
        "eligible_customers": int(len(data)),
        "customers_with_future_purchase": int(data[TARGET_COLUMN].sum()),
        "transaction_invoices": int(transactions["InvoiceNo"].nunique()),
        "unique_products": int(transactions["StockCode"].nunique()),
        "prediction_cutoff": data.attrs["prediction_cutoff"],
        "target_horizon_days": int(PREDICTION_HORIZON.days),
        "event_distribution": {
            "purchase lines": int(len(transactions)),
            "invoices": int(transactions["InvoiceNo"].nunique()),
            "customers": int(transactions[CUSTOMER_ID_COLUMN].nunique()),
        },
    }
    DATA_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return data


def validate_customer_data(data: pd.DataFrame, require_target: bool = True) -> None:
    """Check the modelling schema and numerical feature values."""
    required = set(FEATURE_COLUMNS)
    if require_target:
        required.add(TARGET_COLUMN)
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Customer data is missing columns: {', '.join(sorted(missing))}")
    if data.empty:
        raise ValueError("Customer data contains no records.")
    numeric = data[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().all(axis=None):
        raise ValueError("Customer data contains no usable numeric feature values.")
    invalid = data[FEATURE_COLUMNS].notna() & numeric.isna()
    if invalid.any(axis=None):
        raise ValueError("Customer feature values must be numeric.")
    if np.isinf(numeric.to_numpy(dtype=float)).any():
        raise ValueError("Customer feature values cannot be infinite.")
