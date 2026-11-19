"""Train and compare purchase prediction models on prepared UCI retail data."""

import pandas as pd

from src.data_pipeline import DATASET_LABEL, PROCESSED_DATA, validate_customer_data
from src.modeling import train_models


def main() -> None:
    if not PROCESSED_DATA.is_file():
        raise SystemExit(
            "Prepared UCI customer data not found. Run `python -m src.download_data` "
            "and `python -m src.prepare_data` first."
        )
    data = pd.read_csv(PROCESSED_DATA)
    validate_customer_data(data)
    results = train_models(data, dataset_label=DATASET_LABEL)
    chosen = results.loc[results["selected"]].iloc[0]
    print(f"Trained all four models using {len(data):,} real eligible customers.")
    print(f"Selected on validation PR-AUC: {chosen['model']} ({chosen['validation_pr_auc']:.4f})")
    print(f"Held-out test PR-AUC: {chosen['test_pr_auc']:.4f}")
    print("Detailed metrics: reports/model_comparison.csv")


if __name__ == "__main__":
    main()
