"""Prepare leakage-safe UCI Online Retail customer training records."""

from src.data_pipeline import PROCESSED_DATA, prepare_dataset


if __name__ == "__main__":
    try:
        customers = prepare_dataset()
        buyers = int(customers["purchase_next_30d"].sum())
        print(
            f"Prepared {len(customers):,} eligible real customers ({buyers:,} "
            f"purchase in the next 30 days) at {PROCESSED_DATA}."
        )
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"Data preparation failed: {error}") from error
