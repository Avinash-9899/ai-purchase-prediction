import io
import zipfile

import joblib
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from src.data_pipeline import (
    CUSTOMER_ID_COLUMN,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    build_customer_dataset,
    load_transactions,
    validate_customer_data,
)
from src.download_data import download_dataset
from src.modeling import load_best_model, predict_customers


def transactions_fixture():
    base = pd.Timestamp("2024-01-01")
    rows = [
        (101, "A", "1", 0, 2, 5.0),
        (101, "A", "2", 0, 1, 3.0),
        (101, "B", "1", 1, 3, 4.0),
        (102, "INV-102", "3", 5, 1, 10.0),
        (103, "D", "4", 2, 2, 4.0),
        (101, "E", "1", 20, 1, 4.0),
        (103, "F", "4", 35, 1, 4.0),
        (104, "G", "5", 40, 1, 1.0),
    ]
    return pd.DataFrame(
        [
            {
                "CustomerID": customer,
                "InvoiceNo": invoice,
                "StockCode": stock,
                "Quantity": quantity,
                "InvoiceDate": base + pd.Timedelta(days=day),
                "UnitPrice": price,
            }
            for customer, invoice, stock, day, quantity, price in rows
        ]
    )


def test_customer_features_use_only_history_and_label_final_30_days():
    result = build_customer_dataset(transactions_fixture())
    assert len(result) == 3
    assert set(FEATURE_COLUMNS).issubset(result.columns)
    assert result[TARGET_COLUMN].sum() == 2
    assert 104 not in result[CUSTOMER_ID_COLUMN].tolist()
    customer = result.set_index(CUSTOMER_ID_COLUMN).loc[101]
    assert customer["total_orders"] == 2
    assert customer["total_items"] == 6
    assert customer["total_spend"] == 25
    assert customer["active_days"] == 2
    assert customer["days_since_last_purchase"] == 9
    assert customer["history_days"] == 10
    assert customer[TARGET_COLUMN] == 1


def test_future_transaction_changes_label_but_not_historical_features():
    original = build_customer_dataset(transactions_fixture()).set_index(CUSTOMER_ID_COLUMN)
    changed_transactions = transactions_fixture()
    changed_transactions.loc[5, "Quantity"] = 100
    changed = build_customer_dataset(changed_transactions).set_index(CUSTOMER_ID_COLUMN)
    pd.testing.assert_series_equal(original.loc[101, FEATURE_COLUMNS], changed.loc[101, FEATURE_COLUMNS])


def test_cancellations_and_invalid_purchase_lines_are_excluded(tmp_path):
    rows = transactions_fixture()
    rows.loc[len(rows)] = {
        "CustomerID": 101,
        "InvoiceNo": "C-OLD",
        "StockCode": "1",
        "Quantity": 500,
        "InvoiceDate": pd.Timestamp("2024-01-02"),
        "UnitPrice": 1.0,
    }
    rows.loc[len(rows)] = {
        "CustomerID": 101,
        "InvoiceNo": "INVALID",
        "StockCode": "1",
        "Quantity": -1,
        "InvoiceDate": pd.Timestamp("2024-01-02"),
        "UnitPrice": 1.0,
    }
    workbook = tmp_path / "transactions.xlsx"
    rows.to_excel(workbook, index=False)
    loaded = load_transactions(workbook)
    assert not loaded["InvoiceNo"].str.startswith("C").any()
    assert loaded["Quantity"].gt(0).all()


def test_official_archive_download_extracts_only_the_workbook(tmp_path, monkeypatch):
    workbook_bytes = io.BytesIO()
    with zipfile.ZipFile(workbook_bytes, "w") as workbook:
        workbook.writestr("xl/workbook.xml", "<workbook/>")
    archive_bytes = io.BytesIO()
    with zipfile.ZipFile(archive_bytes, "w") as archive:
        archive.writestr("online-retail/Online Retail.xlsx", workbook_bytes.getvalue())
    archive_bytes.seek(0)
    monkeypatch.setattr("src.download_data.urllib.request.urlopen", lambda *args, **kwargs: archive_bytes)

    output = download_dataset(tmp_path / "Online Retail.xlsx")

    assert zipfile.is_zipfile(output)
    with zipfile.ZipFile(output) as workbook:
        assert "xl/workbook.xml" in workbook.namelist()
    assert list(tmp_path.iterdir()) == [output]


def test_validation_requires_features_and_target():
    with pytest.raises(ValueError, match="missing columns"):
        validate_customer_data(pd.DataFrame({"total_orders": [1]}))


def test_model_loading_and_prediction(tmp_path):
    features = pd.DataFrame([{feature: 1.0 for feature in FEATURE_COLUMNS}])
    model = DummyClassifier(strategy="prior").fit(
        pd.DataFrame(
            [
                {feature: 0.0 for feature in FEATURE_COLUMNS},
                {feature: 1.0 for feature in FEATURE_COLUMNS},
            ]
        ),
        [0, 1],
    )
    artifact = {"model": model, "model_name": "test", "threshold": 0.4, "features": FEATURE_COLUMNS}
    path = tmp_path / "best_model.pkl"
    joblib.dump(artifact, path)

    loaded = load_best_model(path)
    prediction = predict_customers(features, loaded)

    assert prediction.loc[0, "purchase_probability"] == 0.5
    assert prediction.loc[0, "predicted_purchase"]
    assert prediction.loc[0, "purchase_intention"] == "Medium"


def test_missing_model_has_actionable_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="No trained model"):
        load_best_model(tmp_path / "missing.pkl")
