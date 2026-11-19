"""Reproducible model training, validation-based selection, and prediction."""

from __future__ import annotations

import time
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.data_pipeline import (
    DATASET_URL,
    FEATURE_COLUMNS,
    FINAL_RESULTS_PATH,
    TARGET_COLUMN,
    validate_customer_data,
)

MODEL_DIR = Path("models")
REPORT_PATH = Path("reports/model_comparison.csv")
CURVES_PATH = Path("reports/validation_curves.json")
MODEL_PATH = MODEL_DIR / "best_model.pkl"


def _candidates(scale_pos_weight: float):
    from xgboost import XGBClassifier

    return {
        "Logistic Regression": [
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
                ]
            )
        ],
        "Decision Tree": [
            DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, class_weight="balanced", random_state=42)
            for depth, leaf in [(4, 10), (8, 25), (None, 50)]
        ],
        "Random Forest": [
            RandomForestClassifier(
                n_estimators=trees,
                max_depth=depth,
                min_samples_leaf=leaf,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=42,
            )
            for trees, depth, leaf in [(150, 12, 10), (250, None, 25)]
        ],
        "XGBoost": [
            XGBClassifier(
                n_estimators=trees,
                learning_rate=rate,
                max_depth=depth,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                n_jobs=-1,
                random_state=42,
                early_stopping_rounds=20,
            )
            for trees, rate, depth in [(250, 0.05, 4), (400, 0.08, 6)]
        ],
    }


def _metrics(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)
    result = {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "pr_auc": average_precision_score(y_true, probabilities),
        "confusion_matrix": confusion_matrix(y_true, predictions, labels=[0, 1]).tolist(),
    }
    result["roc_auc"] = roc_auc_score(y_true, probabilities) if len(np.unique(y_true)) == 2 else np.nan
    return result


def train_models(data: pd.DataFrame, dataset_label: str = "UCI Online Retail (real transactional data)") -> pd.DataFrame:
    """Tune on validation data, refit the selected model, and test it once."""
    validate_customer_data(data)
    X = data[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce").fillna(0)
    y = data[TARGET_COLUMN].astype(int)
    x_train, x_holdout, y_train, y_holdout = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    x_valid, x_test, y_valid, y_test = train_test_split(
        x_holdout, y_holdout, test_size=0.50, random_state=42, stratify=y_holdout
    )

    rows = []
    chosen_model, chosen_name, chosen_threshold, best_score = None, None, 0.5, -1
    scale_pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    candidates = _candidates(scale_pos_weight)
    best_candidates = {}
    validation_probabilities_by_model = {}
    for name, models in candidates.items():
        best_for_algorithm = None
        for model in models:
            started = time.perf_counter()
            if name == "XGBoost":
                model.fit(x_train, y_train, eval_set=[(x_valid, y_valid)], verbose=False)
            else:
                model.fit(x_train, y_train)
            elapsed = time.perf_counter() - started
            probabilities = model.predict_proba(x_valid)[:, 1]
            precisions, recalls, thresholds = precision_recall_curve(y_valid, probabilities)
            f1_values = 2 * precisions[:-1] * recalls[:-1] / np.maximum(
                precisions[:-1] + recalls[:-1], 1e-12
            )
            threshold = float(thresholds[int(np.argmax(f1_values))]) if len(thresholds) else 0.5
            values = _metrics(y_valid, probabilities, threshold)
            if best_for_algorithm is None or values["pr_auc"] > best_for_algorithm["metrics"]["pr_auc"]:
                best_for_algorithm = {
                    "model": model,
                    "threshold": threshold,
                    "metrics": values,
                    "training_seconds": elapsed,
                    "best_iteration": getattr(model, "best_iteration", None),
                    "validation_probabilities": probabilities,
                }
        selected = best_for_algorithm
        best_candidates[name] = selected["model"]
        validation_probabilities_by_model[name] = selected["validation_probabilities"]
        rows.append(
            {
                "model": name,
                **{f"validation_{key}": value for key, value in selected["metrics"].items()},
                "validation_confusion_matrix": str(selected["metrics"]["confusion_matrix"]),
                "threshold": selected["threshold"],
                "training_seconds": selected["training_seconds"],
                "test_accuracy": np.nan,
                "test_precision": np.nan,
                "test_recall": np.nan,
                "test_f1": np.nan,
                "test_roc_auc": np.nan,
                "test_pr_auc": np.nan,
                "test_confusion_matrix": "",
            }
        )
        if selected["metrics"]["pr_auc"] > best_score:
            chosen_model = selected["model"]
            chosen_name = name
            chosen_threshold = selected["threshold"]
            best_score = selected["metrics"]["pr_auc"]

    # Refit the exact winning estimator on the combined training and validation rows.
    winning_params = chosen_model.get_params()
    chosen_model.set_params(**winning_params)
    if chosen_name == "XGBoost":
        chosen_model.set_params(
            n_estimators=int(chosen_model.best_iteration) + 1,
            early_stopping_rounds=None,
        )
    chosen_model.fit(pd.concat([x_train, x_valid]), pd.concat([y_train, y_valid]))
    test_metrics = _metrics(y_test, chosen_model.predict_proba(x_test)[:, 1], chosen_threshold)
    chosen_row = next(row for row in rows if row["model"] == chosen_name)
    for metric in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"):
        chosen_row[f"test_{metric}"] = test_metrics[metric]
    chosen_row["test_confusion_matrix"] = str(test_metrics["confusion_matrix"])

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows)
    results["selected"] = results["model"].eq(chosen_name)
    results.insert(0, "dataset_label", dataset_label)
    results.to_csv(REPORT_PATH, index=False)
    curves = {}
    for model_name, probabilities in validation_probabilities_by_model.items():
        false_positive, true_positive, _ = roc_curve(y_valid, probabilities)
        precision, recall, _ = precision_recall_curve(y_valid, probabilities)
        curves[model_name] = {
            "roc_fpr": false_positive.tolist(),
            "roc_tpr": true_positive.tolist(),
            "pr_precision": precision.tolist(),
            "pr_recall": recall.tolist(),
        }
    CURVES_PATH.write_text(json.dumps(curves), encoding="utf-8")
    for row in rows:
        model_name = row["model"]
        # Preserve the validation-selected parameterization for each algorithm.
        persisted_candidate = best_candidates[model_name]
        if model_name == chosen_name:
            persisted_candidate = chosen_model
        joblib.dump(persisted_candidate, MODEL_DIR / f"{model_name.lower().replace(' ', '_')}.pkl")
        if model_name == "XGBoost":
            persisted_candidate.get_booster().save_model(MODEL_DIR / "xgboost_model.json")
    joblib.dump(
        {
            "model": chosen_model,
            "model_name": chosen_name,
            "threshold": chosen_threshold,
            "features": FEATURE_COLUMNS,
            "dataset_label": dataset_label,
        },
        MODEL_PATH,
    )
    FINAL_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    test_metrics_text = ", ".join(
        f"{metric.upper()}={test_metrics[metric]:.4f}"
        for metric in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc")
    )
    FINAL_RESULTS_PATH.write_text(
        "\n".join(
            [
                f"Dataset: {dataset_label}",
                f"Source: {DATASET_URL}",
                f"Customers: {len(data):,}",
                f"Positive labels (purchase in final 30 days): {int(y.sum()):,}",
                f"Selected model (validation PR-AUC): {chosen_name} ({best_score:.4f})",
                f"Classification threshold (validation-tuned): {chosen_threshold:.6f}",
                f"Held-out test metrics: {test_metrics_text}",
                f"Test confusion matrix [actual rows, predicted columns]: {test_metrics['confusion_matrix']}",
                "Only the selected model is evaluated on the held-out test partition.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return results


def load_best_model(path: str | Path = MODEL_PATH) -> dict:
    """Load a persisted model artifact and check its feature contract."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("No trained model was found. Run `python -m src.train_models` first.")
    artifact = joblib.load(path)
    if artifact.get("features") != FEATURE_COLUMNS or "model" not in artifact:
        raise ValueError(f"Model artifact at {path} is incompatible with the current feature schema.")
    return artifact


def predict_customers(data: pd.DataFrame, artifact: dict | None = None) -> pd.DataFrame:
    """Return calculated purchase probabilities and classes for supplied rows."""
    validate_customer_data(data, require_target=False)
    artifact = artifact or load_best_model()
    if artifact.get("features") != FEATURE_COLUMNS:
        raise ValueError("The selected model's feature schema does not match the uploaded data.")
    features = data[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce").fillna(0)
    probabilities = artifact["model"].predict_proba(features)[:, 1]
    result = data.copy()
    result["purchase_probability"] = probabilities
    result["predicted_purchase"] = probabilities >= float(artifact["threshold"])
    result["purchase_intention"] = pd.cut(
        probabilities,
        bins=[-np.inf, 0.35, 0.65, np.inf],
        labels=["Low", "Medium", "High"],
    ).astype(str)
    return result
