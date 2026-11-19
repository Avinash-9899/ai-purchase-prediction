"""Local UCI Online Retail purchase-prediction dashboard."""

import ast
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.analytics import enrich_customers, recommendation
from src.data_pipeline import (
    CUSTOMER_ID_COLUMN,
    DATASET_LABEL,
    DATASET_LICENSE,
    DATASET_NAME,
    DATASET_URL,
    DATA_SUMMARY,
    FEATURE_COLUMNS,
    PROCESSED_DATA,
    TARGET_COLUMN,
)
from src.modeling import CURVES_PATH, MODEL_PATH, REPORT_PATH, load_best_model, predict_customers

st.set_page_config(
    page_title="UCI Retail Purchase Prediction",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root { --ink:#14213d; --muted:#6d7890; --teal:#087f8c; }
    html, body, [class*="css"] { font-family:system-ui,sans-serif; }
    .stApp { background:#f6f8fc; }
    [data-testid="stSidebar"] { background:#101c35; }
    [data-testid="stSidebar"] * { color:#e7edf7; }
    .hero { padding:1.55rem 1.8rem; border-radius:18px; color:white;
      background:linear-gradient(115deg,#14213d,#087f8c); margin-bottom:1.2rem; }
    .hero h1 { margin:0; font-size:1.8rem; }
    .hero p { color:#d5e8ed; margin:.45rem 0 0; }
    div[data-testid="stMetric"] { background:white; border:1px solid #e8edf4;
      border-radius:13px; padding:14px 16px; }
    .note { background:#e9f4f5; border-left:4px solid #087f8c; border-radius:8px;
      padding:.8rem 1rem; color:#274454; margin:.5rem 0 1rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

PAGES = [
    "Executive Dashboard",
    "Purchase Behaviour",
    "Purchase Prediction",
    "Algorithm Comparison",
    "Customer Segmentation",
    "Marketing Insights",
    "Model Explainability",
    "Dataset Explorer",
]


@st.cache_data(show_spinner=False)
def load_processed_data(path: str, modified: float) -> pd.DataFrame:
    del modified
    return pd.read_csv(path)


def header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def dataset_path():
    return PROCESSED_DATA if PROCESSED_DATA.is_file() else None


def dataset_label() -> str:
    return DATASET_LABEL if dataset_path() is not None else "UCI Online Retail not prepared"


def load_data():
    path = dataset_path()
    if path is None:
        return None
    try:
        return load_processed_data(str(path), path.stat().st_mtime)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as error:
        st.error(f"Could not read the processed customer dataset: {error}")
        return None


def model_artifact():
    try:
        artifact = load_best_model()
        if dataset_path() is not None and artifact.get("dataset_label") != DATASET_LABEL:
            st.warning(
                f"The saved model is labeled {artifact.get('dataset_label', 'unknown')}, "
                "not the current UCI Online Retail dataset. Retrain it with "
                "`python -m src.train_models`."
            )
            return None
        return artifact
    except (FileNotFoundError, ValueError, OSError) as error:
        st.info(f"Model prediction is unavailable until a compatible model is trained. {error}")
        return None


def missing_data_message() -> None:
    st.warning("The real UCI Online Retail dataset has not been prepared yet.")
    st.markdown(
        """
        From the repository root, run these commands to download the official
        CC BY 4.0 dataset, prepare every eligible customer, and train the models:

        ```powershell
        python -m src.download_data
        python -m src.prepare_data
        python -m src.train_models
        ```

        The workbook is stored locally at `data/raw/Online Retail.xlsx`.
        """
    )


def source_note() -> None:
    st.markdown(
        f'<div class="note"><b>Real source data:</b> {DATASET_NAME} from the UCI '
        f'Machine Learning Repository · {DATASET_LICENSE}. '
        f'<a href="{DATASET_URL}">Dataset citation</a>. '
        "This is transaction history, not browsing or shopping-cart data.</div>",
        unsafe_allow_html=True,
    )


def overview(data, artifact) -> None:
    header(
        "Customer Purchase Prediction",
        "Locally trained models and verified outcomes from real transaction history.",
    )
    if data is None:
        missing_data_message()
        return
    source_note()
    customer_count = len(data)
    purchasers = int(data[TARGET_COLUMN].sum())
    customers = enrich_customers(data)
    high_count = 0
    if artifact:
        high_count = int(predict_customers(data, artifact)["purchase_intention"].eq("High").sum())
    metrics = st.columns(5)
    metrics[0].metric("Eligible customers", f"{customer_count:,}")
    metrics[1].metric("Purchased in final 30 days", f"{purchasers:,}")
    metrics[2].metric("Observed purchase rate", f"{purchasers / customer_count:.1%}" if customer_count else "—")
    metrics[3].metric("Repeat purchasers", f"{customers['repeat_purchaser'].sum():,}")
    metrics[4].metric("High model score", f"{high_count:,}" if artifact else "Train a model")

    left, right = st.columns(2)
    with left:
        st.subheader("Observed 30-day purchase outcome")
        outcome = data[TARGET_COLUMN].map({0: "No purchase", 1: "Purchased"}).value_counts()
        chart = outcome.rename_axis("Outcome").reset_index(name="Customers")
        st.plotly_chart(
            px.pie(chart, names="Outcome", values="Customers", hole=0.55,
                   color_discrete_sequence=["#d9e3ed", "#087f8c"]),
            use_container_width=True,
        )
    with right:
        st.subheader("Historical purchase activity")
        segments = customers["engagement_segment"].value_counts().rename_axis("Segment").reset_index(name="Customers")
        st.plotly_chart(
            px.bar(segments, x="Segment", y="Customers", color="Segment"),
            use_container_width=True,
        )

    if DATA_SUMMARY.is_file():
        summary = json.loads(DATA_SUMMARY.read_text(encoding="utf-8"))
        st.subheader("Source data coverage")
        st.caption(
            f"{summary['source_rows']:,} source rows · "
            f"{summary['valid_purchase_lines']:,} valid purchase lines · "
            f"{summary['transaction_invoices']:,} invoices · "
            f"{summary['unique_products']:,} products · "
            f"{summary['prediction_cutoff'][:10]} prediction cutoff"
        )
    st.markdown(
        '<div class="note">The target is a purchase during the final 30 days of the '
        'dataset. This is a historical evaluation, not a current sales forecast or '
        'a measured campaign result.</div>',
        unsafe_allow_html=True,
    )
    if artifact:
        st.caption(f"Selected model: **{artifact['model_name']}**")


def customer_analytics(data) -> None:
    header("Purchase Behaviour", "Explore transaction frequency, spend and customer recency.")
    if data is None:
        missing_data_message()
        return
    customers = enrich_customers(data)
    source_note()
    first, second = st.columns(2)
    first.plotly_chart(
        px.histogram(customers, x="total_orders", nbins=35, title="Historical invoices per customer"),
        use_container_width=True,
    )
    second.plotly_chart(
        px.histogram(customers, x="days_since_last_purchase", nbins=35,
                     title="Days since last historical purchase"),
        use_container_width=True,
    )
    st.plotly_chart(
        px.scatter(customers, x="total_orders", y="total_spend", color=TARGET_COLUMN,
                   hover_data=["active_days", "unique_products"],
                   title="Historical spend and order frequency"),
        use_container_width=True,
    )
    options = customers["engagement_segment"].sort_values().unique().tolist()
    selected = st.multiselect("Purchase activity segments", options, default=options)
    filtered = customers[customers["engagement_segment"].isin(selected)]
    st.dataframe(filtered.drop(columns=[CUSTOMER_ID_COLUMN], errors="ignore").head(1000), use_container_width=True)
    st.download_button(
        "Download filtered customer analysis",
        filtered.drop(columns=[CUSTOMER_ID_COLUMN], errors="ignore").to_csv(index=False),
        "customer_purchase_analysis.csv",
        "text/csv",
    )


def prediction_page(data) -> None:
    header("Purchase Prediction", "Score a customer profile or batch using the locally trained model.")
    if data is None:
        missing_data_message()
        return
    artifact = model_artifact()
    if artifact is None:
        return
    source_note()
    st.caption(
        f"Training data: **{artifact.get('dataset_label', dataset_label())}** · "
        f"Model: **{artifact['model_name']}** · "
        f"Validation-tuned threshold: **{artifact['threshold']:.3f}**"
    )
    with st.form("single_prediction"):
        st.subheader("Historical transaction profile")
        values = {}
        columns = st.columns(3)
        medians = data[FEATURE_COLUMNS].median()
        for index, feature in enumerate(FEATURE_COLUMNS):
            values[feature] = columns[index % 3].number_input(
                feature.replace("_", " ").title(),
                min_value=0.0,
                value=float(medians[feature]),
                key=f"input_{feature}",
            )
        submitted = st.form_submit_button("Predict purchase probability", type="primary")
    if submitted:
        result = predict_customers(pd.DataFrame([values]), artifact).iloc[0]
        profile = enrich_customers(pd.DataFrame([values])).iloc[0]
        st.subheader("Model result")
        left, middle, right = st.columns(3)
        left.metric("Purchase probability", f"{result['purchase_probability']:.1%}")
        middle.metric("Threshold result", "Likely to purchase" if result["predicted_purchase"] else "Unlikely to purchase")
        right.metric("Score band", result["purchase_intention"])
        st.info(recommendation(profile))
        st.caption("An individual probability is a model estimate, not a guaranteed outcome.")

    st.divider()
    st.subheader("Batch prediction")
    st.caption("CSV must include these historical feature columns: " + ", ".join(FEATURE_COLUMNS))
    uploaded = st.file_uploader("Upload customer feature CSV", type="csv")
    if uploaded is not None:
        try:
            batch = pd.read_csv(uploaded)
            missing = set(FEATURE_COLUMNS).difference(batch.columns)
            if missing:
                st.error("Missing required columns: " + ", ".join(sorted(missing)))
            else:
                scored = predict_customers(batch, artifact)
                display = scored.drop(columns=[CUSTOMER_ID_COLUMN], errors="ignore")
                st.dataframe(display, use_container_width=True)
                st.download_button(
                    "Download batch predictions", display.to_csv(index=False),
                    "purchase_predictions.csv", "text/csv",
                )
        except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as error:
            st.error(f"Unable to process uploaded CSV: {error}")


def comparison_page() -> None:
    header(
        "Algorithm Comparison",
        "Validation metrics compare the models; held-out test results are shown only for the selected model.",
    )
    if not REPORT_PATH.is_file():
        st.info("No trained model results are available. Run `python -m src.train_models` first.")
        return
    report = pd.read_csv(REPORT_PATH)
    if "dataset_label" not in report or report["dataset_label"].iloc[0] != DATASET_LABEL:
        st.warning("Saved model results are not from the current real UCI Online Retail training run.")
        return
    source_note()
    columns = [
        "model", "validation_accuracy", "validation_precision", "validation_recall",
        "validation_f1", "validation_roc_auc", "validation_pr_auc", "training_seconds", "selected",
    ]
    st.dataframe(report[columns], use_container_width=True, hide_index=True)
    st.plotly_chart(
        px.bar(report, x="model", y="validation_pr_auc", color="selected",
               title="Validation PR-AUC · model selection metric"),
        use_container_width=True,
    )
    if CURVES_PATH.is_file():
        curves = json.loads(CURVES_PATH.read_text(encoding="utf-8"))
        roc_figure, pr_figure = go.Figure(), go.Figure()
        for name, curve in curves.items():
            roc_figure.add_scatter(x=curve["roc_fpr"], y=curve["roc_tpr"], mode="lines", name=name)
            pr_figure.add_scatter(x=curve["pr_recall"], y=curve["pr_precision"], mode="lines", name=name)
        roc_figure.update_layout(title="Validation ROC curves", xaxis_title="False positive rate", yaxis_title="True positive rate")
        pr_figure.update_layout(title="Validation precision-recall curves", xaxis_title="Recall", yaxis_title="Precision")
        left, right = st.columns(2)
        left.plotly_chart(roc_figure, use_container_width=True)
        right.plotly_chart(pr_figure, use_container_width=True)
    if "validation_confusion_matrix" in report:
        st.subheader("Validation confusion matrices")
        for start in range(0, len(report), 2):
            columns = st.columns(2)
            for offset, (_, row) in enumerate(report.iloc[start:start + 2].iterrows()):
                matrix = ast.literal_eval(str(row["validation_confusion_matrix"]))
                figure = px.imshow(
                    matrix, x=["Predicted no purchase", "Predicted purchase"],
                    y=["Actual no purchase", "Actual purchase"], text_auto=True,
                    color_continuous_scale="Teal", title=str(row["model"]),
                    labels={"x": "", "y": "", "color": "Customers"},
                )
                columns[offset].plotly_chart(figure, use_container_width=True)
    selected = report.loc[report["selected"]]
    if not selected.empty and pd.notna(selected.iloc[0]["test_pr_auc"]):
        chosen = selected.iloc[0]
        st.success(f"Selected on validation PR-AUC: {chosen['model']}")
        st.caption("The held-out test set was used once, for the selected model only.")
        metrics = st.columns(6)
        for column, metric, label in zip(
            metrics, ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"),
            ("Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"),
        ):
            column.metric(f"Test {label}", f"{chosen[f'test_{metric}']:.3f}")
        if chosen.get("test_confusion_matrix"):
            matrix = ast.literal_eval(str(chosen["test_confusion_matrix"]))
            st.plotly_chart(
                px.imshow(matrix, x=["Predicted no purchase", "Predicted purchase"],
                          y=["Actual no purchase", "Actual purchase"], text_auto=True,
                          color_continuous_scale="Teal", title="Held-out test confusion matrix"),
                use_container_width=True,
            )


def segmentation_page(data) -> None:
    header("Customer Segmentation", "Transaction-based activity cohorts and model-scored purchase intention.")
    if data is None:
        missing_data_message()
        return
    source_note()
    customers = enrich_customers(data)
    artifact = model_artifact()
    if artifact:
        scored = predict_customers(data, artifact)
        customers["purchase_probability"] = scored["purchase_probability"]
        customers["purchase_intention"] = scored["purchase_intention"]
    options = ["All customers", "Repeat purchasers", "High activity", "Potential buyers", "Inactive customers"]
    segment = st.selectbox("Choose a segment", options)
    if segment == "Repeat purchasers":
        customers = customers[customers["repeat_purchaser"]]
    elif segment == "High activity":
        customers = customers[customers["engagement_segment"].eq("Highly Active")]
    elif segment == "Potential buyers" and "purchase_intention" in customers:
        customers = customers[customers["purchase_intention"].eq("High")]
    elif segment == "Inactive customers":
        customers = customers[customers["engagement_segment"].eq("Inactive")]
    st.caption("Activity groups are transparent recency/order-frequency rules. Purchase intention uses model-score bands (≤35%, 35–65%, >65%).")
    display = customers.drop(columns=[CUSTOMER_ID_COLUMN], errors="ignore")
    st.dataframe(display.head(1000), use_container_width=True)
    st.download_button("Download customer segment", display.to_csv(index=False), "customer_segment.csv", "text/csv")


def marketing_page(data) -> None:
    header("Marketing Insights", "Explore transaction-based cohorts and explicitly hypothetical campaign economics.")
    if data is None:
        missing_data_message()
        return
    source_note()
    customers = enrich_customers(data)
    artifact = model_artifact()
    if artifact:
        customers = predict_customers(customers, artifact)
    inactive = customers[customers["engagement_segment"].eq("Inactive")]
    repeat = customers[customers["repeat_purchaser"]]
    high_intent = customers[customers.get("purchase_intention", pd.Series(index=customers.index, dtype="object")).eq("High")]
    st.write(f"Historical inactive cohort (>60 days since last purchase): **{len(inactive):,}**")
    st.write(f"Historical repeat-purchaser cohort: **{len(repeat):,}**")
    if artifact:
        st.write(f"High model-score cohort: **{len(high_intent):,}**")
    st.divider()
    st.subheader("Hypothetical campaign scenario")
    audiences = {"Inactive customers": inactive, "Repeat purchasers": repeat, "All analysed customers": customers}
    if artifact:
        audiences["High model-score customers"] = high_intent
    selection = st.selectbox("Audience", list(audiences))
    audience = len(audiences[selection])
    reach = st.slider("Campaign reach (%)", 0, 100, 50)
    response = st.slider("Assumed response rate (%)", 0, 100, 8)
    order_value = st.number_input("Assumed average order value (GBP £)", min_value=0.0, value=75.0)
    cost = st.number_input("Assumed campaign cost", min_value=0.0, value=500.0)
    orders = int(audience * reach / 100) * response / 100
    revenue = orders * order_value
    profit = revenue - cost
    columns = st.columns(4)
    columns[0].metric("Scenario orders", f"{orders:,.1f}")
    columns[1].metric("Scenario revenue", f"£{revenue:,.2f}")
    columns[2].metric("Scenario profit", f"£{profit:,.2f}")
    columns[3].metric("Scenario ROI", f"{profit / cost:.1%}" if cost else "—")
    st.caption("Scenario estimates depend on your assumptions; they are not observed campaign results or forecasts.")


def explainability_page(data) -> None:
    header("Model Explainability", "Inspect model signals without treating them as causal explanations.")
    if data is None:
        missing_data_message()
        return
    artifact = model_artifact()
    if artifact is None:
        return
    source_note()
    model = artifact["model"]
    estimator = model.named_steps["model"] if hasattr(model, "named_steps") else model
    importance = getattr(estimator, "feature_importances_", None)
    if importance is None and hasattr(estimator, "coef_"):
        importance = np.abs(estimator.coef_).ravel()
    if importance is None:
        st.info("Feature importance is unavailable for this estimator.")
    else:
        values = pd.DataFrame({"Feature": FEATURE_COLUMNS, "Importance": importance})
        st.plotly_chart(
            px.bar(values.sort_values("Importance"), x="Importance", y="Feature", orientation="h",
                   title=f"Feature importance · {artifact['model_name']}"),
            use_container_width=True,
        )
    row_index = st.number_input("Customer row (within current dataset)", min_value=0,
                                max_value=max(0, len(data) - 1), value=0, step=1)
    row = data.iloc[[int(row_index)]]
    probability = float(model.predict_proba(row[FEATURE_COLUMNS])[0, 1])
    st.metric("Calculated purchase probability", f"{probability:.1%}")
    st.dataframe(row[FEATURE_COLUMNS].T.rename(columns={row.index[0]: "Feature value"}), use_container_width=True)
    if st.button("Calculate SHAP explanations", type="primary"):
        import shap

        background = data[FEATURE_COLUMNS].sample(min(20, len(data)), random_state=42).to_numpy()

        def probability_function(values):
            return model.predict_proba(pd.DataFrame(values, columns=FEATURE_COLUMNS))[:, 1]

        explainer = shap.PermutationExplainer(probability_function, background)
        with st.spinner("Calculating model contributions..."):
            sample = data[FEATURE_COLUMNS].sample(min(20, len(data)), random_state=7).to_numpy()
            summary = explainer(sample, max_evals=2 * len(FEATURE_COLUMNS) + 1)
            local = explainer(row[FEATURE_COLUMNS].to_numpy(), max_evals=2 * len(FEATURE_COLUMNS) + 1)
        impacts = pd.DataFrame(
            {"Feature": FEATURE_COLUMNS, "Mean absolute SHAP value": np.abs(summary.values).mean(axis=0)}
        )
        st.plotly_chart(
            px.bar(impacts.sort_values("Mean absolute SHAP value"), x="Mean absolute SHAP value",
                   y="Feature", orientation="h", title="SHAP summary · sampled customers"),
            use_container_width=True,
        )
        contributions = pd.DataFrame(
            {
                "Feature": FEATURE_COLUMNS,
                "SHAP contribution": local.values[0],
                "Direction": np.where(local.values[0] >= 0, "Increases probability", "Decreases probability"),
            }
        ).sort_values("SHAP contribution", key=np.abs, ascending=False)
        st.dataframe(contributions, use_container_width=True, hide_index=True)
    st.caption("Importance and SHAP values describe model behavior, not causes or individual certainty.")


def explorer_page(data) -> None:
    header("Dataset Explorer", "Inspect prepared customer features; customer identifiers are omitted from display and downloads.")
    if data is None:
        missing_data_message()
        return
    source_note()
    visible = data.drop(columns=[CUSTOMER_ID_COLUMN], errors="ignore")
    st.write(f"**Customers:** {len(data):,} · **Features and target:** {len(visible.columns):,}")
    st.subheader("Dataset statistics")
    st.dataframe(visible.describe().T, use_container_width=True)
    st.subheader("Missing values")
    st.dataframe(visible.isna().sum().rename("Missing values"), use_container_width=True)
    feature = st.selectbox("Filter by feature", FEATURE_COLUMNS)
    minimum, maximum = float(data[feature].min()), float(data[feature].max())
    filtered = data
    if minimum < maximum:
        lower, upper = st.slider(feature.replace("_", " ").title(), min_value=minimum, max_value=maximum,
                                 value=(minimum, maximum))
        filtered = data[data[feature].between(lower, upper)]
    visible_filtered = filtered.drop(columns=[CUSTOMER_ID_COLUMN], errors="ignore")
    st.dataframe(visible_filtered.head(1000), use_container_width=True)
    st.download_button(
        "Download filtered customer features", visible_filtered.to_csv(index=False),
        "processed_customer_features.csv", "text/csv",
    )


st.sidebar.markdown("## CUSTOMER PURCHASE PREDICTION")
st.sidebar.caption("UCI Online Retail · local data and models")
page = st.sidebar.radio("Workspace", PAGES, label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.caption(f"Data source: {dataset_label()}")
data = load_data()

if page == "Executive Dashboard":
    artifact = model_artifact() if data is not None and MODEL_PATH.exists() else None
    overview(data, artifact)
elif page == "Purchase Behaviour":
    customer_analytics(data)
elif page == "Purchase Prediction":
    prediction_page(data)
elif page == "Algorithm Comparison":
    comparison_page()
elif page == "Customer Segmentation":
    segmentation_page(data)
elif page == "Marketing Insights":
    marketing_page(data)
elif page == "Model Explainability":
    explainability_page(data)
else:
    explorer_page(data)
