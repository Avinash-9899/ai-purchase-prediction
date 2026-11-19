# College Project Submission Report

## Project title

**Customer Purchase Prediction from Online Retail Transactions**

## Abstract

This project builds a reproducible, local machine-learning application for estimating whether a customer with prior purchase history will make another purchase during a 30-day observation window. It uses the real UCI Online Retail dataset, compares Logistic Regression, Decision Tree, Random Forest, and XGBoost, and presents cohort statistics, model evaluation, and predictions through a Streamlit dashboard. No synthetic customer records or synthetic performance results are used.

## Objective

The objective is to prepare transaction-derived customer features, train and evaluate multiple binary classifiers under a consistent split, select a model using validation PR-AUC, and make the measured results inspectable in a local web application. Predictions and business suggestions are estimates; the project does not claim that they cause purchases or improve campaign performance.

## Dataset

The source is UCI Machine Learning Repository's **Online Retail** dataset. The official workbook contains 541,909 source rows from a UK-based, non-store online retailer, with transactions from December 2010 to December 2011. The source dataset is licensed under Creative Commons Attribution 4.0 International (CC BY 4.0).

**Citation:** Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33

The workbook is obtained from UCI with `python -m src.download_data` and stored locally at `data/raw/Online Retail.xlsx`. Raw data, processed customer-level records, and fitted model binaries are excluded from Git. The repository includes reproducible download and processing instructions.

## Data processing and target

The pipeline removes exact duplicate rows, missing required values, cancellation invoices (invoice numbers beginning with `C`), and purchase lines with non-positive quantity or unit price. It sets the cutoff to 30 days before the last observed transaction. Features are aggregated only from valid transactions strictly before that cutoff. A customer is labelled positive if they have at least one valid invoice in the following 30-day horizon.

All customers with historical transactions are retained; customers appearing only in the target window are excluded because they have no history from which to compute features. The prepared cohort contains **4,070 customers**, including **1,380 positive labels** (33.9%). The cutoff was **2011-11-09 12:50**. The cleaning retained **392,692 valid purchase lines**, representing **18,532 invoices** and **3,665 products**. No sampling or synthetic data generation is performed.

The ten numerical features represent order count, purchased units, sterling spend, distinct products, active purchase days, recency, history duration, mean order value, mean units per order, and mean unit price. Customer identifiers and invoice/product identifiers are excluded from model inputs.

## Modelling and evaluation

The classifiers use a reproducible random seed of 42 and stratified customer-level splits: 70% training, 15% validation, and 15% test. Candidate settings are compared by validation PR-AUC. The highest validation PR-AUC selects the algorithm, and the decision threshold is tuned on validation F1. The selected model is refit on the combined training and validation records. The test set is evaluated once for that selected model only.

Random Forest was selected with validation **PR-AUC 0.6509** and a validation-tuned classification threshold of **0.510215**. Its held-out test results were:

| Metric | Test result |
| --- | ---: |
| Accuracy | 0.7054 |
| Precision | 0.5722 |
| Recall | 0.5169 |
| F1 score | 0.5431 |
| ROC-AUC | 0.7120 |
| PR-AUC | 0.6047 |

Test confusion matrix (rows are actual no-purchase/purchase; columns are predicted no-purchase/purchase):

|  | Predicted no purchase | Predicted purchase |
| --- | ---: | ---: |
| Actual no purchase | 324 | 80 |
| Actual purchase | 100 | 107 |

The test PR-AUC is lower than the validation PR-AUC; this is reported as observed rather than presented as guaranteed future performance. The other algorithms' validation results and curves are available in `reports/model_comparison.csv` and `reports/validation_curves.json`.

## Application and reproducibility

The Streamlit application includes an executive dashboard, transaction behavior analysis, single and batch scoring, four-model comparison, customer segments, a hypothetical campaign scenario calculator, model explainability, and a dataset explorer. It clearly distinguishes observed purchase outcomes from model estimates and hypothetical scenarios.

From the repository root, install the requirements and run:

```powershell
python -m pip install -r requirements.txt
python -m src.download_data
python -m src.prepare_data
python -m src.train_models
streamlit run app.py
```

Run automated tests with `pytest -q`. Generated aggregate results are in `reports/data_summary.json`, `reports/model_comparison.csv`, `reports/validation_curves.json`, and `reports/final_results.txt`.

## Limitations

- The dataset represents one retailer and a historical 2010–2011 period; it does not establish performance for a current retailer or population.
- The evaluation uses random stratified customer splits within one historical cohort, not a later independent time period or external retailer.
- The source contains transactions, not product views, carts, advertising exposure, or campaign response. This project cannot measure cart abandonment, browsing intent, causal lift, or campaign effectiveness.
- The label is a historical purchase within the dataset's final 30-day window for customers with prior purchases, not a validated forecast for a new period.
- Classifier probabilities are not calibrated guarantees. SHAP/global feature importance describe model behavior, not causal effects.
- Campaign scenario outputs depend on user-provided assumptions and are not observed business results.

## Submission assessment

The repository includes the runnable application, licensed-data attribution, automated data setup, preprocessing, local model training, generated evaluation reports, tests, and reproducibility documentation. Results have been generated from the downloaded real dataset. Before submitting, the student should review the institution's required report template, confirm the applicable academic-integrity rules, and include this dataset citation and CC BY 4.0 attribution.
