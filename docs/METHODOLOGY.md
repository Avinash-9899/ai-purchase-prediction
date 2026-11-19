# Modelling methodology

## Prediction task

The unit of analysis is a customer with at least one valid historical purchase. The cutoff is 30 days before the last timestamp in the dataset. Features are aggregated using transactions strictly earlier than the cutoff. The binary target (`purchase_next_30d`) indicates at least one valid invoice in the interval from the cutoff through the next 30 days. The source and exact cutoff are written to `reports/data_summary.json`.

The dataset does not contain views, cart events, or campaign exposure. The task is therefore strictly transaction-based, and model scores are not causal or guaranteed outcomes.

## Models and evaluation

The pipeline compares Logistic Regression, Decision Tree, Random Forest, and XGBoost. The 10 numeric purchase-history features are defined in [`DATASET.md`](DATASET.md). `CustomerID`, invoice numbers, stock codes, and future outcomes are excluded from model inputs.

With random seed 42, stratified customer records are divided into 70% training, 15% validation, and 15% test partitions. Candidate settings for each algorithm are selected on validation PR-AUC. The selected algorithm is chosen by validation PR-AUC, and its probability threshold is selected to maximize validation F1. That winning estimator is refit on the combined training and validation rows. The test partition is evaluated once for this selected estimator; the test set does not select the model or threshold.

The comparison report contains validation accuracy, precision, recall, F1, ROC-AUC, PR-AUC, threshold, training time, and confusion matrix for each algorithm. Test metrics and the test confusion matrix are populated only for the selected algorithm. Validation ROC and precision-recall curve points are persisted separately. As in any single historical holdout evaluation, results may vary in relevance on another retailer or time period.

## Output files

- `reports/data_summary.json`: source, cleaning counts, eligible customer count, positive-label count, and cutoff
- `reports/model_comparison.csv`: validation comparison and selected-model test results
- `reports/validation_curves.json`: validation ROC and precision-recall curve points
- `reports/final_results.txt`: concise, generated final outcome summary
- `models/best_model.pkl`: locally saved selected model, feature schema, threshold, and dataset label

Raw data, processed customer records, and model binaries are local and git-ignored. Aggregate reports can be regenerated with the setup commands in the repository README.
