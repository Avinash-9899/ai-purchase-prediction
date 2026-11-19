# Dataset source, license, and processing

## Source and required attribution

This project uses the **Online Retail** dataset from the UCI Machine Learning Repository:

> Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33

- Dataset page: <https://archive.ics.uci.edu/dataset/352/online+retail>
- Official archive: <https://archive.ics.uci.edu/static/public/352/online+retail.zip>
- Dataset license: [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

The dataset page identifies 541,909 transaction records spanning 2010-12-01 through 2011-12-09. It describes transactions from a UK-based, non-store online retailer. Retain the citation and license attribution when using or redistributing the dataset or project results. The dataset provider does not endorse this project.

Run `python -m src.download_data` to fetch the official archive. The script extracts only `Online Retail.xlsx` into `data/raw/Online Retail.xlsx`, checks that it is a valid Excel workbook, and removes its temporary ZIP file. The raw workbook is not committed to this repository; the download command is the reproducible setup path.

## Cleaning and cohort definition

`src/data_pipeline.py` performs the following processing:

- Removes exact duplicate rows.
- Drops rows missing invoice, product, date, quantity, unit price, or customer ID.
- Excludes cancellation invoices whose invoice number starts with `C`, and lines with non-positive quantity or unit price.
- Uses the last transaction timestamp minus 30 days as a fixed prediction cutoff.
- Builds each customer's features from valid purchases strictly before the cutoff.
- Labels a customer positive if that customer has a valid purchase from the cutoff through the end of the following 30-day horizon.
- Includes every customer with at least one valid pre-cutoff purchase. It does not sample, upsample, or create customer records. Customers observed only in the target window are not eligible because they have no historical features.

The eligible cohort size, class count, exact cutoff, source-row count, and cleaning totals are recorded in `reports/data_summary.json` after preparation. The original workbook has more records than the eligible modelling cohort because the model requires known customer IDs and historical purchases.

## Customer feature definitions

| Feature | Definition |
| --- | --- |
| `total_orders` | Number of distinct historical invoice numbers |
| `total_items` | Sum of historical purchased quantities |
| `total_spend` | Sum of quantity multiplied by unit price, in the dataset's sterling currency |
| `unique_products` | Number of distinct stock codes purchased |
| `active_days` | Number of distinct calendar days with purchases |
| `days_since_last_purchase` | Days from the cutoff to the last historical purchase |
| `history_days` | Days from the first historical purchase to the cutoff |
| `average_order_value` | Mean total spend per historical invoice, in sterling |
| `average_items_per_order` | Mean quantity per historical invoice |
| `average_unit_price` | Mean line-item unit price in the historical window |

`CustomerID` is retained in the local prepared CSV for auditability and internal alignment only. It is not a model feature and is omitted from dashboard tables and downloads.

## Important limitations

The source contains invoice transactions, not page views, product impressions, carts, or marketing exposures. The project therefore cannot measure browsing intent, cart abandonment, campaign response, or causal lift. The resulting label is a historical 30-day purchase outcome for customers with prior purchases, not a forecast of future behavior in another time period or business. Data are from a single retailer and a single historical year, so reported metrics should not be generalized without external validation.
