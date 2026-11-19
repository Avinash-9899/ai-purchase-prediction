"""Transaction-based customer segments and transparent recommendations."""

import numpy as np
import pandas as pd


def enrich_customers(data: pd.DataFrame, probabilities: pd.Series | None = None) -> pd.DataFrame:
    result = data.copy()
    result["engagement_segment"] = np.select(
        [
            result["days_since_last_purchase"] > 60,
            (result["active_days"] >= 4) & (result["total_orders"] >= 5),
            (result["active_days"] >= 2) | (result["total_orders"] >= 2),
        ],
        ["Inactive", "Highly Active", "Moderately Active"],
        default="Less Active",
    )
    result["repeat_purchaser"] = result["total_orders"] > 1
    if probabilities is not None:
        result["purchase_probability"] = probabilities
        result["purchase_intention"] = pd.cut(
            probabilities, [-np.inf, 0.35, 0.65, np.inf], labels=["Low", "Medium", "High"]
        ).astype(str)
    return result


def recommendation(row: pd.Series) -> str:
    """Suggest a cautious action based on purchase score and observed activity."""
    if row.get("purchase_intention") == "High":
        return "Prioritise relevant recommendations; this segment uses model scores."
    if row.get("engagement_segment") == "Inactive":
        return "Consider a re-engagement campaign based on purchase recency."
    if bool(row.get("repeat_purchaser", False)):
        return "Consider a relevant repeat-purchase or loyalty message."
    return "Continue monitoring purchase activity before selecting a campaign."
