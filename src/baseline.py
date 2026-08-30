from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MERCHANTS_PATH = DATA_DIR / "merchants.csv"
TRANSACTIONS_PATH = DATA_DIR / "transactions.csv"
BASELINES_PATH = DATA_DIR / "category_baselines.csv"


def load_data():
    """Load merchant and transaction tables and join them on merchant_id.

    The key idea is that we want every transaction to carry the merchant's
    declared_category. This lets us compare a merchant's behavior against the
    median behavior of merchants in the same category, rather than against all
    merchants in the platform.
    """
    merchants = pd.read_csv(MERCHANTS_PATH)
    transactions = pd.read_csv(TRANSACTIONS_PATH)

    # Convert the date column so we can group by month and compute monthly
    # summaries like average monthly volume.
    transactions["date"] = pd.to_datetime(transactions["date"])
    transactions["month"] = transactions["date"].dt.to_period("M").astype(str)

    # Join the transaction stream to each merchant's category metadata.
    merged = transactions.merge(
        merchants[["merchant_id", "declared_category"]],
        on="merchant_id",
        how="left",
    )
    return merged


def compute_category_baselines(merged_df):
    """Compute median category baselines per merchant and then per category.

    Why median instead of mean?
    - A few merchants are intentionally designed as anomalies in the synthetic
      data (volume spike, low unique customers, high refund rate).
    - If we used the mean, these outliers would pull the category baseline up and
      make the anomaly look less extreme than it really is.
    - The median is robust to these outliers and better represents the "normal"
      merchant behavior within a category.
    """
    # 1) Monthly volume per merchant: total transaction value for each merchant in
    #    each month, then average across months for that merchant.
    monthly_volume = (
        merged_df.groupby(["declared_category", "merchant_id", "month"], as_index=False)
        .agg(monthly_volume=("amount", "sum"))
    )

    merchant_monthly_volume = (
        monthly_volume.groupby(["declared_category", "merchant_id"], as_index=False)
        .agg(avg_monthly_volume=("monthly_volume", "mean"))
    )

    # 2) Average transaction size per merchant: a merchant's average amount.
    merchant_txn_size = (
        merged_df.groupby(["declared_category", "merchant_id"], as_index=False)
        .agg(avg_transaction_size=("amount", "mean"))
    )

    # 3) Customer count per merchant: how many unique customers each merchant has
    #    over the observed period.
    merchant_customer_count = (
        merged_df.groupby(["declared_category", "merchant_id"], as_index=False)
        .agg(unique_customers=("customer_id", "nunique"))
    )

    # Merge the three per-merchant metrics into one merchant profile table.
    merchant_profile = merchant_monthly_volume.merge(
        merchant_txn_size,
        on=["declared_category", "merchant_id"],
        how="outer",
    ).merge(
        merchant_customer_count,
        on=["declared_category", "merchant_id"],
        how="outer",
    )

    # Now aggregate each category's "normal" behavior as the median merchant-level
    # metric to avoid being dragged by a handful of deliberate anomalies.
    category_baselines = (
        merchant_profile.groupby("declared_category", as_index=False)
        .agg(
            median_monthly_volume=("avg_monthly_volume", "median"),
            median_transaction_size=("avg_transaction_size", "median"),
            median_unique_customers=("unique_customers", "median"),
        )
        .sort_values("declared_category")
        .reset_index(drop=True)
    )

    return category_baselines


def print_summary(category_baselines):
    """Print a compact table for manual sanity checks before scoring."""
    print("\nCategory baseline summary (median-based):")
    print(category_baselines.to_string(index=False, formatters={
        "median_monthly_volume": lambda x: f"${x:,.2f}",
        "median_transaction_size": lambda x: f"${x:,.2f}",
        "median_unique_customers": lambda x: f"{x:,.1f}",
    }))


def main():
    merged_df = load_data()
    category_baselines = compute_category_baselines(merged_df)

    # Save to CSV so scoring.py can load it without recalculation.
    category_baselines.to_csv(BASELINES_PATH, index=False)

    print_summary(category_baselines)
    print(f"\nSaved category baselines to: {BASELINES_PATH}")


if __name__ == "__main__":
    main()
