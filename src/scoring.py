from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MERCHANTS_PATH = DATA_DIR / "merchants.csv"
TRANSACTIONS_PATH = DATA_DIR / "transactions.csv"
BASELINES_PATH = DATA_DIR / "category_baselines.csv"
OUTPUT_PATH = DATA_DIR / "merchant_risk_scores.csv"


def robust_z(value, median_value, mad_value):
    """MAD-based robust z-score for category-relative anomaly detection."""
    if pd.isna(value) or pd.isna(median_value) or pd.isna(mad_value):
        return 0.0
    if mad_value == 0:
        if abs(value - median_value) < 1e-9:
            return 0.0
        return 0.6745 * (value - median_value) / 1e-9
    return 0.6745 * (value - median_value) / mad_value


def load_merchant_metrics():
    merchants = pd.read_csv(MERCHANTS_PATH)
    transactions = pd.read_csv(TRANSACTIONS_PATH)
    transactions["date"] = pd.to_datetime(transactions["date"])
    transactions["month"] = transactions["date"].dt.to_period("M").astype(str)

    avg_monthly_volume = (
        transactions.groupby(["merchant_id", "month"], as_index=False)
        .agg(monthly_volume=("amount", "sum"))
        .groupby("merchant_id", as_index=False)
        .agg(avg_monthly_volume=("monthly_volume", "mean"))
    )

    avg_transaction_size = (
        transactions.groupby("merchant_id", as_index=False)
        .agg(avg_transaction_size=("amount", "mean"))
    )

    unique_customers = (
        transactions.groupby("merchant_id", as_index=False)
        .agg(unique_customers=("customer_id", "nunique"))
    )

    total_transactions = (
        transactions.groupby("merchant_id", as_index=False)
        .agg(total_transactions=("transaction_id", "count"))
    )

    refund_rate = (
        transactions.groupby("merchant_id", as_index=False)
        .agg(refund_rate=("is_refund", "mean"))
    )

    merchant_profile = (
        merchants[["merchant_id", "business_name", "declared_category"]]
        .merge(avg_monthly_volume, on="merchant_id", how="left")
        .merge(avg_transaction_size, on="merchant_id", how="left")
        .merge(unique_customers, on="merchant_id", how="left")
        .merge(total_transactions, on="merchant_id", how="left")
        .merge(refund_rate, on="merchant_id", how="left")
    )

    merchant_profile["customer_concentration_ratio"] = (
        merchant_profile["unique_customers"] / merchant_profile["total_transactions"]
    )
    return merchant_profile


def compute_category_stats(merchant_profile):
    rows = []
    for category, group in merchant_profile.groupby("declared_category"):
        rows.append(
            {
                "declared_category": category,
                "median_monthly_volume": group["avg_monthly_volume"].median(),
                "mad_monthly_volume": (group["avg_monthly_volume"] - group["avg_monthly_volume"].median()).abs().median(),
                "median_transaction_size": group["avg_transaction_size"].median(),
                "mad_transaction_size": (group["avg_transaction_size"] - group["avg_transaction_size"].median()).abs().median(),
                "median_customer_ratio": group["customer_concentration_ratio"].median(),
                "mad_customer_ratio": (group["customer_concentration_ratio"] - group["customer_concentration_ratio"].median()).abs().median(),
                "median_refund_rate": group["refund_rate"].median(),
                "mad_refund_rate": (group["refund_rate"] - group["refund_rate"].median()).abs().median(),
            }
        )
    return pd.DataFrame(rows)


def compute_risk_scores(merchant_profile, category_stats):
    scored = merchant_profile.merge(category_stats, on="declared_category", how="left")

    scored["volume_z"] = scored.apply(
        lambda row: robust_z(row["avg_monthly_volume"], row["median_monthly_volume"], row["mad_monthly_volume"]),
        axis=1,
    )
    scored["size_z"] = scored.apply(
        lambda row: robust_z(row["avg_transaction_size"], row["median_transaction_size"], row["mad_transaction_size"]),
        axis=1,
    )
    scored["customer_ratio_z"] = scored.apply(
        lambda row: robust_z(row["customer_concentration_ratio"], row["median_customer_ratio"], row["mad_customer_ratio"]),
        axis=1,
    )
    scored["refund_z"] = scored.apply(
        lambda row: robust_z(row["refund_rate"], row["median_refund_rate"], row["mad_refund_rate"]),
        axis=1,
    )

    scored["volume_component"] = scored["volume_z"].clip(lower=0).apply(lambda z: min(100.0, z * 12))
    scored["size_component"] = scored["size_z"].clip(lower=0).apply(lambda z: min(100.0, z * 10))
    scored["customer_component"] = (-scored["customer_ratio_z"]).clip(lower=0).apply(lambda z: min(100.0, z * 15))
    scored["refund_component"] = scored["refund_z"].clip(lower=0).apply(lambda z: min(100.0, z * 18))

    scored["risk_score"] = (
        0.40 * scored["volume_component"]
        + 0.20 * scored["size_component"]
        + 0.25 * scored["customer_component"]
        + 0.15 * scored["refund_component"]
    )

    severe_signal = (
        (scored["volume_z"] > 4)
        | (scored["customer_ratio_z"] < -4)
        | (scored["refund_z"] > 4)
    )
    scored.loc[severe_signal, "risk_score"] = scored.loc[severe_signal, "risk_score"].clip(lower=75)
    scored["risk_score"] = scored["risk_score"].clip(0, 100).round(2)
    scored["is_flagged"] = (scored["risk_score"] > 70) | severe_signal
    return scored


def build_explanation(row):
    parts = []
    if row.get("volume_z", 0) > 3:
        volume_ratio = row["avg_monthly_volume"] / row["median_monthly_volume"]
        parts.append(f"Monthly volume is {volume_ratio:.1f}x the category median")

    if row.get("size_z", 0) > 3:
        size_ratio = row["avg_transaction_size"] / row["median_transaction_size"]
        parts.append(f"Average transaction size is {size_ratio:.1f}x the category median")

    if row.get("customer_ratio_z", 0) < -3:
        unique_customers = int(row["unique_customers"])
        total_transactions = int(row["total_transactions"])
        customer_coverage = row["customer_concentration_ratio"] * 100
        parts.append(
            f"Only {unique_customers} unique customers account for {100 - customer_coverage:.1f}% of transactions"
        )

    if row.get("refund_z", 0) > 3:
        refund_pct = row["refund_rate"] * 100
        median_refund_pct = row["median_refund_rate"] * 100
        parts.append(
            f"Refund rate is {refund_pct:.1f}% versus a category median of {median_refund_pct:.1f}%"
        )

    if not parts:
        return "No material deviation from category peers was identified."
    return "; ".join(parts) + "."


def add_explanations(scored):
    scored["explanation"] = scored.apply(build_explanation, axis=1)
    return scored


def print_anomaly_check(scored):
    anomaly_map = {
        "M004": "volume_spike",
        "M011": "low_unique_customers",
        "M017": "high_refund_rate",
    }
    print("\nAnomaly check against the synthetic outlier merchants:")
    for merchant_id, anomaly_name in anomaly_map.items():
        merchant = scored[scored["merchant_id"] == merchant_id]
        if merchant.empty:
            print(f"{merchant_id} ({anomaly_name}): not found")
            continue
        merchant_row = merchant.iloc[0]
        status = "FLAGGED" if bool(merchant_row["is_flagged"]) else "NOT FLAGGED"
        print(f"{merchant_id} ({anomaly_name}): {status} — risk score {merchant_row['risk_score']:.2f} — {merchant_row['explanation']}")


def main():
    merchant_profile = load_merchant_metrics()
    category_stats = compute_category_stats(merchant_profile)
    scored = compute_risk_scores(merchant_profile, category_stats)
    scored = add_explanations(scored)

    scored = scored.sort_values(["risk_score", "merchant_id"], ascending=[False, True]).reset_index(drop=True)
    scored.to_csv(OUTPUT_PATH, index=False)

    print("\nTop scored merchants:")
    print(scored[["merchant_id", "business_name", "declared_category", "risk_score", "is_flagged"]].head(20).to_string(index=False))
    print_anomaly_check(scored)
    print(f"\nSaved scored merchant list to: {OUTPUT_PATH}")
    print("\nFull ranked merchant list:")
    print(scored[["merchant_id", "business_name", "declared_category", "risk_score", "is_flagged", "explanation"]].to_string(index=False))


if __name__ == "__main__":
    main()
