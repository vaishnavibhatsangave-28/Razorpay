from pathlib import Path
import random
from datetime import datetime

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MERCHANTS_PATH = DATA_DIR / "merchants.csv"
TRANSACTIONS_PATH = DATA_DIR / "transactions.csv"


def build_merchant_catalog():
    """Return a merchant catalog with 20 merchants across 5 categories.

    We deliberately mark a few merchants as anomalies so the downstream
    z-score logic has obvious examples to catch in a live demo.
    """
    categories = {
        "fitness": [
            "PeakMotion", "CoreCycle", "FitNest", "StrongStride"
        ],
        "clothing": [
            "UrbanThread", "ThreadBloom", "NorthLoop", "VelvetLane"
        ],
        "electronics": [
            "CircuitHub", "NovaTech", "ByteWave", "SignalNest"
        ],
        "food": [
            "BiteBarn", "HarvestTable", "StreetCrave", "CinderBowl"
        ],
        "services": [
            "BrightDesk", "FlowPilot", "AtlasCare", "SummitOps"
        ],
    }

    merchant_rows = []
    merchant_id = 1

    for category, names in categories.items():
        for idx, name in enumerate(names, start=1):
            # These merchant ids are intentionally chosen for easy anomaly tagging.
            merchant_code = f"M{merchant_id:03d}"
            signup_date = pd.Timestamp(year=2023, month=4 + ((merchant_id + idx) % 7), day=5 + (idx % 10))
            merchant_rows.append(
                {
                    "merchant_id": merchant_code,
                    "business_name": name,
                    "declared_category": category,
                    "signup_date": signup_date.strftime("%Y-%m-%d"),
                }
            )
            merchant_id += 1

    # Deliberate anomaly merchants:
    # 1) volume spike in month 3
    # 2) very high volume but only 3-4 unique customers
    # 3) unusually high refund rate
    anomalous_ids = {
        "M004": "volume_spike",
        "M011": "low_unique_customers",
        "M017": "high_refund_rate",
    }

    df = pd.DataFrame(merchant_rows)
    df["anomaly_type"] = df["merchant_id"].map(anomalous_ids).fillna("normal")
    return df


def random_date_in_month(year, month, rng):
    day = rng.randint(1, 28)
    return pd.Timestamp(year=year, month=month, day=day)


def generate_transactions(merchants_df, years=(2024,)):
    """Create realistic monthly transaction history across a calendar year.

    The merchant profiles vary by category, but the anomaly merchants are
    intentionally shaped to make their behavior stand out against peers.
    """
    rng = random.Random(42)
    transactions = []
    transaction_id = 1

    category_profiles = {
        "fitness": {"avg_txn": 110.0, "base_volume": 80, "customer_pool": 50},
        "clothing": {"avg_txn": 95.0, "base_volume": 90, "customer_pool": 60},
        "electronics": {"avg_txn": 280.0, "base_volume": 70, "customer_pool": 45},
        "food": {"avg_txn": 48.0, "base_volume": 130, "customer_pool": 70},
        "services": {"avg_txn": 180.0, "base_volume": 60, "customer_pool": 40},
    }

    merchant_ids = merchants_df["merchant_id"].tolist()

    for merchant_id in merchant_ids:
        merchant = merchants_df[merchants_df["merchant_id"] == merchant_id].iloc[0]
        category = merchant["declared_category"]
        profile = category_profiles[category]
        anomaly = merchant["anomaly_type"]

        for month in range(1, 13):
            if anomaly == "volume_spike" and month == 3:
                tx_count = int(profile["base_volume"] * 12)
            elif anomaly == "low_unique_customers":
                tx_count = int(profile["base_volume"] * 2.3)
            else:
                month_shift = 1 + (0.08 * (month % 3))
                tx_count = int(profile["base_volume"] * month_shift + rng.randint(-12, 18))

            if anomaly == "low_unique_customers":
                customer_pool = [f"C{idx:04d}" for idx in range(1, 5)]
                refund_rate = 0.02
            elif anomaly == "high_refund_rate":
                customer_pool = [f"C{idx:04d}" for idx in range(1, profile["customer_pool"] + 10)]
                refund_rate = 0.38
            else:
                customer_pool = [f"C{idx:04d}" for idx in range(1, profile["customer_pool"] + 20)]
                refund_rate = 0.05 + (0.02 if category == "food" else 0.01)

            for _ in range(tx_count):
                cust = rng.choice(customer_pool)
                date = random_date_in_month(2024, month, rng)
                amount = max(10.0, profile["avg_txn"] * rng.uniform(0.55, 1.8))

                if anomaly == "low_unique_customers":
                    # Most transactions are concentrated around a tiny customer base.
                    cust = rng.choice(customer_pool)
                    amount = max(50.0, profile["avg_txn"] * rng.uniform(0.9, 2.3))
                    is_refund = 0
                elif rng.random() < refund_rate:
                    is_refund = 1
                    amount = round(max(10.0, amount * rng.uniform(0.55, 1.2)), 2)
                else:
                    is_refund = 0
                    amount = round(amount, 2)

                transactions.append(
                    {
                        "transaction_id": f"T{transaction_id:06d}",
                        "merchant_id": merchant_id,
                        "customer_id": cust,
                        "amount": amount,
                        "date": date.strftime("%Y-%m-%d"),
                        "is_refund": int(is_refund),
                    }
                )
                transaction_id += 1

    return pd.DataFrame(transactions)


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    merchants_df = build_merchant_catalog()
    transactions_df = generate_transactions(merchants_df)

    merchants_df = merchants_df[["merchant_id", "business_name", "declared_category", "signup_date"]]
    merchants_df.to_csv(MERCHANTS_PATH, index=False)
    transactions_df.to_csv(TRANSACTIONS_PATH, index=False)

    print(f"Created merchants file: {MERCHANTS_PATH}")
    print(f"Created transactions file: {TRANSACTIONS_PATH}")
    print(f"Total merchants: {len(merchants_df)}")
    print(f"Total transactions: {len(transactions_df)}")
    print("Anomaly tags included: volume_spike, low_unique_customers, high_refund_rate")


if __name__ == "__main__":
    main()
