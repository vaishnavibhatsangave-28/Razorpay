# MerchantGuard

MerchantGuard is a demo merchant-risk monitoring dashboard for fintech teams. It analyzes merchant behavior over time rather than judging individual transactions in isolation, and it highlights merchants whose activity deviates materially from expected patterns inside their own business category.

## Why this is different from standard fraud detection

Traditional fraud systems usually inspect each transaction as it arrives. MerchantGuard takes a longer-term view: it compares a merchant's volume, transaction size, and customer concentration against the normal range for similar businesses in the same category. This means the product is designed for pattern drift, merchant-level abuse, and account-level risk that would not stand out from single-transaction checks alone.

## How the scoring works

1. **Category baselines** — merchant metrics (monthly volume, transaction size, unique customer count) are grouped by declared business category, and the **median** is used as the "normal" reference point for each category.
2. **Robust anomaly scoring** — each merchant is compared against their own category's baseline using a **MAD-based (Median Absolute Deviation) robust z-score**, chosen specifically because it isn't skewed by the outlier merchants it's trying to detect.
3. **Risk tiers** — merchants are grouped into Low (0-30), Needs Review (30-70), and High risk (70-100), each with a plain-English explanation naming the specific metric(s) that triggered the flag.

## How to run

1. Create and activate a Python environment.
2. Install dependencies:
   `pip install -r requirements.txt`
3. Generate synthetic merchant and transaction data:
   `python src/generate_sample_data.py`
4. Build category baselines:
   `python src/baseline.py`
5. Run the risk scoring engine:
   `python src/scoring.py`
6. Launch the dashboard:
   `streamlit run app/dashboard.py`

## Project structure

data/    - generated merchant/transaction CSVs, baselines, and risk scores
src/     - data generation, baseline calculation, and scoring logic
app/     - Streamlit dashboard

## What's next

- Add an alert history and case management panel.
- Expand the risk model to include chargeback trends and merchant onboarding signals.
- Add category-specific thresholds that can be tuned by analysts.
- Experiment with richer time-series views and downloadable PDF reports.

## Honest note on novelty

Merchant-level risk monitoring is a standard practice in fintech (banks and payment platforms already do this for AML/compliance). MerchantGuard's specific angle is comparing merchants strictly against their own declared category's baseline, with fully explainable, human-readable flags rather than an opaque score.
