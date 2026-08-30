from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.graph_objects as go


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RISK_DATA_PATH = DATA_DIR / "merchant_risk_scores.csv"


st.set_page_config(page_title="MerchantGuard Dashboard", page_icon="🛡️", layout="wide")


# Color scheme for risk tiers
TIER_CONFIG = {
    "low": {"name": "Low risk", "range": (0, 30), "color": "#00C853", "bg_color": "#1B5E20"},
    "medium": {"name": "Needs review", "range": (30, 70), "color": "#FFA500", "bg_color": "#F57F17"},
    "high": {"name": "High risk", "range": (70, 100), "color": "#FF4B4B", "bg_color": "#B71C1C"},
}


def get_tier_info(risk_score):
    """Return tier name, color, and symbol for a given risk score."""
    if risk_score < 30:
        return "Low risk", TIER_CONFIG["low"]["color"], "🟢"
    elif risk_score < 70:
        return "Needs review", TIER_CONFIG["medium"]["color"], "🟡"
    else:
        return "High risk", TIER_CONFIG["high"]["color"], "🔴"


@st.cache_data
def load_risk_data():
    df = pd.read_csv(RISK_DATA_PATH)
    if df.empty:
        return df
    df["risk_score"] = pd.to_numeric(df["risk_score"], errors="coerce").fillna(0)
    df["is_flagged"] = df["is_flagged"].astype(bool)
    df["tier"], df["tier_color"], df["tier_symbol"] = zip(*df["risk_score"].apply(get_tier_info))
    return df.sort_values(["risk_score", "merchant_id"], ascending=[False, True]).reset_index(drop=True)


def refresh_data():
    st.cache_data.clear()
    st.rerun()


def render_top_overview(data):
    flagged_count = int(data["is_flagged"].sum())
    total_merchants = len(data)
    avg_risk = data["risk_score"].mean()
    max_risk = data["risk_score"].max()
    
    low_risk = int((data["risk_score"] < 30).sum())
    medium_risk = int(((data["risk_score"] >= 30) & (data["risk_score"] < 70)).sum())
    high_risk = int((data["risk_score"] >= 70).sum())

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Flagged merchants", f"{flagged_count}")
    col2.metric("Merchant coverage", f"{flagged_count}/{total_merchants}")
    col3.metric("Average risk", f"{avg_risk:.2f}")
    col4.metric("Max risk", f"{max_risk:.2f}")
    
    st.divider()
    col_low, col_med, col_high = st.columns(3)
    col_low.markdown(f"🟢 **Low risk (0-30)**: {low_risk} merchants")
    col_med.markdown(f"🟡 **Needs review (30-70)**: {medium_risk} merchants")
    col_high.markdown(f"🔴 **High risk (70-100)**: {high_risk} merchants")


def render_distribution_charts(data):
    category_summary = (
        data.groupby("declared_category", as_index=False)["risk_score"].mean().sort_values("risk_score", ascending=False)
    )
    category_summary["declared_category"] = category_summary["declared_category"].astype(str)
    
    # Assign tier color to each category based on its average risk score
    def get_bar_color(score):
        if score < 30:
            return TIER_CONFIG["low"]["color"]
        elif score < 70:
            return TIER_CONFIG["medium"]["color"]
        else:
            return TIER_CONFIG["high"]["color"]
    
    category_summary["color"] = category_summary["risk_score"].apply(get_bar_color)

    # Create Plotly bar chart with tier colors
    fig_category = go.Figure(data=[
        go.Bar(
            x=category_summary["declared_category"],
            y=category_summary["risk_score"],
            marker=dict(color=category_summary["color"]),
            text=category_summary["risk_score"].round(2),
            textposition="auto",
            hovertemplate="<b>%{x}</b><br>Average Risk: %{y:.2f}<extra></extra>"
        )
    ])
    fig_category.update_layout(
        title="Average risk by category",
        xaxis_title="Category",
        yaxis_title="Risk Score",
        showlegend=False,
        hovermode="x unified",
        height=400,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0.05)",
    )
    st.plotly_chart(fig_category, use_container_width=True)

    # Flagged merchants bar chart
    top_flagged = data[data["is_flagged"]].head(10)[["merchant_id", "business_name", "risk_score", "tier_color"]]
    if not top_flagged.empty:
        fig_flagged = go.Figure(data=[
            go.Bar(
                x=top_flagged["merchant_id"],
                y=top_flagged["risk_score"],
                marker=dict(color=top_flagged["tier_color"]),
                text=top_flagged["risk_score"].round(2),
                textposition="auto",
                hovertemplate="<b>%{x}</b><br>Risk Score: %{y:.2f}<extra></extra>"
            )
        ])
        fig_flagged.update_layout(
            title="Highest-risk flagged merchants",
            xaxis_title="Merchant ID",
            yaxis_title="Risk Score",
            showlegend=False,
            hovermode="x unified",
            height=400,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0.05)",
        )
        st.plotly_chart(fig_flagged, use_container_width=True)


def render_alert_table(data):
    st.subheader("Merchant risk table")
    
    # Create a display dataframe with formatted tier column
    display_df = data[["merchant_id", "business_name", "declared_category", "risk_score", "tier", "explanation"]].copy()
    display_df = display_df.sort_values(["risk_score", "merchant_id"], ascending=[False, True])
    
    # Use st.dataframe with custom formatting
    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "merchant_id": st.column_config.TextColumn("ID", width="small"),
            "business_name": st.column_config.TextColumn("Business"),
            "declared_category": st.column_config.TextColumn("Category", width="small"),
            "risk_score": st.column_config.NumberColumn("Risk Score", format="%.2f", width="small"),
            "tier": st.column_config.TextColumn("Tier", width="small"),
            "explanation": st.column_config.TextColumn("Explanation", width="large"),
        }
    )


def main():
    st.title("MerchantGuard")
    st.caption("AI-assisted merchant risk monitoring for fintech operations")

    st.sidebar.button("🔄 Refresh data", on_click=refresh_data, use_container_width=True)

    df = load_risk_data()
    if df.empty:
        st.error("No scored merchant data found. Run the scoring pipeline first: python src/generate_sample_data.py -> python src/baseline.py -> python src/scoring.py")
        return

    categories = ["All"] + sorted(df["declared_category"].unique().tolist())
    selected_category = st.sidebar.selectbox("Filter by category", categories)
    min_risk = st.sidebar.slider("Minimum score to display", min_value=0.0, max_value=100.0, value=0.0, step=1.0)

    filtered = df.copy()
    if selected_category != "All":
        filtered = filtered[filtered["declared_category"] == selected_category]
    filtered = filtered[filtered["risk_score"] >= min_risk]

    render_top_overview(filtered)

    st.subheader("Risk summary")
    col1, col2 = st.columns([2, 1])
    with col1:
        render_distribution_charts(filtered)
    with col2:
        st.subheader("Flagged merchants")
        flagged = filtered[filtered["is_flagged"]].head(10)[["merchant_id", "business_name", "risk_score", "tier_symbol", "tier", "explanation"]]
        if flagged.empty:
            st.info("No merchants are currently flagged for this threshold.")
        else:
            for _, row in flagged.iterrows():
                with st.container():
                    st.markdown(f"### {row['tier_symbol']} {row['merchant_id']} · {row['business_name']}")
                    st.caption(f"**{row['tier']}** | Risk score: {row['risk_score']:.2f}")
                    st.write(row["explanation"])
                    st.divider()

    render_alert_table(filtered)


if __name__ == "__main__":
    main()
