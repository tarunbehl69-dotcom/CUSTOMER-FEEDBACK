"""
Customer Feedback Analysis Dashboard
=====================================
A Streamlit dashboard for analyzing customer feedback data.

Run with:
    streamlit run feedback_dashboard.py

Required packages:
    pip install streamlit pandas numpy plotly
"""

import re
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ------------------------------------------------------------------
# Page configuration
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Customer Feedback Analysis",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------
# Simple styling
# ------------------------------------------------------------------
st.markdown(
    """
    <style>
    .main { background-color: #fafafa; }
    .block-container { padding-top: 2rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #eaeaea;
        border-radius: 12px;
        padding: 15px 15px 10px 15px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    }
    h1, h2, h3 { color: #1f2933; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# Lightweight lexicon-based sentiment scorer (no external NLP downloads)
# ------------------------------------------------------------------
POSITIVE_WORDS = {
    "good", "great", "excellent", "amazing", "awesome", "love", "loved",
    "happy", "satisfied", "fantastic", "wonderful", "helpful", "friendly",
    "fast", "easy", "smooth", "perfect", "best", "recommend", "quality",
    "nice", "pleased", "impressed", "reliable", "efficient", "clean",
    "affordable", "responsive", "delight", "delighted", "superb", "outstanding",
}

NEGATIVE_WORDS = {
    "bad", "poor", "terrible", "awful", "horrible", "hate", "hated",
    "disappointed", "disappointing", "slow", "rude", "broken", "worst",
    "unhappy", "issue", "issues", "problem", "problems", "complain",
    "complaint", "delay", "delayed", "expensive", "difficult", "confusing",
    "annoying", "waste", "unresponsive", "faulty", "damaged", "refund",
    "cancel", "cancelled", "frustrating", "useless",
}

NEGATIONS = {"not", "no", "never", "n't", "cannot", "cant", "won't"}


def score_sentiment(text: str) -> float:
    """Return a polarity score in [-1, 1] using a simple lexicon approach."""
    if not isinstance(text, str) or text.strip() == "":
        return 0.0

    words = re.findall(r"[a-zA-Z']+", text.lower())
    if not words:
        return 0.0

    score = 0
    for i, w in enumerate(words):
        polarity = 0
        if w in POSITIVE_WORDS:
            polarity = 1
        elif w in NEGATIVE_WORDS:
            polarity = -1

        if polarity != 0:
            # flip polarity if a negation word appears shortly before it
            window = words[max(0, i - 3): i]
            if any(neg in window for neg in NEGATIONS):
                polarity *= -1
            score += polarity

    return float(np.clip(score / max(len(words) / 6, 1), -1, 1))


def classify_sentiment(score: float) -> str:
    if score > 0.1:
        return "Positive"
    elif score < -0.1:
        return "Negative"
    return "Neutral"


SENTIMENT_COLORS = {"Positive": "#2ecc71", "Neutral": "#95a5a6", "Negative": "#e74c3c"}

# ------------------------------------------------------------------
# Sample data generator (used when no CSV is uploaded)
# ------------------------------------------------------------------
@st.cache_data
def generate_sample_data(n=400, seed=42):
    rng = np.random.default_rng(seed)
    regions = ["North", "South", "East", "West", "Central"]
    products = ["Mobile App", "Website", "Support Team", "Billing", "Delivery"]

    sample_comments = {
        5: ["Excellent service, really happy with the quality!",
            "Amazing experience, the team was very helpful and fast.",
            "Great product, I would recommend it to everyone."],
        4: ["Good experience overall, quite satisfied.",
            "Nice and easy to use, minor issues but mostly good.",
            "Pretty reliable service, happy with it."],
        3: ["It was okay, nothing special.",
            "Average experience, could be better.",
            "Neutral feeling, some good some bad."],
        2: ["Disappointed with the delay in delivery.",
            "Not great, had some issues with support.",
            "Confusing interface and slow response."],
        1: ["Terrible experience, very poor quality.",
            "Awful service, will not recommend, complete waste.",
            "Worst support ever, rude staff and broken product."],
    }

    dates = pd.date_range("2024-01-01", "2024-12-31", periods=n)
    ratings = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.07, 0.10, 0.18, 0.30, 0.35])
    data = {
        "Date": dates,
        "Customer": [f"Customer_{i}" for i in range(1, n + 1)],
        "Region": rng.choice(regions, size=n),
        "Product": rng.choice(products, size=n),
        "Rating": ratings,
        "Feedback": [rng.choice(sample_comments[r]) for r in ratings],
    }
    return pd.DataFrame(data)


# ------------------------------------------------------------------
# Data loading helpers
# ------------------------------------------------------------------
def find_column(df, candidates):
    for c in candidates:
        for col in df.columns:
            if col.strip().lower() == c:
                return col
    return None


@st.cache_data
def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    date_col = find_column(df, ["date", "feedback date", "created_at", "timestamp"])
    region_col = find_column(df, ["region", "location", "area", "city"])
    rating_col = find_column(df, ["rating", "score", "stars"])
    text_col = find_column(df, ["feedback", "comment", "review", "text", "feedback_text"])
    customer_col = find_column(df, ["customer", "customer_name", "name", "user"])
    product_col = find_column(df, ["product", "category", "service"])

    rename_map = {}
    if date_col: rename_map[date_col] = "Date"
    if region_col: rename_map[region_col] = "Region"
    if rating_col: rename_map[rating_col] = "Rating"
    if text_col: rename_map[text_col] = "Feedback"
    if customer_col: rename_map[customer_col] = "Customer"
    if product_col: rename_map[product_col] = "Product"
    df = df.rename(columns=rename_map)

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    else:
        df["Date"] = pd.NaT

    if "Region" not in df.columns:
        df["Region"] = "Unknown"
    df["Region"] = df["Region"].fillna("Unknown").astype(str)

    if "Rating" in df.columns:
        df["Rating"] = pd.to_numeric(df["Rating"], errors="coerce")
    else:
        df["Rating"] = np.nan

    if "Feedback" not in df.columns:
        df["Feedback"] = ""
    df["Feedback"] = df["Feedback"].fillna("").astype(str)

    if "Customer" not in df.columns:
        df["Customer"] = [f"Customer_{i}" for i in range(1, len(df) + 1)]

    if "Product" not in df.columns:
        df["Product"] = "General"

    df["Sentiment_Score"] = df["Feedback"].apply(score_sentiment)
    df["Sentiment"] = df["Sentiment_Score"].apply(classify_sentiment)

    df = df.dropna(subset=["Date"]) if df["Date"].notna().any() else df
    df["Month"] = df["Date"].dt.to_period("M").astype(str) if df["Date"].notna().any() else "N/A"

    return df


# ------------------------------------------------------------------
# Sidebar - data source & filters
# ------------------------------------------------------------------
st.sidebar.title("💬 Feedback Dashboard")
st.sidebar.markdown("Upload your customer feedback CSV, or explore with sample data.")

uploaded_file = st.sidebar.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is not None:
    try:
        raw_df = pd.read_csv(uploaded_file)
        st.sidebar.success(f"Loaded {len(raw_df)} rows.")
    except Exception as e:
        st.sidebar.error(f"Could not read file: {e}")
        raw_df = generate_sample_data()
else:
    st.sidebar.info("No file uploaded — showing sample data.")
    raw_df = generate_sample_data()

df = prepare_data(raw_df)

st.sidebar.markdown("---")
st.sidebar.subheader("Filters")

regions = sorted(df["Region"].unique().tolist())
selected_regions = st.sidebar.multiselect("Region", options=regions, default=regions)

if df["Rating"].notna().any():
    min_r, max_r = int(np.nanmin(df["Rating"])), int(np.nanmax(df["Rating"]))
else:
    min_r, max_r = 1, 5
rating_range = st.sidebar.slider("Rating range", min_value=1, max_value=5,
                                  value=(min_r if min_r >= 1 else 1, max_r if max_r <= 5 else 5))

sentiment_options = ["Positive", "Neutral", "Negative"]
selected_sentiments = st.sidebar.multiselect("Sentiment", options=sentiment_options, default=sentiment_options)

if df["Date"].notna().any():
    min_date, max_date = df["Date"].min(), df["Date"].max()
    date_range = st.sidebar.date_input("Date range", value=(min_date.date(), max_date.date()))
else:
    date_range = None

# Apply filters
filtered = df[
    df["Region"].isin(selected_regions)
    & df["Rating"].between(rating_range[0], rating_range[1])
    & df["Sentiment"].isin(selected_sentiments)
]

if date_range and isinstance(date_range, (list, tuple)) and len(date_range) == 2:
    start, end = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
    filtered = filtered[(filtered["Date"] >= start) & (filtered["Date"] <= end)]

st.sidebar.markdown("---")
st.sidebar.caption(f"Showing **{len(filtered)}** of {len(df)} feedback entries.")

# ------------------------------------------------------------------
# Header & key metrics
# ------------------------------------------------------------------
st.title("💬 Customer Feedback Analysis Dashboard")
st.caption("Explore ratings, sentiment, and trends across regions and time.")

if filtered.empty:
    st.warning("No data matches the selected filters. Adjust filters in the sidebar.")
    st.stop()

col1, col2, col3, col4, col5 = st.columns(5)
avg_rating = filtered["Rating"].mean()
pos_pct = (filtered["Sentiment"] == "Positive").mean() * 100
neg_pct = (filtered["Sentiment"] == "Negative").mean() * 100
neu_pct = (filtered["Sentiment"] == "Neutral").mean() * 100

col1.metric("Total Feedback", f"{len(filtered):,}")
col2.metric("Average Rating", f"{avg_rating:.2f} ⭐" if not np.isnan(avg_rating) else "N/A")
col3.metric("Positive %", f"{pos_pct:.1f}%")
col4.metric("Neutral %", f"{neu_pct:.1f}%")
col5.metric("Negative %", f"{neg_pct:.1f}%")

st.markdown("---")

# ------------------------------------------------------------------
# Tabs
# ------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    ["⭐ Rating Distribution", "😊 Sentiment Analysis", "📈 Monthly Trend", "📋 Raw Data"]
)

# --- Tab 1: Rating Distribution ---
with tab1:
    c1, c2 = st.columns([1.3, 1])

    with c1:
        rating_counts = (
            filtered["Rating"].dropna().astype(int).value_counts().sort_index().reset_index()
        )
        rating_counts.columns = ["Rating", "Count"]
        fig = px.bar(
            rating_counts, x="Rating", y="Count", text="Count",
            color="Rating", color_continuous_scale="Blues",
            title="Rating Distribution",
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(showlegend=False, coloraxis_showscale=False, xaxis=dict(dtick=1))
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        rating_by_region = (
            filtered.groupby("Region")["Rating"].mean().sort_values(ascending=False).reset_index()
        )
        fig2 = px.bar(
            rating_by_region, x="Rating", y="Region", orientation="h",
            color="Rating", color_continuous_scale="Teal",
            title="Average Rating by Region",
        )
        fig2.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig2, use_container_width=True)

    fig3 = px.box(
        filtered.dropna(subset=["Rating"]), x="Product", y="Rating", color="Product",
        title="Rating Spread by Product / Category",
        points="outliers",
    )
    fig3.update_layout(showlegend=False)
    st.plotly_chart(fig3, use_container_width=True)

# --- Tab 2: Sentiment Analysis ---
with tab2:
    c1, c2 = st.columns(2)

    with c1:
        sentiment_counts = filtered["Sentiment"].value_counts().reindex(
            ["Positive", "Neutral", "Negative"]
        ).fillna(0).reset_index()
        sentiment_counts.columns = ["Sentiment", "Count"]
        fig = px.pie(
            sentiment_counts, names="Sentiment", values="Count", hole=0.45,
            color="Sentiment", color_discrete_map=SENTIMENT_COLORS,
            title="Overall Sentiment Split",
        )
        fig.update_traces(textinfo="percent+label")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        sentiment_region = (
            filtered.groupby(["Region", "Sentiment"]).size().reset_index(name="Count")
        )
        fig2 = px.bar(
            sentiment_region, x="Region", y="Count", color="Sentiment",
            color_discrete_map=SENTIMENT_COLORS, barmode="stack",
            title="Sentiment by Region",
        )
        st.plotly_chart(fig2, use_container_width=True)

    fig3 = px.histogram(
        filtered, x="Sentiment_Score", nbins=30, color="Sentiment",
        color_discrete_map=SENTIMENT_COLORS,
        title="Sentiment Score Distribution (-1 Negative to +1 Positive)",
    )
    st.plotly_chart(fig3, use_container_width=True)

    st.subheader("Sample Feedback by Sentiment")
    sel_sent = st.selectbox("Choose sentiment to preview", sentiment_options)
    preview = filtered[filtered["Sentiment"] == sel_sent][["Date", "Region", "Rating", "Feedback"]]
    st.dataframe(preview.head(10), use_container_width=True, hide_index=True)

# --- Tab 3: Monthly Trend ---
with tab3:
    if filtered["Month"].nunique() > 1:
        monthly = (
            filtered.groupby("Month")
            .agg(Avg_Rating=("Rating", "mean"), Feedback_Count=("Rating", "count"))
            .reset_index()
            .sort_values("Month")
        )
        monthly_sentiment = (
            filtered.groupby(["Month", "Sentiment"]).size().reset_index(name="Count")
        )

        fig = go.Figure()
        fig.add_trace(go.Bar(x=monthly["Month"], y=monthly["Feedback_Count"],
                              name="Feedback Volume", marker_color="#a8c5f7", yaxis="y1"))
        fig.add_trace(go.Scatter(x=monthly["Month"], y=monthly["Avg_Rating"],
                                  name="Average Rating", mode="lines+markers",
                                  marker_color="#e67e22", yaxis="y2"))
        fig.update_layout(
            title="Monthly Feedback Volume & Average Rating",
            yaxis=dict(title="Feedback Volume"),
            yaxis2=dict(title="Average Rating", overlaying="y", side="right", range=[0, 5]),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig, use_container_width=True)

        fig2 = px.area(
            monthly_sentiment, x="Month", y="Count", color="Sentiment",
            color_discrete_map=SENTIMENT_COLORS,
            title="Monthly Sentiment Trend",
        )
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("Not enough date variation in the data to show a monthly trend. "
                 "Make sure your CSV has a valid date column.")

# --- Tab 4: Raw Data ---
with tab4:
    st.subheader("Filtered Data")
    st.dataframe(
        filtered[["Date", "Customer", "Region", "Product", "Rating", "Sentiment", "Feedback"]]
        .sort_values("Date"),
        use_container_width=True,
        hide_index=True,
    )
    csv_data = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download filtered data as CSV",
        data=csv_data,
        file_name="filtered_feedback.csv",
        mime="text/csv",
    )

st.markdown("---")
st.caption("Built with Streamlit, Pandas, NumPy & Plotly · Sentiment analysis uses a lightweight lexicon-based model.")
