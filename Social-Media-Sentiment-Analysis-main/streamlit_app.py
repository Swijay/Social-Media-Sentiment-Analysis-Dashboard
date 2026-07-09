import os
import sys
import pandas as pd
import streamlit as st
import plotly.express as px

# -----------------------------------------
# PROJECT PATH SETUP
# -----------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from src.predict import predict_single, predict_batch

# -----------------------------------------
# PAGE CONFIG
# -----------------------------------------
st.set_page_config(
    page_title="Social Media Sentiment Analysis Dashboard",
    page_icon="📊",
    layout="wide"
)

# -----------------------------------------
# LOAD DATASET
# -----------------------------------------
DEFAULT_DATA_PATH = os.path.join(ROOT, "data", "social_media_posts.csv")
TWEETCLAW_DATA_PATH = os.path.join(ROOT, "data", "tweetclaw_social_media_posts.csv")
DATA_PATH = TWEETCLAW_DATA_PATH if os.path.exists(TWEETCLAW_DATA_PATH) else DEFAULT_DATA_PATH

@st.cache_data
def load_data():
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    return None

df = load_data()

# -----------------------------------------
# SIDEBAR
# -----------------------------------------
st.sidebar.title("📌 Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Dashboard", "Single Text Prediction", "CSV Batch Prediction", "Dataset Preview"]
)

st.sidebar.markdown("---")
st.sidebar.info("ML + NLP based sentiment analysis dashboard using Streamlit.")

# -----------------------------------------
# TITLE
# -----------------------------------------
st.title("📊 Social Media Sentiment Analysis Dashboard")
st.write("Analyze social media comments and classify them as Positive, Negative, or Neutral.")

# -----------------------------------------
# DASHBOARD PAGE
# -----------------------------------------
if page == "Dashboard":
    st.header("📈 Sentiment Analytics Overview")

    if df is None:
        st.error("Dataset not found. Please check data/social_media_posts.csv or run the TweetClaw import command.")
    else:
        total_posts = len(df)
        positive = int((df["sentiment"] == "Positive").sum())
        negative = int((df["sentiment"] == "Negative").sum())
        neutral = int((df["sentiment"] == "Neutral").sum())

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Posts", total_posts)
        col2.metric("Positive", positive)
        col3.metric("Negative", negative)
        col4.metric("Neutral", neutral)

        st.markdown("---")

        col5, col6 = st.columns(2)

        with col5:
            sentiment_counts = df["sentiment"].value_counts().reset_index()
            sentiment_counts.columns = ["Sentiment", "Count"]

            fig_pie = px.pie(
                sentiment_counts,
                names="Sentiment",
                values="Count",
                title="Sentiment Distribution"
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        with col6:
            fig_bar = px.bar(
                sentiment_counts,
                x="Sentiment",
                y="Count",
                title="Sentiment Count"
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        if "platform" in df.columns:
            st.subheader("Platform-wise Sentiment Analysis")

            platform_sentiment = df.groupby(["platform", "sentiment"]).size().reset_index(name="Count")

            fig_platform = px.bar(
                platform_sentiment,
                x="platform",
                y="Count",
                color="sentiment",
                barmode="group",
                title="Sentiment by Platform"
            )
            st.plotly_chart(fig_platform, use_container_width=True)

        if "brand" in df.columns:
            st.subheader("Top Brands with Negative Feedback")

            negative_df = df[df["sentiment"] == "Negative"]

            if not negative_df.empty:
                brand_negative = negative_df["brand"].value_counts().head(10).reset_index()
                brand_negative.columns = ["Brand", "Negative Count"]

                fig_brand = px.bar(
                    brand_negative,
                    x="Brand",
                    y="Negative Count",
                    title="Top Negative Feedback Brands"
                )
                st.plotly_chart(fig_brand, use_container_width=True)
            else:
                st.success("No negative feedback found.")

# -----------------------------------------
# SINGLE TEXT PREDICTION PAGE
# -----------------------------------------
elif page == "Single Text Prediction":
    st.header("🔍 Single Text Sentiment Prediction")

    user_text = st.text_area(
        "Enter social media comment, tweet, or review:",
        placeholder="Example: This product is amazing and delivery was very fast!"
    )

    if st.button("Analyze Sentiment"):
        if user_text.strip() == "":
            st.warning("Please enter some text first.")
        else:
            result = predict_single(user_text)

            sentiment = result["sentiment"]
            confidence = result["confidence"]
            probabilities = result["probabilities"]

            st.subheader("Prediction Result")

            if sentiment == "Positive":
                st.success(f"Sentiment: {sentiment}")
            elif sentiment == "Negative":
                st.error(f"Sentiment: {sentiment}")
            else:
                st.info(f"Sentiment: {sentiment}")

            st.metric("Confidence", f"{confidence}%")

            st.write("Cleaned Text:")
            st.code(result["cleaned_text"])

            prob_df = pd.DataFrame({
                "Sentiment": list(probabilities.keys()),
                "Probability": list(probabilities.values())
            })

            fig_prob = px.bar(
                prob_df,
                x="Sentiment",
                y="Probability",
                title="Prediction Probability"
            )
            st.plotly_chart(fig_prob, use_container_width=True)

# -----------------------------------------
# CSV BATCH PREDICTION PAGE
# -----------------------------------------
elif page == "CSV Batch Prediction":
    st.header("📁 CSV Batch Sentiment Prediction")

    st.write("Upload a CSV file with a text column.")

    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded_file is not None:
        upload_df = pd.read_csv(uploaded_file)

        st.subheader("Uploaded Data Preview")
        st.dataframe(upload_df.head())

        text_column = st.selectbox("Select text column", upload_df.columns)

        if st.button("Predict Sentiments"):
            final_df = upload_df.copy()
            final_df[text_column] = final_df[text_column].fillna("").astype(str).str.strip()
            final_df = final_df[final_df[text_column] != ""].copy()

            if final_df.empty:
                st.warning("No non-empty text rows found in the selected column.")
                st.stop()

            texts = final_df[text_column].tolist()
            result_df = predict_batch(texts)

            final_df["Predicted Sentiment"] = result_df["sentiment"]
            final_df["Confidence"] = result_df["confidence"]

            st.subheader("Prediction Output")
            st.dataframe(final_df)

            sentiment_counts = final_df["Predicted Sentiment"].value_counts().reset_index()
            sentiment_counts.columns = ["Sentiment", "Count"]

            fig = px.pie(
                sentiment_counts,
                names="Sentiment",
                values="Count",
                title="Uploaded CSV Sentiment Distribution"
            )
            st.plotly_chart(fig, use_container_width=True)

            csv = final_df.to_csv(index=False).encode("utf-8")

            st.download_button(
                label="Download Prediction CSV",
                data=csv,
                file_name="sentiment_predictions.csv",
                mime="text/csv"
            )

# -----------------------------------------
# DATASET PREVIEW PAGE
# -----------------------------------------
elif page == "Dataset Preview":
    st.header("📄 Dataset Preview")

    if df is None:
        st.error("Dataset not found.")
    else:
        st.dataframe(df.head(20))

        st.subheader("Dataset Shape")
        st.write(f"Rows: {df.shape[0]}")
        st.write(f"Columns: {df.shape[1]}")

        st.subheader("Columns")
        st.write(list(df.columns))
