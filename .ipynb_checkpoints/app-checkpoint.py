# ============================================================
#  app.py — Streamlit Web App for Sentiment Analysis
#  Run with:  streamlit run app.py
# ============================================================

import re
import os
import joblib
import nltk
import numpy as np
import streamlit as st

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download("stopwords", quiet=True)
nltk.download("wordnet",   quiet=True)

MODEL_PATH = "sentiment_model.pkl"
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Sentiment Analyzer",
    page_icon="🎬",
    layout="centered",
)

# ── Helpers ──────────────────────────────────────────────────
def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words]
    return " ".join(tokens)


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error(f"Model not found. Run `python train.py` first.")
        st.stop()
    return joblib.load(MODEL_PATH)


def analyze(text: str, model):
    cleaned = clean_text(text)
    pred    = model.predict([cleaned])[0]
    proba   = model.predict_proba([cleaned])[0]
    return pred, proba


# ── UI ───────────────────────────────────────────────────────
st.title("🎬 Movie Review Sentiment Analyzer")
st.markdown("*Powered by TF-IDF + Logistic Regression*")
st.divider()

model = load_model()

# ── Single review ────────────────────────────────────────────
st.subheader("📝 Analyze a Single Review")
user_input = st.text_area(
    "Enter your movie review:",
    placeholder="e.g. This was an absolutely fantastic film!",
    height=130,
)

if st.button("🔍 Analyze", use_container_width=True):
    if not user_input.strip():
        st.warning("Please enter some text.")
    else:
        pred, proba = analyze(user_input, model)
        pos_score   = proba[1] * 100
        neg_score   = proba[0] * 100

        if pred == 1:
            st.success(f"**POSITIVE** 😊  —  {pos_score:.1f}% confidence")
        else:
            st.error(f"**NEGATIVE** 😞  —  {neg_score:.1f}% confidence")

        col1, col2 = st.columns(2)
        col1.metric("Positive Score", f"{pos_score:.1f}%")
        col2.metric("Negative Score", f"{neg_score:.1f}%")

        st.progress(int(pos_score))

st.divider()

# ── Batch analysis ───────────────────────────────────────────
st.subheader("📋 Batch Analysis")
st.markdown("Enter multiple reviews (one per line):")

batch_input = st.text_area(
    "Reviews:",
    height=150,
    placeholder="I loved this movie!\nTerrible acting and plot.\nIt was just okay.",
    key="batch",
)

if st.button("🔍 Analyze All", use_container_width=True):
    lines = [l.strip() for l in batch_input.strip().split("\n") if l.strip()]
    if not lines:
        st.warning("Please enter at least one review.")
    else:
        results = []
        for line in lines:
            pred, proba = analyze(line, model)
            results.append({
                "Review"     : line[:70] + ("..." if len(line) > 70 else ""),
                "Sentiment"  : "😊 Positive" if pred == 1 else "😞 Negative",
                "Confidence" : f"{max(proba) * 100:.1f}%",
            })

        import pandas as pd
        df = pd.DataFrame(results)
        st.dataframe(df, use_container_width=True)

        pos_count = sum(1 for r in results if "Positive" in r["Sentiment"])
        neg_count = len(results) - pos_count
        st.markdown(f"**Summary:** {pos_count} Positive · {neg_count} Negative")

st.divider()

# ── Try sample reviews ───────────────────────────────────────
st.subheader("💡 Try These Examples")
examples = {
    "Very Positive": "An absolute masterpiece! The acting was superb and the story kept me glued to the screen throughout.",
    "Very Negative": "Worst movie ever. Boring, predictable, and a complete waste of time. I walked out halfway.",
    "Mixed":         "The visuals were stunning but the plot was disappointing. Not what I expected at all.",
}

for label, text in examples.items():
    if st.button(f"Try: {label}", use_container_width=True):
        pred, proba = analyze(text, model)
        result = "😊 POSITIVE" if pred == 1 else "😞 NEGATIVE"
        conf   = f"{max(proba) * 100:.1f}%"
        st.info(f"**{result}** ({conf} confidence)\n\n*\"{text}\"*")
