# ============================================================
#  Sentiment Analysis — End-to-End Training Pipeline
#  Dataset: IMDb Movie Reviews (via sklearn)
#  Model: TF-IDF + Logistic Regression (+ optional LSTM)
# ============================================================

import os
import re
import nltk
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.datasets import load_files
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score, roc_curve
)
from sklearn.pipeline import Pipeline

# ── Download NLTK resources ──────────────────────────────────
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)

# ── Config ───────────────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE     = 0.2
MAX_FEATURES  = 10_000
MODEL_PATH    = "sentiment_model.pkl"

lemmatizer = WordNetLemmatizer()
stop_words  = set(stopwords.words("english"))


# ── 1. Load Data ─────────────────────────────────────────────
def load_sample_data():
    """
    Uses a small hard-coded dataset so the script runs
    without downloading the full IMDb corpus.
    Replace this with load_imdb() below for the real thing.
    """
    reviews = [
        # Positive
        "This movie was absolutely fantastic! I loved every moment of it.",
        "An outstanding film with brilliant performances and a gripping story.",
        "One of the best movies I have ever seen. Highly recommended!",
        "The acting was superb and the direction was flawless.",
        "A masterpiece. The plot twists kept me on the edge of my seat.",
        "Wonderful storytelling and beautiful cinematography.",
        "I enjoyed this film from start to finish. Great cast!",
        "A feel-good movie with a heartwarming story.",
        "Incredible visuals and an emotional soundtrack.",
        "Loved the character development. A truly memorable experience.",
        # Negative
        "Terrible movie. Complete waste of time and money.",
        "Awful plot with no character development whatsoever.",
        "I fell asleep halfway through. Extremely boring.",
        "The worst film I have seen in years. Avoid at all costs.",
        "Poor acting and a nonsensical storyline.",
        "Very disappointing. The trailer was way better than the movie.",
        "Dull, predictable, and painfully slow.",
        "I cannot believe how bad this was. The script was garbage.",
        "Completely unoriginal and forgettable.",
        "A total disaster. Nothing worked in this film.",
    ]
    labels = [1] * 10 + [0] * 10   # 1 = positive, 0 = negative
    return reviews, labels


def load_imdb_from_csv(path: str):
    """
    Load IMDb data from a CSV with columns ['review', 'sentiment'].
    sentiment values: 'positive' / 'negative'
    Download from: https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
    """
    df = pd.read_csv(path)
    df["label"] = (df["sentiment"] == "positive").astype(int)
    return df["review"].tolist(), df["label"].tolist()


# ── 2. Preprocessing ─────────────────────────────────────────
def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)          # remove HTML tags
    text = re.sub(r"http\S+|www\S+", " ", text)   # remove URLs
    text = re.sub(r"[^a-z\s]", " ", text)         # keep letters only
    text = re.sub(r"\s+", " ", text).strip()       # collapse whitespace
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words]
    return " ".join(tokens)


def preprocess(texts):
    print("🔄 Cleaning text...")
    return [clean_text(t) for t in texts]


# ── 3. Build & Train Pipeline ────────────────────────────────
def build_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=MAX_FEATURES,
            ngram_range=(1, 2),        # unigrams + bigrams
            sublinear_tf=True,
            min_df=2,
        )),
        ("clf", LogisticRegression(
            C=1.0,
            solver="lbfgs",
            max_iter=1000,
            random_state=RANDOM_STATE,
        )),
    ])


# ── 4. Evaluate ──────────────────────────────────────────────
def evaluate(model, X_test, y_test):
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print("\n📊 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Negative", "Positive"]))
    print(f"✅ Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    print(f"✅ ROC-AUC  : {roc_auc_score(y_test, y_proba):.4f}")

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Neg", "Pos"], yticklabels=["Neg", "Pos"])
    plt.title("Confusion Matrix")
    plt.ylabel("Actual"); plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    print("💾 Saved: confusion_matrix.png")

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_test, y_proba):.2f}")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC Curve"); plt.legend()
    plt.tight_layout()
    plt.savefig("roc_curve.png", dpi=150)
    print("💾 Saved: roc_curve.png")


# ── 5. Top Features ──────────────────────────────────────────
def show_top_features(model, n=15):
    vectorizer = model.named_steps["tfidf"]
    clf        = model.named_steps["clf"]
    feature_names = vectorizer.get_feature_names_out()
    coefs = clf.coef_[0]

    top_pos = np.argsort(coefs)[-n:][::-1]
    top_neg = np.argsort(coefs)[:n]

    print(f"\n🔝 Top {n} Positive Words:", [feature_names[i] for i in top_pos])
    print(f"🔝 Top {n} Negative Words:", [feature_names[i] for i in top_neg])

    # Bar chart
    indices  = np.concatenate([top_pos, top_neg])
    words    = [feature_names[i] for i in indices]
    scores   = coefs[indices]
    colors   = ["steelblue" if s > 0 else "tomato" for s in scores]

    plt.figure(figsize=(10, 6))
    plt.barh(words, scores, color=colors)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.title("Top Feature Weights (TF-IDF Logistic Regression)")
    plt.xlabel("Coefficient")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig("top_features.png", dpi=150)
    print("💾 Saved: top_features.png")


# ── Main ─────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  Sentiment Analysis — Training Pipeline")
    print("=" * 55)

    # ── Load data ────────────────────────────────────────────
    # Option A: built-in sample (runs immediately)
    texts, labels = load_sample_data()

    # Option B: real IMDb CSV (uncomment after downloading)
    # texts, labels = load_imdb_from_csv("data/IMDB Dataset.csv")

    print(f"📦 Total samples : {len(texts)}")
    print(f"   Positive      : {sum(labels)}")
    print(f"   Negative      : {len(labels) - sum(labels)}")

    # ── Preprocess ───────────────────────────────────────────
    cleaned = preprocess(texts)

    # ── Split ────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        cleaned, labels, test_size=TEST_SIZE,
        random_state=RANDOM_STATE, stratify=labels
    )
    print(f"\n🔀 Train: {len(X_train)}  |  Test: {len(X_test)}")

    # ── Train ────────────────────────────────────────────────
    print("\n🚀 Training model...")
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    print("✅ Training complete!")

    # ── Evaluate ─────────────────────────────────────────────
    evaluate(pipeline, X_test, y_test)

    # ── Feature importance ───────────────────────────────────
    show_top_features(pipeline)

    # ── Save model ───────────────────────────────────────────
    joblib.dump(pipeline, MODEL_PATH)
    print(f"\n💾 Model saved to: {MODEL_PATH}")
    print("\n✅ Done! Run  python predict.py  to test predictions.")
