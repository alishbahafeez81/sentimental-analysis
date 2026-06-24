# ============================================================
#  predict.py — Run inference with the saved model
# ============================================================

import re
import joblib
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download("stopwords", quiet=True)
nltk.download("wordnet",   quiet=True)

MODEL_PATH  = "sentiment_model.pkl"
lemmatizer  = WordNetLemmatizer()
stop_words  = set(stopwords.words("english"))


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words]
    return " ".join(tokens)


def predict(texts, model):
    """
    texts : str or list[str]
    Returns list of dicts with label + confidence.
    """
    if isinstance(texts, str):
        texts = [texts]
    cleaned  = [clean_text(t) for t in texts]
    preds    = model.predict(cleaned)
    probas   = model.predict_proba(cleaned)
    results  = []
    for text, pred, proba in zip(texts, preds, probas):
        results.append({
            "text"      : text[:80] + ("..." if len(text) > 80 else ""),
            "label"     : "POSITIVE 😊" if pred == 1 else "NEGATIVE 😞",
            "confidence": f"{max(proba) * 100:.1f}%",
        })
    return results


# ── Demo ─────────────────────────────────────────────────────
if __name__ == "__main__":
    model = joblib.load(MODEL_PATH)
    print(f"✅ Model loaded from {MODEL_PATH}\n")

    samples = [
        "This movie was absolutely amazing! Best film of the year.",
        "Terrible acting and a boring storyline. I want my money back.",
        "It was okay, not great but not bad either.",
        "A masterpiece of modern cinema. Truly unforgettable.",
        "I couldn't finish watching it. So dull and predictable.",
    ]

    print("─" * 60)
    for r in predict(samples, model):
        print(f"Text       : {r['text']}")
        print(f"Prediction : {r['label']}  ({r['confidence']} confidence)")
        print("─" * 60)
