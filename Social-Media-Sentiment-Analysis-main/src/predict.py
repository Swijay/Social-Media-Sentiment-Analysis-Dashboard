"""
src/predict.py
---------------
Sentiment prediction module.
Loads the trained pipeline from models/ and predicts on new text.
Supports single-text and batch (DataFrame) prediction.
"""

import os
import sys
import pickle
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.preprocess import clean_text

MODELS = os.path.join(ROOT, "models")

# -- lazy-load -----------------------------------------------------------------
_pipeline  = None
_label_map = None

def _load_artifacts():
    global _pipeline, _label_map
    if _pipeline is None:
        pipeline_path = os.path.join(MODELS, "sentiment_pipeline.pkl")
        lmap_path     = os.path.join(MODELS, "label_map.pkl")

        if not os.path.exists(pipeline_path):
            raise FileNotFoundError(
                f"Model not found at {pipeline_path}\n"
                "Run:  python src/train_model.py"
            )
        with open(pipeline_path, "rb") as f:
            _pipeline = pickle.load(f)
        with open(lmap_path, "rb") as f:
            data = pickle.load(f)
            _label_map = data["inv_label_map"]

    return _pipeline, _label_map


# -- public API ----------------------------------------------------------------

def predict_single(text: str) -> dict:
    """
    Predict sentiment for a single text string.
    
    Returns
    -------
    dict with keys: cleaned_text, sentiment, confidence, probabilities
    """
    pipeline, label_map = _load_artifacts()
    cleaned  = clean_text(text)
    label_id = pipeline.predict([cleaned])[0]
    proba    = pipeline.predict_proba([cleaned])[0]

    label_names = ["Negative", "Neutral", "Positive"]   # class order: 0,1,2
    proba_dict  = {label_names[i]: round(float(proba[i]) * 100, 2) for i in range(3)}

    return {
        "original_text": text,
        "cleaned_text":  cleaned,
        "sentiment":     label_map[label_id],
        "confidence":    round(float(max(proba)) * 100, 2),
        "probabilities": proba_dict,
    }


def predict_batch(texts: list) -> pd.DataFrame:
    """
    Predict sentiment for a list of texts.
    
    Returns
    -------
    pd.DataFrame with columns: text, cleaned_text, sentiment, confidence
    """
    pipeline, label_map = _load_artifacts()
    cleaned    = [clean_text(t) for t in texts]
    labels     = pipeline.predict(cleaned)
    probas     = pipeline.predict_proba(cleaned)

    records = []
    for raw, cl, lbl, prob in zip(texts, cleaned, labels, probas):
        records.append({
            "text":         raw,
            "cleaned_text": cl,
            "sentiment":    label_map[lbl],
            "confidence":   round(float(max(prob)) * 100, 2),
        })
    return pd.DataFrame(records)


# -- quick demo ----------------------------------------------------------------
if __name__ == "__main__":
    test_cases = [
        "The product quality is absolutely amazing! Love it!",
        "Terrible service. My order is 2 weeks late and nobody responds.",
        "Just checked my delivery status. It's on the way.",
        "Best app update ever - so smooth and fast! -",
        "Got charged twice. This is a scam!",
        "The package arrived today. Haven't opened it yet.",
    ]

    print("\n" + "="*60)
    print("  SENTIMENT PREDICTION - DEMO")
    print("="*60)

    for text in test_cases:
        result = predict_single(text)
        emoji  = {"Positive":"-","Negative":"-","Neutral":"-"}
        print(f"\n-  {text}")
        print(f"     Sentiment  : {emoji[result['sentiment']]} {result['sentiment']}")
        print(f"     Confidence : {result['confidence']}%")
        print(f"     Probs      : {result['probabilities']}")
