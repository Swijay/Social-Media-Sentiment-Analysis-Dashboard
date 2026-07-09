"""
src/train_model.py
-------------------
Full ML training pipeline:
  1. Load & preprocess dataset
  2. TF-IDF vectorization
  3. Train Logistic Regression (+ optional Random Forest & Naive Bayes)
  4. Evaluate with accuracy, classification report, confusion matrix
  5. Save model artifacts to models/
"""

import os
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")           # headless mode for saving figures
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection   import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model      import LogisticRegression
from sklearn.naive_bayes       import MultinomialNB
from sklearn.ensemble          import RandomForestClassifier
from sklearn.metrics           import (accuracy_score, classification_report,
                                       confusion_matrix, ConfusionMatrixDisplay)
from sklearn.pipeline          import Pipeline

warnings.filterwarnings("ignore")

# -- path helpers --------------------------------------------------------------
ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA = os.path.join(ROOT, "data", "social_media_posts.csv")
TWEETCLAW_DATA = os.path.join(ROOT, "data", "tweetclaw_social_media_posts.csv")
DATA = TWEETCLAW_DATA if os.path.exists(TWEETCLAW_DATA) else DEFAULT_DATA
MODELS  = os.path.join(ROOT, "models")
OUTPUTS = os.path.join(ROOT, "outputs")
os.makedirs(MODELS,  exist_ok=True)
os.makedirs(OUTPUTS, exist_ok=True)

# -- import local preprocess ----------------------------------------------------
import sys
sys.path.insert(0, ROOT)
from src.preprocess import preprocess_dataframe

# -- label encoding ------------------------------------------------------------
LABEL_MAP     = {"Positive": 2, "Neutral": 1, "Negative": 0}
INV_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}


def load_data() -> pd.DataFrame:
    if not os.path.exists(DATA):
        raise FileNotFoundError(
            f"Dataset not found at {DATA}\n"
            "Run:  python data/generate_dataset.py"
        )
    df = pd.read_csv(DATA)
    print(f"-  Loaded {len(df)} rows | columns: {list(df.columns)}")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add simple engineered features for analysis (not used in TF-IDF model)."""
    df = preprocess_dataframe(df, text_col="text", stem=False)
    df["text_length"]  = df["text"].str.len()
    df["word_count"]   = df["text"].str.split().str.len()
    df["label"]        = df["sentiment"].map(LABEL_MAP)
    return df


def build_pipeline(model_name: str = "lr") -> Pipeline:
    """
    Build a sklearn Pipeline: TF-IDF - classifier.
    model_name: 'lr' | 'nb' | 'rf'
    """
    tfidf = TfidfVectorizer(
        max_features   = 5000,
        ngram_range    = (1, 2),   # unigrams + bigrams
        min_df         = 2,
        sublinear_tf   = True,
    )
    if model_name == "lr":
        clf = LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced",
                                  random_state=42)
    elif model_name == "nb":
        clf = MultinomialNB(alpha=0.5)
    else:   # rf
        clf = RandomForestClassifier(n_estimators=200, random_state=42,
                                      class_weight="balanced", n_jobs=-1)

    return Pipeline([("tfidf", tfidf), ("clf", clf)])


def evaluate(pipeline, X_test, y_test, model_name: str):
    """Print metrics and save confusion matrix plot."""
    y_pred = pipeline.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)

    print(f"\n{'='*50}")
    print(f"  Model : {model_name.upper()}")
    print(f"  Test Accuracy : {acc*100:.2f}%")
    print(f"{'='*50}")
    print(classification_report(y_test, y_pred,
                                 target_names=["Negative","Neutral","Positive"]))

    # -- confusion matrix ------------------------------------------------------
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Negative","Neutral","Positive"],
                yticklabels=["Negative","Neutral","Positive"], ax=ax)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual",    fontsize=12)
    ax.set_title(f"Confusion Matrix - {model_name.upper()} (Acc: {acc*100:.1f}%)",
                  fontsize=13)
    plt.tight_layout()
    cm_path = os.path.join(OUTPUTS, f"confusion_matrix_{model_name}.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"  Confusion matrix saved - {cm_path}")
    return acc


def save_artifacts(pipeline, vectorizer_inside: bool = True):
    """Persist the fitted pipeline (includes TF-IDF and classifier)."""
    path = os.path.join(MODELS, "sentiment_pipeline.pkl")
    with open(path, "wb") as f:
        pickle.dump(pipeline, f)
    print(f"\n-  Pipeline saved - {path}")

    # Also save label map for the app
    lmap_path = os.path.join(MODELS, "label_map.pkl")
    with open(lmap_path, "wb") as f:
        pickle.dump({"label_map": LABEL_MAP, "inv_label_map": INV_LABEL_MAP}, f)
    print(f"-  Label map saved - {lmap_path}")


def plot_sentiment_distribution(df: pd.DataFrame):
    """Bar chart of sentiment class balance."""
    counts = df["sentiment"].value_counts()
    colors = {"Positive": "#22c55e", "Neutral": "#f59e0b", "Negative": "#ef4444"}
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(counts.index, counts.values,
                   color=[colors[s] for s in counts.index], edgecolor="white", width=0.5)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                str(val), ha="center", fontsize=11, fontweight="bold")
    ax.set_title("Sentiment Class Distribution", fontsize=14, fontweight="bold")
    ax.set_ylabel("Number of Posts")
    ax.set_xlabel("Sentiment")
    ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout()
    out = os.path.join(OUTPUTS, "sentiment_distribution.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"-  Sentiment distribution chart - {out}")


def plot_platform_breakdown(df: pd.DataFrame):
    """Stacked bar of sentiment per platform."""
    pivot = (df.groupby(["platform","sentiment"])
               .size()
               .unstack(fill_value=0))
    colors = {"Positive":"#22c55e","Neutral":"#f59e0b","Negative":"#ef4444"}
    ax = pivot.plot(kind="bar", stacked=True, figsize=(9,5),
                    color=[colors[c] for c in pivot.columns], edgecolor="white")
    ax.set_title("Sentiment by Platform", fontsize=14, fontweight="bold")
    ax.set_xlabel("Platform"); ax.set_ylabel("Post Count")
    ax.legend(title="Sentiment", bbox_to_anchor=(1,1))
    plt.xticks(rotation=30)
    plt.tight_layout()
    out = os.path.join(OUTPUTS, "platform_sentiment.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"-  Platform breakdown chart - {out}")


# -- main ----------------------------------------------------------------------
def main():
    print("\n-  Starting Training Pipeline -\n")

    # 1. load & preprocess
    df = load_data()
    df = engineer_features(df)
    print(f"\n-  Label counts:\n{df['sentiment'].value_counts()}\n")

    # 2. charts
    plot_sentiment_distribution(df)
    plot_platform_breakdown(df)

    # 3. train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        df["cleaned_text"], df["label"],
        test_size=0.20, random_state=42, stratify=df["label"]
    )
    print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")

    # 4. build & train best model (Logistic Regression)
    pipeline = build_pipeline("lr")
    pipeline.fit(X_train, y_train)

    # 5. evaluate
    evaluate(pipeline, X_test, y_test, "lr")

    # 6. save
    save_artifacts(pipeline)

    print("\n-  Training complete! All artifacts saved.\n")


if __name__ == "__main__":
    main()
