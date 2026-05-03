"""
src/preprocess.py
------------------
Text cleaning and NLP preprocessing pipeline.
Handles: lowercasing, URL/mention/hashtag removal, emoji removal,
         punctuation removal, stopword filtering, and stemming.
"""

import re
import string
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# ── download required NLTK data (runs once) ──────────────────────────────────
for resource in ["stopwords", "punkt", "punkt_tab"]:
    try:
        nltk.data.find(f"tokenizers/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)

try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords", quiet=True)

STOP_WORDS = set(stopwords.words("english"))
stemmer    = PorterStemmer()

# ── individual cleaning helpers ───────────────────────────────────────────────

def remove_urls(text: str) -> str:
    """Remove http/https URLs."""
    return re.sub(r"http\S+|www\S+", "", text)

def remove_mentions(text: str) -> str:
    """Remove @mentions."""
    return re.sub(r"@\w+", "", text)

def remove_hashtags(text: str) -> str:
    """Remove #hashtags (keep the word, remove the #)."""
    return re.sub(r"#(\w+)", r"\1", text)

def remove_emojis(text: str) -> str:
    """Remove emojis and non-ASCII characters."""
    emoji_pattern = re.compile(
        "["
        u"\U0001F600-\U0001F64F"
        u"\U0001F300-\U0001F5FF"
        u"\U0001F680-\U0001F6FF"
        u"\U0001F1E0-\U0001F1FF"
        u"\U00002702-\U000027B0"
        u"\U000024C2-\U0001F251"
        "]+",
        flags=re.UNICODE,
    )
    return emoji_pattern.sub("", text)

def remove_punctuation(text: str) -> str:
    """Remove punctuation."""
    return text.translate(str.maketrans("", "", string.punctuation))

def remove_numbers(text: str) -> str:
    """Remove standalone numbers."""
    return re.sub(r"\b\d+\b", "", text)

def remove_extra_spaces(text: str) -> str:
    """Collapse multiple whitespace into one."""
    return re.sub(r"\s+", " ", text).strip()

def remove_stopwords(text: str) -> str:
    """Remove English stopwords."""
    tokens = text.split()
    return " ".join(t for t in tokens if t not in STOP_WORDS)

def stem_text(text: str) -> str:
    """Apply Porter stemming to each token."""
    tokens = text.split()
    return " ".join(stemmer.stem(t) for t in tokens)

# ── full pipeline ─────────────────────────────────────────────────────────────

def clean_text(text: str, stem: bool = False) -> str:
    """
    Run the full cleaning pipeline on a single text string.
    
    Parameters
    ----------
    text : str   – raw social media text
    stem : bool  – whether to apply stemming (default False for readability)
    
    Returns
    -------
    str – cleaned text
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = remove_urls(text)
    text = remove_mentions(text)
    text = remove_hashtags(text)
    text = remove_emojis(text)
    text = remove_punctuation(text)
    text = remove_numbers(text)
    text = remove_extra_spaces(text)
    text = remove_stopwords(text)
    if stem:
        text = stem_text(text)
    return text


def preprocess_dataframe(df: pd.DataFrame,
                          text_col: str = "text",
                          stem: bool = False) -> pd.DataFrame:
    """
    Apply cleaning to an entire DataFrame column.
    Adds a new column 'cleaned_text' and returns the modified DataFrame.
    """
    df = df.copy()
    df["cleaned_text"] = df[text_col].apply(lambda t: clean_text(t, stem=stem))
    # Drop rows where cleaned text is empty
    df = df[df["cleaned_text"].str.strip() != ""].reset_index(drop=True)
    return df


# ── quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    sample = "I absolutely LOVE this product! 😍 Visit http://buy.now for details. #amazing @brand"
    print("Original :", sample)
    print("Cleaned  :", clean_text(sample))
    print("Stemmed  :", clean_text(sample, stem=True))
