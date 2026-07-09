# Social Media Sentiment Analysis

A professional end-to-end sentiment analysis project for social media text built with Python, NLP preprocessing, machine learning, and an interactive Streamlit dashboard.

## 🧩 Business Problem Statement

Social media generates huge volumes of customer feedback every day, but manual review is slow and unreliable. This project addresses the need for automated sentiment classification so brands can quickly identify positive, neutral, and negative reactions, monitor reputation, and make faster data-driven decisions.

## 🚀 Project Overview

This repository demonstrates a full sentiment analysis pipeline for social media content. It includes:

- Synthetic dataset generation for social media posts
- Text preprocessing and sentiment labeling
- Model training with TF-IDF and Logistic Regression
- Single-text and batch CSV prediction support
- Interactive Streamlit dashboard for visualization and analysis

## ✨ Features

- Synthetic dataset creation with sentiment, platform, and brand metadata
- Cleaned text preprocessing for improved model performance
- Sentiment classification into `Positive`, `Neutral`, and `Negative`
- Dashboard analytics with sentiment distribution and platform-level visuals
- Single text and CSV batch inference
- Model & label artifacts saved under `models/`

## 📁 Folder Structure

```
Social-Media-Sentiment-Analysis-main/
├── main.py
├── streamlit_app.py
├── requirements.txt
├── README.md
├── data/
│   ├── generate_dataset.py
│   └── social_media_posts.csv
├── models/
│   ├── sentiment_pipeline.pkl
│   └── label_map.pkl
├── outputs/
│   └── (evaluation charts and diagnostics)
└── src/
    ├── __init__.py
    ├── preprocess.py
    ├── predict.py
    └── train_model.py
```

## 📁 Repository Structure

- `main.py` — Orchestrates dataset generation, model training, and dashboard launch
- `streamlit_app.py` — Streamlit dashboard for analysis and prediction
- `data/` — Dataset generation script and generated CSV file
- `models/` — Persisted model pipeline and label mapping artifacts
- `outputs/` — Saved evaluation charts and analysis outputs
- `src/` — ML pipeline, preprocessing, and prediction utilities

## ⚙️ Requirements

Install the dependencies with pip:

```bash
pip install -r requirements.txt
```

## ▶️ How to Run

1. Generate the synthetic dataset (if not already present):

```bash
python data/generate_dataset.py
```

2. Train the sentiment model:

```bash
python src/train_model.py
```

3. Launch the dashboard:

```bash
streamlit run streamlit_app.py
```

4. Or use the main orchestrator to run everything in sequence:

```bash
python main.py
```

### Optional flags for `main.py`

- `--skip-train` — Skip retraining if model files already exist
- `--data-only` — Only generate the dataset and then exit

## 🧠 Model Details

- Preprocessing: custom NLP cleaning in `src/preprocess.py`
- Vectorization: `TfidfVectorizer` with unigram + bigram features
- Classifier: `LogisticRegression` with class balancing
- Saved artifacts:
  - `models/sentiment_pipeline.pkl`
  - `models/label_map.pkl`

## 📊 Dashboard Capabilities

The Streamlit app provides:

- Sentiment distribution overview
- Sentiment counts and metrics
- Platform-wise sentiment analysis
- Negative feedback brand analysis
- Single-text sentiment prediction
- CSV batch sentiment prediction

## 📝 Notes

- Ensure `data/social_media_posts.csv` is available before training or launching the dashboard.
- The dashboard reads the dataset from `data/social_media_posts.csv`.
- If the model is missing, run `python src/train_model.py` first.
- The CSV batch predictor skips blank text rows and warns when the selected
  column has no usable text.

## Optional TweetClaw or Xquik Import

Convert a reviewed TweetClaw or Xquik export into the training dataset shape:

```bash
python scripts/tweetclaw_to_social_media_posts.py examples/tweetclaw-export.json
python src/train_model.py
streamlit run streamlit_app.py
```

The converter accepts JSON, JSONL, or CSV exports, maps common text and
sentiment fields into `post_id,platform,brand,text,sentiment,likes,shares,date`,
dedupes by post id or text, and skips rows without text. Use
`--default-sentiment Neutral` only for unlabeled exports that you want to review
inside this project.

## � Future Solution Ideas

- Add real-time social media ingestion from Twitter, Instagram, YouTube, or other APIs
- Upgrade the ML pipeline with transformer-based NLP models like BERT or DistilBERT
- Add multilingual sentiment analysis for broader audience coverage
- Deploy the app as a web service with user authentication and role-based dashboards
- Automate model retraining and monitoring for production-ready sentiment tracking

## �👤 Author

**Swijay Singh**

---

Happy analyzing! 📊
