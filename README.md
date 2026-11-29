# 📰 NewsLens — News Recommendation Prototype

NewsLens is an academic/hackathon prototype for personalized news recommendation built around the Microsoft MIND small dataset. It combines category-level Thompson Sampling with TF-IDF content similarity, category-level user similarity, mood/category signals, popularity, and cold-start onboarding.

> **Project state: frozen.** Development has been paused. See [`PROJECT_STATUS.md`](PROJECT_STATUS.md) for verified work and known limitations, and [`INTERVIEW_HANDOVER.md`](INTERVIEW_HANDOVER.md) for the technical audit and interview-preparation context.

## What is implemented

- **Category-level Thompson Sampling:** per-user Beta distributions over news categories.
- **Content-based recommendations:** TF-IDF article representations and cosine similarity against user history.
- **Category-level collaborative signal:** user similarity based on category preference vectors.
- **Hybrid ranking:** combines RL, content, collaborative, mood, and popularity signals with history-dependent weights.
- **Cold-start flow:** onboarding interests are used when a user has no reading history.
- **Application:** Streamlit interface with feed, liked articles, profile, dashboard, and analytics pages.
- **Data layer:** MIND preprocessing and SQLite-backed application records.

Terminology matters: the implemented bandit is per-user, category-level Thompson Sampling. It is not a fully context-conditioned contextual bandit. The collaborative signal uses category vectors, not a conventional user-item interaction matrix.

## Dataset and offline training

The project uses the [Microsoft MIND dataset](https://msnews.github.io/). The small train split contains 51,282 news records and 156,965 behavior records. The local preprocessing run combined train and dev news into 65,238 unique article records and built 50,000 user profiles.

The offline bandit training pipeline was corrected to use observed impressions and clicks rather than fabricating impressions from category counts. One recorded training run processed 5,843,444 observed impressions (236,344 clicks and 5,607,100 non-clicks; 4.0446% observed CTR). These are dataset/training statistics, not evidence of recommendation lift.

## Run locally

1. Download and place the MIND data files in the expected `MINDsmall_train/` and `MINDsmall_dev/` directories.
2. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

3. Generate model artifacts (requires the dataset files):

```bash
python train_model.py
```

4. Launch the Streamlit app:

```bash
streamlit run app.py
```

Some optional mood features may require external API credentials. Keep secrets in environment variables or a local `.env` file; do not commit credentials.

## Project structure

```text
app.py                    Streamlit application
recommendation_engine.py Hybrid recommendation components
data_processor.py        MIND parsing and feature generation
train_model.py           Offline training pipeline
database.py              SQLite persistence
mood_handler.py          Mood/category inference
news_api.py              External news retrieval
firebase_config.py       Firebase integration
models/                  Generated model artifacts
```

## Limitations

This repository is a prototype, not a production-ready recommender. The audit identified issues involving duplicate live Like updates, live bandit persistence, assumed dwell time, feedback calibration, category metadata, category filtering, Google JWT verification, article-count display, and missing leakage-safe offline ranking evaluation. Entity embeddings are generated but not currently used by the recommender.

No validated ranking improvement, production security posture, or guaranteed latency target is claimed. Review [`PROJECT_STATUS.md`](PROJECT_STATUS.md) before relying on feature or performance claims.

## References and attribution

- Wu, F. et al., “MIND: A Large-scale Dataset for News Recommendation,” ACL 2020.
- Microsoft News Dataset: https://msnews.github.io/
- The original project README records adaptation from Group-2_Moodflixx (IIT Mandi Hackathon — Movie Recommendation). Preserve applicable attribution and license terms when reusing code.