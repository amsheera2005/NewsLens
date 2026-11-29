# NewsLens — Personalized News Recommendation

NewsLens is a Python-based news recommendation prototype built with the Microsoft MIND dataset. It explores personalized content ranking by combining user interest signals, article content similarity, category-level Thompson Sampling, and cold-start onboarding in a Streamlit application.

## Core components

- **Recommendation engine:** Hybrid ranking that combines category-level Thompson Sampling, TF-IDF content similarity, category-based user similarity, mood/category signals, and popularity.
- **Personalization:** User profiles are derived from interaction histories and category preferences, with history-dependent weighting of recommendation signals.
- **Cold-start onboarding:** Initial interests provide a starting point for users without an established reading history.
- **News representation:** Article text is transformed into TF-IDF features for content-based similarity.
- **Offline data pipeline:** MIND news and behavior records are parsed into user profiles, feature matrices, and model artifacts.
- **Application layer:** Streamlit interface with SQLite-backed user and interaction records.

The bandit component uses per-user Beta distributions over news categories. The collaborative component compares category-preference vectors; it is not a conventional user-item collaborative filtering matrix.

## Technology

Python · Streamlit · NumPy · Pandas · scikit-learn · TF-IDF · Thompson Sampling · SQLite

## Dataset and training

NewsLens uses the [Microsoft MIND dataset](https://msnews.github.io/), a public dataset for news recommendation research.

The preprocessing pipeline combines the small train and development news files, builds user profiles from behavior histories, and generates TF-IDF and category-preference features. A recorded local preprocessing run produced:

- 65,238 unique news records
- 156,965 behavior records
- 50,000 user profiles
- TF-IDF matrix with 5,000 features
- Category-preference matrix with 17 categories

The offline bandit training pipeline learns from observed impression and click labels. In one recorded run it processed 5,843,444 impressions, including 236,344 clicks. These are dataset-processing statistics, not a claim of measured recommendation lift.

## Run locally

Use Python 3.10 or newer.

1. Clone the repository and enter the project directory.
2. Install dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

3. Download the MIND small train and development datasets from the [official dataset page](https://msnews.github.io/). Extract them so the repository contains:

   ```text
   MINDsmall_train/
   MINDsmall_dev/
   ```

   Each directory should contain the dataset TSV and embedding files supplied with that split.

4. Generate the local preprocessing and model artifacts:

   ```bash
   python train_model.py
   ```

5. Start the application:

   ```bash
   streamlit run app.py
   ```

Some optional integrations may require credentials. Keep API keys and service credentials outside source control.

## Project structure

| File | Purpose |
|---|---|
| `app.py` | Streamlit application |
| `recommendation_engine.py` | Hybrid ranking and recommendation components |
| `data_processor.py` | MIND parsing and feature generation |
| `train_model.py` | Offline model-training pipeline |
| `database.py` | SQLite data access |
| `mood_handler.py` | Mood and category signal handling |
| `news_api.py` | External news retrieval |
| `models/` | Generated local model artifacts |

## Research reference

Wu et al., “MIND: A Large-scale Dataset for News Recommendation,” ACL 2020. [Dataset and paper resources](https://msnews.github.io/).

The original project README records adaptation from Group-2_Moodflixx (IIT Mandi Hackathon — Movie Recommendation). Preserve applicable attribution and license terms when reusing code.
