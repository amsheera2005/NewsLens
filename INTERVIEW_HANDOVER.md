# NewsLens — Interview Handover

Use this document as the continuation brief for a future ChatGPT/AI session. Read `PROJECT_STATUS.md` first for the frozen project's verified state and known limitations.

## Repository and local environment

- GitHub: https://github.com/amsheera2005/NewsLens
- Local Windows path used during the audit: `C:\Users\shaik\NewsLens`
- Python 3.11.4; Windows PowerShell; virtual environment `.venv`.
- Streamlit was run with `streamlit run app.py` at `http://localhost:8501`.
- Main files: `app.py`, `recommendation_engine.py`, `data_processor.py`, `train_model.py`, `database.py`, `mood_handler.py`, `news_api.py`, `firebase_config.py`.

## User's current decision

The user does not want to continue developing NewsLens for now. Treat the project as frozen. Do not initiate more code changes, debugging, cleanup, or feature work unless the user explicitly asks. The immediate goal is to preserve accurate project context in GitHub and later help the user prepare for interviews.

## Dataset and preprocessing facts

- MINDsmall train/dev data was obtained from a Hugging Face mirror because the original Microsoft links were restricted in the environment.
- Combined processed data: 65,238 unique news records; 156,965 behavior records; 50,000 user profiles.
- TF-IDF matrix: `(65238, 5000)`.
- Category-profile/collaborative matrix: `(50000, 17)`.
- 26,904 entity embeddings loaded by preprocessing; recommendation engine does not currently use them.
- Dataset parser counts observed: train news 51,282; train behaviors 156,965; dev news 42,416; dev behaviors 73,152.

## Offline training correction

The original training pipeline incorrectly initialized category bandits using category counts as clicks, fabricated impressions at three times the click count, and then replayed actual impressions. This double-counted positive evidence and invented negative evidence.

`train_model.py` was corrected locally to train from observed impressions only. A successful run processed 5,843,444 impressions: 236,344 clicks and 5,607,100 non-clicks, observed CTR 4.0446%. It processed 50,000 users and saved `models/bandit_model.pkl` locally. Training took approximately 46 seconds.

At the last local Git status check, `train_model.py` was modified and `.venv/` was untracked. Preserve the corrected training script. Do not add `.venv/` or local backup files to Git.

## Architecture — describe accurately

- Streamlit frontend and application orchestration in `app.py`.
- SQLite persistence in `database.py`.
- `recommendation_engine.py` combines category-level per-user Beta-Bernoulli Thompson Sampling, TF-IDF content similarity, category-level user-user similarity, mood/category signals, popularity, and cold-start handling.
- `data_processor.py` parses MIND and builds features and profiles.
- `train_model.py` trains the offline bandit artifact.

Important terminology: this is **per-user category-level Thompson Sampling**, not a fully context-conditioned contextual bandit. Collaborative filtering is based on user category vectors, not a conventional user-item interaction matrix.

## Verified runtime observations

- Streamlit started locally and the user logged in.
- The Feed initially appeared empty because the user had to click **Get Recommendations**.
- After clicking, cold-start recommendations appeared.
- Clicking Like displayed a toast and the interaction appeared in Recent Activity.
- A smoke test for one MIND user returned 10 recommendations, with no duplicate IDs and no already-read IDs in that test.
- These checks demonstrate execution of limited paths, not recommendation quality, persistence, security, or production readiness.

## Important known issues at freeze

See `PROJECT_STATUS.md` for the full list. Highest priority findings:

1. Like is double-counted: `app.py` calls `engine.record_click(...)` and then `engine.bandit.update(...)` again; `record_click()` already updates the bandit.
2. `save_bandit()` exists in `recommendation_engine.py`, but no application call site was found after live Like/Skip feedback. Live updates may be lost on restart.
3. Like handler defaults to `dwell_time=5.0`; this is not necessarily measured reading time.
4. Fractional positive reward and full negative Skip updates are heuristic Beta updates.
5. One pedestrian-injury news article appeared under category `music` in Recent Activity; root cause not isolated.
6. Candidate generation/category filtering and ranking quality need further validation.
7. Google JWT helper in `app.py` decodes token payload without signature/issuer/audience/expiration verification. Treat as an authentication security defect.
8. Dashboard showed 51,282 articles, while combined preprocessing generated 65,238 records.
9. Read action labels an abstract as full article text.
10. No rigorous offline ranking evaluation was completed.
11. Entity embeddings are loaded but unused; some live-context UI claims may not correspond to ranking changes.

## Local backups made during audit

- `app.py.before_feedback_fix`
- `recommendation_engine.py.before_feedback_fix`

No feedback-related source changes had been made at the time of freezing. Do not assume these backups exist on GitHub.

## Interview preparation guidance

- Do not claim production readiness, validated CTR lift, measured sub-500ms performance, or a full contextual RL system.
- Explain the actual Thompson Sampling arm design and what alpha/beta represent.
- Be ready to discuss why fabricated impressions were invalid and how the offline training correction fixed the evidence source.
- Distinguish offline historical training from live explicit user feedback.
- Discuss cold-start, category-level filtering, TF-IDF similarity, collaborative category vectors, and their limitations.
- Be candid about persistence, duplicate updates, dwell-time instrumentation, authentication, and missing ranking evaluation.
- Do not attribute all hackathon/team work to the user without confirming individual contribution.
- If the user later requests development, resume one PowerShell command/action at a time, wait for output, and make no GitHub push without explicit approval.

## Future AI session instruction

Start by reading `PROJECT_STATUS.md` and this file. Ask what the user wants to do next; do not assume they want to resume NewsLens development. The user's current preference is to stop work on this project and preserve it for later interview preparation.