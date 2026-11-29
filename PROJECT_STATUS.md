# NewsLens — Project Status

**Status:** Development frozen; portfolio prototype retained  
**Last documented:** 2026-11-30  
**Repository:** https://github.com/amsheera2005/NewsLens

## What this project currently demonstrates

NewsLens is a Streamlit prototype for personalized news recommendation using the Microsoft MIND small dataset. Its implemented pipeline combines:

- Category-level per-user Beta-Bernoulli Thompson Sampling.
- TF-IDF article representations and content similarity.
- Category-level user similarity.
- Mood/category signals, popularity signals, and cold-start onboarding.
- A SQLite-backed application layer and a Streamlit interface.

The current bandit should be described accurately as **per-user category-level Thompson Sampling**, not as a fully context-conditioned contextual bandit. The collaborative component uses category vectors rather than a conventional user-item interaction matrix.

## Verified work recorded during the local audit

The following results were observed in the development environment:

- Python 3.11.4 environment created and the Streamlit app launched locally.
- The user logged in and reached the dashboard and feed.
- The feed generated cold-start recommendations after the user selected **Get Recommendations**.
- A Like action displayed a confirmation toast and appeared in recent activity.
- Dataset preprocessing completed with 65,238 combined unique news records, 156,965 behavior records, 50,000 user profiles, a TF-IDF matrix of shape (65238, 5000), and a category profile matrix of shape (50000, 17).
- The offline training pipeline was corrected to use observed impressions rather than fabricating impressions from category click counts.
- A training run processed 5,843,444 observed impressions: 236,344 clicks and 5,607,100 non-clicks (observed CTR 4.0446%). The run completed and saved a bandit artifact locally.
- A recommendation smoke test for one MIND user returned 10 recommendations with no duplicate IDs and no previously read IDs in that test.

These are implementation and smoke-test observations, **not evidence of measured ranking quality or a production-ready service**.

## Known limitations at freeze

The following issues were identified and were not fixed or fully validated before development was paused:

1. **Duplicate Like update:** the application calls `engine.record_click(...)` and then directly calls `engine.bandit.update(...)` again. `record_click()` already updates the bandit, so positive feedback is counted twice.
2. **Live model persistence:** `save_bandit()` exists, but the audit found no call site that saves the bandit after live Like/Skip feedback. In-memory learning may be lost when the process restarts.
3. **Dwell-time accuracy:** `handle_click()` defaults to `dwell_time=5.0`; some Like paths do not pass measured dwell time. Five seconds must not be presented as verified reading time.
4. **Feedback model:** fractional positive rewards and full negative Skip updates are heuristic Beta parameter updates, not a calibrated Bernoulli observation model.
5. **Category metadata:** one activity entry displayed a pedestrian-injury article under the `music` category. The source of this mismatch was not isolated.
6. **Category filtering and ranking:** the recommendation candidate-generation and filtering logic needs further validation; ranking quality has not been established.
7. **Authentication:** the Google JWT helper was found to decode the payload without verifying the signature and relevant claims. This must be treated as a security issue, not secure authentication.
8. **Article count discrepancy:** the dashboard showed 51,282 articles while preprocessing produced 65,238 combined train/dev news records. The displayed count was not reconciled.
9. **Read action wording:** the UI labels an abstract display as full article text.
10. **Evaluation:** no rigorous offline ranking evaluation (for example, NDCG@K, Recall@K, MAP@K, coverage, and diversity under a leakage-safe split) was completed.
11. **Context and embeddings:** entity embeddings are produced but are not used by the recommendation engine; some live-context messaging may overstate its influence on ranking.

## Recommended portfolio description

Describe NewsLens as a **working academic/hackathon prototype with an offline MIND-based training pipeline and hybrid category/content recommendation components**. Be clear that live feedback, persistence, security, and ranking evaluation have known limitations.

Do not claim production readiness, validated recommendation lift, sub-500ms performance as a measured guarantee, or a fully contextual RL system without new evidence.

## Freeze decision

No further feature work is planned in this development pass. This status records the project's state honestly so it can be revisited later without losing the technical context. "Frozen" means work has stopped; it does not mean every known defect has been resolved.