# Business Report: LTR Model Assessment (Notebooks 07 and 08)

## Scope

This report summarizes business-relevant findings from:
- `notebooks/07_model_training.ipynb` (baseline LambdaMART / LTR evaluation)
- `notebooks/08_high_impact_ltr_improvements.ipynb` (group-aware split + ranking objective tuning + hard-negative weighting)

The goal is to assess ranking quality for candidate retrieval and decide whether the improved approach should replace the baseline.

---

## Executive Summary

- Notebook 07 shows **strong top-of-list precision** and **moderate ranking quality** overall.
- Notebook 08 introduces high-impact improvements and yields **better NDCG and better top-k precision on test** versus its own baseline.
- The tuned ranker in Notebook 08 improves ranking quality, especially in the top 10:
  - `NDCG@10`: `0.3669 -> 0.4590` on test (**+0.0921 absolute**).
  - `P@10` (relevant >= 1): `0.5000 -> 0.6500` on test.
  - `P@10` (relevant >= 2): `0.3500 -> 0.4500` on test.
- Recommendation: adopt the Notebook 08 training strategy as the new baseline for production experiments.

---

## Key Results

## Notebook 07 (Current/Baseline Reference)

### Ranking quality
- `NDCG@1`: `0.9167`
- `NDCG@3`: `0.7202`
- `NDCG@5`: `0.6785`
- `NDCG@10`: `0.6706`

### Precision/Recall (relevant = label >= 1)
- `P@1`: `1.0000`
- `P@3`: `1.0000`
- `P@5`: `1.0000`
- `P@10`: `0.9000`
- `R@1`: `0.0143`
- `R@3`: `0.0429`
- `R@5`: `0.0715`
- `R@10`: `0.1291`

### Precision/Recall (relevant = label >= 2)
- `P@1`: `1.0000`
- `P@3`: `0.6667`
- `P@5`: `0.6000`
- `P@10`: `0.6500`
- `R@1`: `0.0356`
- `R@3`: `0.0669`
- `R@5`: `0.1025`
- `R@10`: `0.2294`

Interpretation: strong first-page quality, but recall remains low (expected with large candidate pools and small k).

---

## Notebook 08 (High-Impact Improvements)

Implemented changes:
- Group-aware splitting by `job_id` (prevents leakage across queries)
- Ranking objective `rank:ndcg`
- Hard-negative emphasis (group-level weights derived from hard negative density)
- Parameter search optimizing validation `NDCG@10`

Best tuned parameters found:
- `learning_rate=0.03`
- `max_depth=3`
- `min_child_weight=3`
- `n_estimators=600`
- `subsample=0.8`
- `colsample_bytree=0.8`

Best validation `NDCG@10`: `0.8205`

### Test comparison in Notebook 08

#### Baseline (within Notebook 08)
- `NDCG@1`: `0.0000`
- `NDCG@3`: `0.4423`
- `NDCG@5`: `0.4096`
- `NDCG@10`: `0.3669`

#### Tuned model
- `NDCG@1`: `0.1667`
- `NDCG@3`: `0.5205`
- `NDCG@5`: `0.4929`
- `NDCG@10`: `0.4590`

### Delta (Tuned - Baseline, test)
- `NDCG@1`: `+0.1667`
- `NDCG@3`: `+0.0782`
- `NDCG@5`: `+0.0833`
- `NDCG@10`: `+0.0921`

### Precision/Recall uplift at k=10 (test)
- Relevant >= 1: `P@10 0.5000 -> 0.6500`
- Relevant >= 2: `P@10 0.3500 -> 0.4500`
- Recall also improves at `k=10`:
  - Relevant >= 1: `R@10 0.0733 -> 0.0952`
  - Relevant >= 2: `R@10 0.1323 -> 0.1645`

Business interpretation: higher quality in the top 10 candidate slate, which directly benefits recruiter trust and shortlist efficiency.

---

## Business Impact

- Better top-k ranking means recruiters see more relevant candidates earlier.
- Higher `NDCG@10` is aligned with practical UX: ordering quality in the first results page matters most.
- Gains in `P@10` reduce manual screening time and improve acceptance of AI-ranked lists.

---

## Risks and Caveats

- Dataset size is relatively small (limited number of jobs/groups), so variance across splits can be high.
- Validation metrics are very strong; test metrics are lower, indicating likely distribution shift or small-sample instability.
- Further robustness checks are needed before full production rollout.

---

## Recommendations

1. Use Notebook 08 training setup as the default candidate ranker baseline for next iteration.
2. Run repeated group-based cross-validation across jobs to measure variance.
3. Track production-oriented KPIs:
   - Precision@10 (relevant >= 2)
   - NDCG@10
   - Recruiter acceptance/shortlist rate
4. Expand training labels (especially high-quality positives and hard negatives) to stabilize top-rank performance.
5. Keep a champion/challenger evaluation pipeline using the exported file:
   - `data/ltr/search_results/test_predictions_ranker_improved.csv`

---

## Final Decision (Current Stage)

Proceed with the Notebook 08 tuned ranker as the preferred model for the next controlled experiment, while continuing data and label expansion to improve generalization.

