  # Business Report: Notebook 08 (Updated with Notebook 09 Feature Audit)

  ## Context

  This report reflects the latest LTR workflow after:
  - model improvements in `notebooks/08_high_impact_ltr_improvements.ipynb`
  - feature-importance and redundancy audit in `notebooks/09_feature_importance_audit.ipynb`

  Data source used:
  - `data/ltr/search_results/search_results_flat.csv`

  ---

  ## What Changed

  ## 1) Modeling and validation protocol (Notebook 08)

  - Kept ranking approach with `XGBRanker` and `objective=rank:ndcg`
  - Added stronger validation logic:
    - group-aware splits by `job_id`
    - repeated group-based CV
    - untouched final test evaluation
  - Reduced model complexity and retuned hyperparameters

  Final selected parameters:
  - `learning_rate`: `0.05`
  - `max_depth`: `4`
  - `min_child_weight`: `5`
  - `subsample`: `0.8`
  - `colsample_bytree`: `1.0`
  - `n_estimators`: `200`
  - `reg_lambda`: `2.0`

  ## 2) Feature cleanup (Notebook 09)

  Audit findings:
  - 26 total numeric features
  - 12 zero-gain features (unused by model)
  - multiple highly correlated feature pairs (redundancy)

  Recommended keep set (10 features):
  - `rrf_score`
  - `skills_candidate_precision`
  - `bm25_search_text`
  - `must_have_coverage`
  - `cand_skills_l1`
  - `nn_distance`
  - `must_have_missing_l1`
  - `job_skills_l1`
  - `experience_years_diff`
  - `job_must_have_l1`

  ---

  ## Key Performance Results

  ## A) Tuned model before robust final split (Notebook 08 tuned test block)

  - `NDCG@1`: `0.3333`
  - `NDCG@3`: `0.4218`
  - `NDCG@5`: `0.3948`
  - `NDCG@10`: `0.3958`

  ## B) Final model on untouched test (Notebook 08 final block)

  ### Precision / Recall (relevant = label >= 1)
  - `P@1`: `1.0000`
  - `P@3`: `1.0000`
  - `P@5`: `1.0000`
  - `P@10`: `0.9500`
  - `R@1`: `0.0143`
  - `R@3`: `0.0429`
  - `R@5`: `0.0715`
  - `R@10`: `0.1360`

  ### Precision / Recall (relevant = label >= 2)
  - `P@1`: `1.0000`
  - `P@3`: `1.0000`
  - `P@5`: `1.0000`
  - `P@10`: `0.7000`
  - `R@1`: `0.0356`
  - `R@3`: `0.1069`
  - `R@5`: `0.1781`
  - `R@10`: `0.2494`

  ### NDCG
  - `NDCG@1`: `0.8333`
  - `NDCG@3`: `0.8333`
  - `NDCG@5`: `0.8309`
  - `NDCG@10`: `0.7482`

  ---

  ## Business Interpretation

  - The current model is strong for top-of-list candidate quality:
    - top positions are highly relevant (`P@1`, `P@3`, `P@5` all very high)
    - first-page ranking quality is strong (`NDCG@10 = 0.7482`)
  - Precision remains high while recall stays naturally lower at small k, which is expected in ranking use-cases with larger pools.
  - Feature simplification from Notebook 09 improves explainability and should reduce overfitting risk from redundant signals.

  ---

  ## Risks / Caveats

  - Dataset still has limited unique `job_id` groups; variance risk remains if new job distributions differ.
  - Results should be tracked over time with new labeled jobs.
  - Keep monitoring for drift in high-impact features (`rrf_score`, `skills_candidate_precision`, `must_have_coverage`).

  ---

  ## Recommended Next Steps

  1. Train and score using the 10-feature recommended set from Notebook 09 as default.
  2. Keep the untouched-test protocol and repeated group CV for every retrain.
  3. Expand labeled jobs (highest impact action for robustness).
  4. Track business KPIs in production:
    - shortlist acceptance rate
    - interview conversion from top-10
    - NDCG@10 and P@10 (label>=2) on fresh labeled batches

  ---

  ## Final Conclusion

  After applying robust validation strategy (Notebook 08) and feature rationalization (Notebook 09), the model shows strong practical ranking quality and is suitable as the current production candidate, with continued gains expected from additional labeled jobs.

