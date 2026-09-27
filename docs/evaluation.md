# Evaluation semantics

- Each decision uses h=32 history points and is labelled positive if any of the next f=4 points is anomalous.
- Seeds: 0, 1, 2. SMD is averaged over its 28 entities before seed aggregation.
- No point adjustment.
- The frozen encoder is Chronos-T5-small, not the Bolt speed-experiment variant.
- The cache extractor retains squared TSFM Mahalanobis distances as a storage convention. The staged fusion loader takes the square root before reference-score calibration. Do not take the square root a second time or substitute already-converted caches without updating the contract.
- DEN uses ordinary Mahalanobis distance.
- Fusion is margin-only (`relative_joint_margin`), not the legacy fixed 2:1:2 pipeline or full stability/agreement variant.
- Weights use the full unlabeled target score distribution. This is transductive adaptation and requires stating the target-data access assumption.
- Candidate thresholds are generated from training, validation and target score sources. The final reported threshold is selected using test F1 among 39 candidates. This is an oracle-assisted benchmark; it is not a deployable normal-calibration result.
- Main results must not be mixed with the frozen-Bolt timing experiments or exploratory PAKDD work.

## Author-confirmed implementation (2026-09-26)

The author explicitly selected forecast discrepancy + 0.3 times the time/frequency cosine gap. `main.py` computes this in `_branch_raw_scores`; `diagnose_score_components.py` sets `TF_SCORE_WEIGHT = 0.3`. Algorithm files and archived results are unchanged. The supplied PDF equation (4) currently omits this additional term; the author decision establishes the code version but does not automatically resolve manuscript consistency.

## Remaining PDF/source differences

- PDF equation (19) blends uniform weights with the soft prior: `(1-Gamma)*u + Gamma*q`. The archived margin-only router instead blends its direct-KS prior with a selected specialist: `(1-confidence)*direct + confidence*specialist` (`complementarity_router/router.py`). These are different algorithms, not notation changes.
- PDF Global Evidence takes the representation immediately before the forecaster output head. The staged code `_time_repr_np` obtains the temporal representation from `self.tf_encoder`. Equivalence has not been established.
- Do not present the PDF framework image as an exact code diagram until these differences are resolved. No PDF text, algorithm implementation or results have been edited.
