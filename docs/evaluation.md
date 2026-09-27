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
