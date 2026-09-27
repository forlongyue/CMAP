"""Fair direct-KS and prior-free shift-router ablation on all seven datasets.

Weights are computed and written before this module calls the label-aware
oracle-best-F1 evaluator.  Every row uses the same source-training z-score,
linear fusion operator, threshold-candidate bank, future-window labels, and
no-point-adjustment protocol.  Only the weight generator changes.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import math
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

from cmap.fusion.complementarity_router import (
    ComplementarityRegimeRouter,
    DirectKSSoftmaxRouter,
    PriorFreeContinuousRouter,
    SOURCE_GROUPS,
    SourceCalibratedSoftRouter,
    aggregate_fingerprints,
    fingerprint_dataset,
    fingerprint_units,
    load_dataset_units,
    source_for,
)
from cmap.paper_config import ROOT
from cmap.fusion.tsfm_fusion_sweep import eval_weight


DATASETS = ("SWAT", "SMD", "GECCO", "PSM", "SWAN", "MSL", "SMAP")
IGCL_F1 = {
    "GECCO": 0.4023,
    "SWAT": 0.7271,
    "MSL": 0.2238,
    "SWAN": 0.5109,
    "PSM": 0.4452,
    "SMAP": 0.2153,
    "SMD": 0.2081,
}
METHODS = (
    "fixed_1_1_1",
    "fixed_2_1_2",
    "direct_ks_plain",
    "direct_ks_dcase",
    "relative_ks",
    "relative_joint_soft",
    "relative_joint_margin",
    "relative_joint_stability",
    "full_without_joint_shift",
    "full_without_stability",
    "full_without_evidence_agreement",
    "full_confidence_router",
    "fixed_half_direct_half_route",
    "hard_shift_gap",
    "legacy_prior_csg",
)


def _normalise(weights):
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    if weights.shape != (3,) or not np.all(np.isfinite(weights)):
        raise ValueError(f"invalid weight vector: {weights}")
    if np.any(weights < 0) or float(np.sum(weights)) <= 0:
        raise ValueError(f"weights must be non-negative and non-zero: {weights}")
    return weights / np.sum(weights)


def _decision_row(dataset, method, decision, fingerprint, held_out_source):
    raw_weights = np.asarray(decision["weights"], dtype=np.float64).reshape(-1)
    evaluation_weight_scale = float(np.sum(raw_weights))
    weights = _normalise(raw_weights)
    direct = decision.get("direct_weights", (math.nan, math.nan, math.nan))
    direct = np.asarray(direct, dtype=np.float64).reshape(-1)
    row = {
        "dataset": dataset,
        "source": held_out_source,
        "method": method,
        "regime": decision.get("regime", "NA"),
        "weight_base": weights[0],
        "weight_den": weights[1],
        "weight_tsfm": weights[2],
        "evaluation_weight_scale": evaluation_weight_scale,
        "direct_weight_base": direct[0],
        "direct_weight_den": direct[1],
        "direct_weight_tsfm": direct[2],
        "ks_base": fingerprint.ks_base,
        "ks_den": fingerprint.ks_den,
        "ks_tsfm": fingerprint.ks_tsfm,
        "density_advantage": fingerprint.density_advantage,
        "joint_graph_shift": fingerprint.joint_graph_shift,
    }
    scalar_keys = (
        "route_confidence",
        "raw_route_confidence",
        "max_route_confidence",
        "base_route_confidence",
        "direct_entropy_confidence",
        "margin_confidence",
        "stability_confidence",
        "prob_den",
        "prob_base_given_not_den",
        "density_gap_threshold",
        "graph_shift_threshold",
        "density_scale",
        "graph_shift_scale",
        "density_range",
        "graph_shift_range",
        "density_gap_half_width",
        "graph_gap_half_width",
        "temperature",
    )
    for key in scalar_keys:
        value = decision.get(key, math.nan)
        row[key] = float(value) if value is not None else math.nan
    row["standardize_ks"] = decision.get("standardize_ks", math.nan)
    row["uses_joint_shift"] = decision.get("uses_joint_shift", math.nan)
    row["uses_stability"] = decision.get("uses_stability", math.nan)
    row["uses_evidence_agreement"] = decision.get(
        "uses_evidence_agreement", math.nan
    )
    row["evidence_agreement"] = decision.get("evidence_agreement", math.nan)
    return row


def build_weight_plan(root, datasets=DATASETS, methods=METHODS):
    """Build all weights without consulting target labels or metrics."""
    datasets = tuple(datasets)
    methods = tuple(methods)
    fingerprints = {}
    unit_fingerprints = {}
    # A restricted evaluation list must not change the source calibration pool.
    for dataset in DATASETS:
        units = load_dataset_units(root, dataset)
        unit_fingerprints[dataset] = fingerprint_units(units)
        fingerprints[dataset] = fingerprint_dataset(units)

    source_fingerprints = {}
    for source, members in SOURCE_GROUPS.items():
        present = [fingerprints[name] for name in members if name in fingerprints]
        if present:
            source_fingerprints[source] = aggregate_fingerprints(present)

    rows = []
    for dataset in datasets:
        held_out_source = source_for(dataset)
        source_train = [
            fingerprint
            for source, fingerprint in source_fingerprints.items()
            if source != held_out_source
        ]
        if len(source_train) < 4:
            raise ValueError(
                f"{dataset}: at least four independent training sources required"
            )
        target = fingerprints[dataset]
        target_units = unit_fingerprints[dataset]

        decisions = {
            "fixed_1_1_1": {
                "regime": "FIXED",
                "weights": np.asarray((1.0, 1.0, 1.0)),
            },
            "fixed_2_1_2": {
                "regime": "FIXED",
                "weights": np.asarray((2.0, 1.0, 2.0)),
            },
            "direct_ks_plain": DirectKSSoftmaxRouter(
                standardize=False
            ).decision(target),
            "direct_ks_dcase": DirectKSSoftmaxRouter(
                standardize=True
            ).decision(target),
        }

        relative = PriorFreeContinuousRouter(
            use_joint_shift=False,
            use_stability=False,
            use_evidence_agreement=False,
        ).fit(source_train)
        decisions["relative_ks"] = relative.decision(target, target_units)

        soft = SourceCalibratedSoftRouter().fit(source_train)
        decisions["relative_joint_soft"] = soft.decision(target)

        margin = PriorFreeContinuousRouter(
            use_joint_shift=True,
            use_stability=False,
            use_evidence_agreement=False,
        ).fit(source_train)
        decisions["relative_joint_margin"] = margin.decision(
            target, target_units
        )

        stability = PriorFreeContinuousRouter(
            use_joint_shift=True,
            use_stability=True,
            use_evidence_agreement=False,
        ).fit(source_train)
        decisions["relative_joint_stability"] = stability.decision(
            target, target_units
        )
        # Same implementation under an explicit leave-one-out name.  Keeping
        # both names lets the progressive and deletion-style tables be audited
        # without changing the actual weights.
        decisions["full_without_evidence_agreement"] = decisions[
            "relative_joint_stability"
        ]

        without_joint = PriorFreeContinuousRouter(
            use_joint_shift=False,
            use_stability=True,
            use_evidence_agreement=True,
        ).fit(source_train)
        decisions["full_without_joint_shift"] = without_joint.decision(
            target, target_units
        )

        without_stability = PriorFreeContinuousRouter(
            use_joint_shift=True,
            use_stability=False,
            use_evidence_agreement=True,
        ).fit(source_train)
        decisions["full_without_stability"] = without_stability.decision(
            target, target_units
        )

        full = PriorFreeContinuousRouter(
            use_joint_shift=True,
            use_stability=True,
            use_evidence_agreement=True,
        ).fit(source_train)
        full_decision = full.decision(
            target, target_units
        )
        decisions["full_confidence_router"] = full_decision
        hard_regime = full.predict_regime(target)
        hard_weights = np.zeros(3, dtype=np.float64)
        hard_weights[{"BASE": 0, "DEN": 1, "TSFM": 2}[hard_regime]] = 1.0
        direct_weights = np.asarray(
            full_decision["direct_weights"], dtype=np.float64
        )
        half_mix = dict(full_decision)
        half_mix.update(
            {
                "regime": hard_regime,
                "weights": 0.5 * direct_weights + 0.5 * hard_weights,
                "raw_route_confidence": 0.5,
                "route_confidence": 0.5,
            }
        )
        decisions["fixed_half_direct_half_route"] = half_mix

        hard_decision = dict(full_decision)
        hard_decision.update(
            {
                "regime": hard_regime,
                "weights": hard_weights,
                "raw_route_confidence": 1.0,
                "route_confidence": 1.0,
            }
        )
        decisions["hard_shift_gap"] = hard_decision

        held_out_datasets = set(SOURCE_GROUPS[held_out_source])
        legacy = ComplementarityRegimeRouter(0.5).fit(
            [
                fingerprints[name]
                for name in DATASETS
                if name not in held_out_datasets
            ]
        )
        decisions["legacy_prior_csg"] = legacy.decision(target)

        for method in methods:
            if method not in decisions:
                raise ValueError(f"unknown method: {method}")
            rows.append(
                _decision_row(
                    dataset,
                    method,
                    decisions[method],
                    target,
                    held_out_source,
                )
            )
    return pd.DataFrame(rows)


def _evaluation_key(row):
    scale = float(row.evaluation_weight_scale)
    return (
        str(row.dataset),
        round(scale * float(row.weight_base), 15),
        round(scale * float(row.weight_den), 15),
        round(scale * float(row.weight_tsfm), 15),
    )


def _evaluate_task(task):
    dataset, weight_base, weight_den, weight_tsfm = task
    result = eval_weight(
        dataset,
        (weight_base, weight_den, weight_tsfm),
        conservative=False,
    )
    return task, result


def evaluate_weight_plan(plan, jobs=1):
    """Evaluate unique dataset/weight pairs; duplicate ablations reuse results."""
    tasks = sorted({_evaluation_key(row) for row in plan.itertuples(index=False)})
    evaluated = {}
    if jobs <= 1:
        for index, task in enumerate(tasks, 1):
            task, result = _evaluate_task(task)
            evaluated[task] = result
            print(
                f"[{index:02d}/{len(tasks):02d}] {task[0]:<6} "
                f"w={tuple(round(x, 4) for x in task[1:])} "
                f"F1={result['f1']:.4f}",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=jobs) as executor:
            futures = {executor.submit(_evaluate_task, task): task for task in tasks}
            completed = 0
            for future in as_completed(futures):
                task, result = future.result()
                evaluated[task] = result
                completed += 1
                print(
                    f"[{completed:02d}/{len(tasks):02d}] {task[0]:<6} "
                    f"w={tuple(round(x, 4) for x in task[1:])} "
                    f"F1={result['f1']:.4f}",
                    flush=True,
                )

    metric_rows = []
    for row in plan.itertuples(index=False):
        key = _evaluation_key(row)
        result = evaluated[key]
        metric_rows.append(result)
    metrics = pd.DataFrame(metric_rows)
    return pd.concat(
        [plan.reset_index(drop=True), metrics.reset_index(drop=True)], axis=1
    )


def _paired_source_deltas(results, method, baseline="direct_ks_dcase"):
    source = (
        results.groupby(["method", "source"], as_index=False)["f1"]
        .mean()
        .pivot(index="source", columns="method", values="f1")
    )
    if method not in source or baseline not in source:
        return np.asarray([], dtype=np.float64)
    return (source[method] - source[baseline]).dropna().to_numpy(dtype=np.float64)


def _cluster_bootstrap_mean_ci(deltas, draws=100000, seed=20260713):
    """Percentile CI over independent source groups (NASA remains one group)."""
    deltas = np.asarray(deltas, dtype=np.float64).reshape(-1)
    if deltas.size == 0:
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, deltas.size, size=(draws, deltas.size))
    means = np.mean(deltas[indices], axis=1)
    low, high = np.quantile(means, (0.025, 0.975))
    return float(low), float(high)


def summarise(results):
    fixed_method = (
        "fixed_2_1_2"
        if "fixed_2_1_2" in set(results.method)
        else "fixed_1_1_1"
    )
    fixed = results[results.method == fixed_method].set_index("dataset")["f1"]
    direct = results[results.method == "direct_ks_dcase"].set_index("dataset")["f1"]
    rows = []
    for method, group in results.groupby("method", sort=False):
        values = group.set_index("dataset")["f1"]
        deltas = _paired_source_deltas(results, method)
        ci_low, ci_high = _cluster_bootstrap_mean_ci(deltas)
        nonzero = deltas[np.abs(deltas) > 1e-12]
        if nonzero.size:
            wins = int(np.sum(nonzero > 0))
            sign_p = float(
                binomtest(wins, int(nonzero.size), 0.5, alternative="greater").pvalue
            )
            try:
                wilcoxon_p = float(
                    wilcoxon(deltas, alternative="greater", method="auto").pvalue
                )
            except ValueError:
                wilcoxon_p = math.nan
        else:
            wins, sign_p, wilcoxon_p = 0, math.nan, math.nan
        source_macro = (
            group.groupby("source", as_index=False)["f1"].mean()["f1"].mean()
        )
        rows.append(
            {
                "method": method,
                "dataset_macro_f1": float(values.mean()),
                "source_macro_f1": float(source_macro),
                "wins_vs_fixed": int((values > fixed).sum()),
                "wins_vs_igcl": int(
                    sum(values[name] > IGCL_F1[name] for name in values.index)
                ),
                "wins_vs_direct_ks": int((values > direct).sum()),
                "mean_delta_vs_fixed": float((values - fixed).mean()),
                "min_delta_vs_fixed": float((values - fixed).min()),
                "mean_delta_vs_direct_ks": float((values - direct).mean()),
                "min_delta_vs_direct_ks": float((values - direct).min()),
                "source_mean_delta_vs_direct_ks": float(np.mean(deltas))
                if len(deltas)
                else math.nan,
                "source_bootstrap_95ci_low": ci_low,
                "source_bootstrap_95ci_high": ci_high,
                "source_sign_test_p_one_sided": sign_p,
                "source_wilcoxon_p_one_sided": wilcoxon_p,
                "n_independent_sources": int(len(deltas)),
            }
        )
    return pd.DataFrame(rows).sort_values(
        "dataset_macro_f1", ascending=False, ignore_index=True
    )


def make_main_table(results):
    """Compact seven-row table for the paper and user-facing inspection."""
    primary_method = (
        "full_confidence_router"
        if "full_confidence_router" in set(results.method)
        else "relative_joint_margin"
    )
    fixed_method = (
        "fixed_2_1_2"
        if "fixed_2_1_2" in set(results.method)
        else "fixed_1_1_1"
    )
    full = results[results.method == primary_method].copy()
    full = full.set_index("dataset")
    fixed = results[results.method == fixed_method].set_index("dataset")
    direct = results[results.method == "direct_ks_dcase"].set_index("dataset")
    table = pd.DataFrame(index=full.index)
    table["regime"] = full["regime"]
    for name in ("weight_base", "weight_den", "weight_tsfm"):
        table[name] = full[name]
    table["precision"] = full["p"]
    table["recall"] = full["r"]
    table["f1"] = full["f1"]
    table["f1_std"] = full["f1_std"]
    table["fixed_reference_f1"] = fixed["f1"]
    table["direct_ks_dcase_f1"] = direct["f1"]
    table["igcl_f1"] = full.index.map(IGCL_F1)
    table["delta_vs_fixed"] = table["f1"] - table["fixed_reference_f1"]
    table["delta_vs_direct_ks"] = table["f1"] - table["direct_ks_dcase_f1"]
    table["delta_vs_igcl"] = table["f1"] - table["igcl_f1"]
    table["route_confidence"] = full["route_confidence"]
    table["evidence_agreement"] = full["evidence_agreement"]
    order = [dataset for dataset in DATASETS if dataset in table.index]
    return table.loc[order].reset_index()


def _write_frozen_plan(plan, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    plan.to_csv(path, index=False, encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix(path.suffix + ".sha256").write_text(
        f"{digest}  {path.name}\n", encoding="ascii"
    )
    print(f"frozen label-free weight plan: {path} ({digest[:12]}...)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", default=list(DATASETS))
    parser.add_argument("--methods", nargs="*", default=list(METHODS))
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument(
        "--weights-output",
        type=Path,
        default=ROOT / "results" / "shift_router_weights.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "shift_router_ablation_results.csv",
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=ROOT / "results" / "shift_router_ablation_summary.csv",
    )
    parser.add_argument(
        "--main-output",
        type=Path,
        default=ROOT / "results" / "shift_router_main_table.csv",
    )
    args = parser.parse_args()
    unknown_datasets = sorted(set(args.datasets) - set(DATASETS))
    unknown_methods = sorted(set(args.methods) - set(METHODS))
    if unknown_datasets:
        parser.error(f"unknown datasets: {', '.join(unknown_datasets)}")
    if unknown_methods:
        parser.error(f"unknown methods: {', '.join(unknown_methods)}")
    if args.jobs < 1:
        parser.error("--jobs must be positive")

    plan = build_weight_plan(ROOT, args.datasets, args.methods)
    _write_frozen_plan(plan, args.weights_output)
    results = evaluate_weight_plan(plan, jobs=args.jobs)
    results["fixed_2_1_2_f1"] = results["dataset"].map(
        results[results.method == "fixed_2_1_2"].set_index("dataset")["f1"]
    )
    results["igcl_f1"] = results["dataset"].map(IGCL_F1)
    results["delta_vs_fixed"] = results["f1"] - results["fixed_2_1_2_f1"]
    results["delta_vs_igcl"] = results["f1"] - results["igcl_f1"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False, encoding="utf-8")
    summary = summarise(results)
    summary.to_csv(args.summary_output, index=False, encoding="utf-8")
    main_table = make_main_table(results)
    main_table.to_csv(args.main_output, index=False, encoding="utf-8")
    print(f"saved {args.output}", flush=True)
    print(f"saved {args.summary_output}", flush=True)
    print(f"saved {args.main_output}", flush=True)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
