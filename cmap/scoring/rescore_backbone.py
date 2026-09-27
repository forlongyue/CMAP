# -*- coding: utf-8 -*-
"""Extract BASE/DEN score caches from the saved paper-recipe checkpoints.

The script also prints legacy backbone-only diagnostics (BASE, DEN, CORR and
2:1:1); those diagnostics are not the paper's final score.  The paper result is
produced afterwards by ``tsfm_fusion_sweep.py --weight 2,1,2``.

Methodology is identical to aggregate_results.py so numbers are comparable:
  * per run, build the unsupervised threshold-selector bank on the train/val/test
    fused-score distributions, evaluate every selector, take the BEST-F1 row;
  * SMD is averaged over its 28 machine subsets within a seed, then over seeds;
  * report mean +/- std over seeds of P/R/F1/AUC/pred-ratio.

For each (dataset, combo) we also record the best-F1 selector NAME and, for the
fusion combo, dump the full seed-averaged per-selector table so a non-degenerate
(conservative) operating point can be chosen by hand (e.g. SWAN).

Usage:
  python rescore_backbone.py
  python rescore_backbone.py --datasets GECCO --seeds 0
"""
import argparse
import glob
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import cmap.models.main as M
from cmap.data.data_provider import read_dataset, get_loader
from cmap.scoring.threshold_selectors import build_unsupervised_thresholds
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
import cmap.scoring.diagnose_score_components as D

BASE = Path(__file__).resolve().parents[2]
# pid tag of the trimmed-recipe models (matches run_trim_train.*); was 'mv3' for the
# original IGCL+REDF models. Stored model name = GWN_..._pid=<ds>_<PID>_seed<seed>_<ts>.pt
PID = "trim"
DEVICE = D.DEVICE
OUT_DIM = D.OUT_DIM
IGCL = {"GECCO": 40.23, "SWAT": 72.71, "MSL": 22.38, "SWAN": 51.09,
        "PSM": 44.52, "SMAP": 21.53, "SMD": 20.81}
CFG = {"GECCO": (8, 32), "SWAN": (4, 32), "MSL": (8, 32), "SMAP": (4, 32),
       "PSM": (8, 32), "SWAT": (8, 32), "SMD": (4, 32)}

# combo name -> (w_base, w_density, w_corr); fusion is the chosen global weight.
COMBOS = {"base": (1, 0, 0), "density": (0, 1, 0), "corr": (0, 0, 1),
          "fusion": (2, 1, 1)}
NAMES = ["base", "density", "correlation"]
METRICS = ["precision", "recall", "f1", "roc_auc", "pred_anomaly_ratio", "true_anomaly_ratio"]
CACHE = BASE / "rescore_cache"   # raw per-view scores cached here -> offline weight sweep


def model_for(ds, stem, seed):
    # match the stem exactly via the '_pid=' delimiter so 'machine-3-1' does NOT
    # also glob 'machine-3-10'/'machine-3-11' (silent wrong-model bug for SMD).
    g = sorted(glob.glob(str(BASE / "save_model" / ds / f"GWN_*{stem}_pid=*{PID}_seed{seed}_*.pt")))
    return g[-1] if g else None


def _selector_rows(tr, val, te, lab):
    """All unsupervised selectors over the 3 score sources -> list of metric dicts."""
    y = (lab == -1).astype(int)
    true_ratio = float(np.mean(y))
    auc = roc_auc_score(y, te) if np.unique(y).size > 1 else float("nan")
    rows = []
    for src_name, src in (("TrainScore", tr), ("ValScore", val), ("TestScore", te)):
        for sel, thr in build_unsupervised_thresholds(src).items():
            pred = np.where(te > thr, -1, 1)
            rows.append({
                "method": f"{src_name}_{sel}",
                "threshold": float(thr),
                "pred_anomaly_ratio": float(np.mean(pred == -1)),
                "true_anomaly_ratio": true_ratio,
                "precision": precision_score(lab, pred, pos_label=-1, zero_division=0),
                "recall": recall_score(lab, pred, pos_label=-1, zero_division=0),
                "f1": f1_score(lab, pred, pos_label=-1, zero_division=0),
                "roc_auc": auc,
            })
    return rows


def eval_one(train_file, test_file, label_file, h, rs, ckpt):
    """Return {combo: best_f1_metric_dict} and {combo: full_selector_DataFrame}."""
    train_data, abn, abn_lab = read_dataset(
        train_file, test_file, label_file, normalize=True, file_logger=logging.getLogger("c"),
        negative_sample=False, ratio=0.05, predicted=False, pre_window=OUT_DIM)
    train_data = np.nan_to_num(train_data); abn = np.nan_to_num(abn)
    cfg = D.make_config("X", h, rs, train_data.shape[1])
    gi = D.graph_init_from_train(train_data)
    tr_in, tr_tg, _ = M.build_future_windows(train_data, None, rs, OUT_DIM)
    te_in, _, te_lab = M.build_future_windows(abn, abn_lab, rs, OUT_DIM)
    rtr_x, rtr_y, rval_x, rval_y = M.build_validation_split(tr_in, tr_tg)
    model = M.gwnet(file_name=str(train_file), config=cfg, graph_init=gi).to(DEVICE)
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True)); model.eval()
    with torch.no_grad():
        model.fit_mv_references(get_loader(input=rtr_x, label=rtr_y, batch_size=256, from_numpy=True))
        raw_tr, _ = model._branch_raw_scores(get_loader(input=rtr_x, label=rtr_y, batch_size=256, from_numpy=True), collect_labels=False)
        raw_val, _ = model._branch_raw_scores(get_loader(input=rval_x, label=rval_y, batch_size=256, from_numpy=True), collect_labels=False)
        raw_te, lab = model._branch_raw_scores(get_loader(input=te_in, label=te_lab, batch_size=256, from_numpy=True), collect_labels=True)
    stats = {k: (model._branch_mean[k], model._branch_std[k]) for k in raw_te}
    lab = lab.reshape(-1)

    # cache raw per-view scores + standardization stats -> offline weight sweep
    CACHE.mkdir(exist_ok=True)
    cache_blob = {"lab": lab}
    for b in raw_te:
        cache_blob[f"tr_{b}"] = raw_tr[b]; cache_blob[f"val_{b}"] = raw_val[b]
        cache_blob[f"te_{b}"] = raw_te[b]
        cache_blob[f"mean_{b}"] = np.asarray(stats[b][0]); cache_blob[f"std_{b}"] = np.asarray(stats[b][1])
    np.savez_compressed(CACHE / f"{Path(ckpt).stem}.npz", **cache_blob)

    def combine(raw, w):
        wmap = dict(zip(NAMES, w)); out = None
        for k, arr in raw.items():
            mu, sd = stats[k]; term = wmap.get(k, 0.0) * (arr - mu) / sd
            out = term if out is None else out + term
        return out

    best, full = {}, {}
    for nm, w in COMBOS.items():
        df = pd.DataFrame(_selector_rows(combine(raw_tr, w), combine(raw_val, w),
                                         combine(raw_te, w), lab))
        df = df.sort_values(by=["f1", "precision", "recall"], ascending=False).reset_index(drop=True)
        best[nm] = {c: float(df.iloc[0][c]) for c in METRICS}
        best[nm]["method"] = str(df.iloc[0]["method"])
        full[nm] = df
    # free GPU memory: SMD loads 84 models in a row -> avoid OOM accumulation
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return best, full


def eval_dataset(ds, seeds, allow_partial=False):
    h, rs = CFG[ds]
    p = D.dataset2path[ds]
    stem = ds.lower() if ds == "SWAT" else ds
    per_seed = {nm: [] for nm in COMBOS}        # list (over seeds) of metric dicts
    swan_fusion_tables = []                       # seed-level full fusion tables (for inspection)
    for seed in seeds:
        if ds == "SMD":
            acc = {nm: [] for nm in COMBOS}
            for tf in sorted(Path(p["train"]).iterdir()):
                ck = model_for(ds, tf.stem, seed)
                if not ck:
                    if allow_partial:
                        continue
                    raise FileNotFoundError(f"{ds} {tf.stem} seed{seed}: checkpoint missing")
                b, _ = eval_one(tf, Path(p["test"]) / tf.name, Path(p["test_label"]) / tf.name, h, rs, ck)
                for nm in COMBOS:
                    acc[nm].append(b[nm])
            if acc["base"]:
                for nm in COMBOS:
                    per_seed[nm].append({c: float(np.mean([d[c] for d in acc[nm]])) for c in METRICS})
        else:
            ck = model_for(ds, stem, seed) or model_for(ds, ds, seed)
            if not ck:
                if allow_partial:
                    continue
                raise FileNotFoundError(f"{ds} seed{seed}: checkpoint missing")
            tf = next(Path(p["train"]).iterdir())
            b, full = eval_one(tf, Path(p["test"]) / tf.name, Path(p["test_label"]) / tf.name, h, rs, ck)
            for nm in COMBOS:
                per_seed[nm].append(b[nm])
            swan_fusion_tables.append(full["fusion"])
    return per_seed, swan_fusion_tables


def agg(metric_dicts):
    """mean/std over seeds for one combo."""
    out = {}
    for c in METRICS:
        vals = [d[c] for d in metric_dicts]
        out[f"{c}_mean"], out[f"{c}_std"] = float(np.mean(vals)), float(np.std(vals))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=list(CFG))
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--allow-partial", action="store_true",
                    help="allow missing checkpoints (not suitable for paper reproduction)")
    args = ap.parse_args()

    rows = []
    sel_dir = BASE / "results" / "backbone_selectors"
    sel_dir.mkdir(parents=True, exist_ok=True)
    out_csv = BASE / "results" / "backbone_diagnostics_211.csv"
    for ds in args.datasets:
        try:
            per_seed, full_tables = eval_dataset(ds, args.seeds, args.allow_partial)
        except Exception as e:
            if args.allow_partial:
                print(f"{ds}: ERROR {e}", flush=True)
                continue
            raise
        if not per_seed["base"]:
            if args.allow_partial:
                print(f"{ds}: no models, skipped", flush=True)
                continue
            raise RuntimeError(f"{ds}: no models were scored")
        n = len(per_seed["base"])
        for nm in COMBOS:
            a = agg(per_seed[nm])
            a.update({"dataset": ds, "combo": nm, "n_seeds": n,
                      "best_selector": per_seed[nm][0].get("method", "")})
            rows.append(a)
        # seed-averaged full fusion selector table (by selector name) for inspection
        if full_tables:
            cat = pd.concat(full_tables)
            seedavg = cat.groupby("method", as_index=False)[
                ["pred_anomaly_ratio", "precision", "recall", "f1", "roc_auc"]].mean()
            seedavg = seedavg.sort_values("f1", ascending=False)
            seedavg.to_csv(sel_dir / f"{ds}_fusion_selectors.csv", index=False, encoding="utf-8-sig")
        f = lambda nm, c: 100 * agg(per_seed[nm])[f"{c}_mean"]
        print(f"{ds:<6} IGCL={IGCL[ds]:5.1f} | "
              f"base={f('base','f1'):5.1f} dens={f('density','f1'):5.1f} "
              f"corr={f('corr','f1'):5.1f} | FUSION F1={f('fusion','f1'):5.1f} "
              f"P={f('fusion','precision'):5.1f} R={f('fusion','recall'):5.1f} "
              f"AUC={f('fusion','roc_auc'):5.1f} pred={f('fusion','pred_anomaly_ratio'):5.1f} "
              f"true={f('fusion','true_anomaly_ratio'):5.1f}", flush=True)
        # incremental save so an interruption (e.g. GPU contention) keeps progress
        pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8-sig")

    print(f"\nSaved: {out_csv}\nPer-selector fusion tables: {sel_dir}", flush=True)

    out = pd.DataFrame(rows)
    fus = out[out["combo"] == "fusion"]
    nwin = sum(1 for _, r in fus.iterrows() if 100 * r["f1_mean"] > IGCL[r["dataset"]])
    print(f"\nFUSION (2,1,1) datasets > IGCL by best-F1: {nwin}/{len(fus)}")


if __name__ == "__main__":
    main()
