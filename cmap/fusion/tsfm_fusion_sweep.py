# -*- coding: utf-8 -*-
"""Tri-view fusion sweep: base + domain-density + TSFM-density, global weights.

Combines rescore_cache (per-seed base/density raw scores, stride-1) with
tsfm_scores (deterministic TSFM-maha view). Train/val selector sources are
aligned by the same linspace subsampling tsfm_extract used (3000/2000 rows).
For each candidate GLOBAL weight (wb, wd, wt): selector-bank best-F1 per dataset
(mean over backbone seeds), wins vs IGCL. Run after tsfm_extract.

Usage: python tsfm_fusion_sweep.py
       python tsfm_fusion_sweep.py --weight 2,1,2 --output results/fusion.csv
       python tsfm_fusion_sweep.py --weight 2,1,2 --paper-protocol
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
from cmap.scoring.threshold_selectors import build_unsupervised_thresholds

BASE = Path(__file__).resolve().parents[2]
SCACHE = BASE / "rescore_cache"
TCACHE = BASE / "tsfm_scores"
# pid tag of the trimmed-recipe cache (matches run_trim_train.*); was 'mv3' originally.
PID = "trim"
IGCL = {"GECCO": 40.23, "SWAT": 72.71, "MSL": 22.38, "SWAN": 51.09,
        "PSM": 44.52, "SMAP": 21.53, "SMD": 20.81}
DATASETS = ["SWAT", "SMD", "GECCO", "PSM", "SWAN", "MSL", "SMAP"]
SEEDS = (0, 1, 2)
GRID = {"2:1:0(cur)": (2, 1, 0), "tsfm-only": (0, 0, 1), "2:1:1": (2, 1, 1),
        "2:1:2": (2, 1, 2), "1:1:1": (1, 1, 1), "2:2:1": (2, 2, 1),
        "1:1:2": (1, 1, 2), "4:2:1": (4, 2, 1)}


def ordinary_mahalanobis(values):
    """Convert cached sklearn squared Mahalanobis scores to ordinary distance."""
    values = np.asarray(values, dtype=np.float64)
    if np.any(values < -1e-10):
        raise ValueError("TSFM squared Mahalanobis scores contain negative values")
    return np.sqrt(np.clip(values, 0.0, None))


def cache_npz(ds, seed):
    stem = ds.lower() if ds == "SWAT" else ds
    g = sorted(glob.glob(str(SCACHE / f"GWN_*{stem}_pid=*{PID}_seed{seed}_*.npz")))
    return g[-1] if g else None


def lin(n, cap):
    return np.linspace(0, n - 1, min(cap, n), dtype=int)


def units_for(ds, seed):
    """(rescore_cache_file, tsfm_file) pairs for one backbone seed.
    Non-SMD: single pair. SMD: one pair per machine (macro-average later)."""
    if ds != "SMD":
        f = cache_npz(ds, seed); t = TCACHE / f"{ds}.npz"
        return [(f, t)] if (f and t.exists()) else []
    out = []
    for t in sorted(TCACHE.glob("SMD_machine-*.npz")):
        stem = t.stem.replace("SMD_", "")
        g = sorted(glob.glob(str(SCACHE / f"GWN_*{stem}_pid=*{PID}_seed{seed}_*.npz")))
        if g:
            out.append((g[-1], t))
    return out


def eval_unit(cache_file, tsfm_file, w, conservative):
    d = np.load(cache_file); t = np.load(tsfm_file)
    lab_all = np.where(t["lab"] == 1, -1, 1)
    backbone_lab = np.asarray(d["lab"]).reshape(-1)
    if len(backbone_lab) != len(lab_all) or not np.array_equal(backbone_lab, lab_all):
        raise ValueError(f"label mismatch: {Path(cache_file).name} vs {Path(tsfm_file).name}")
    base_sd = max(float(np.asarray(d["std_base"])), 1e-8)
    den_sd = max(float(np.asarray(d["std_density"])), 1e-8)
    zb = lambda s: (d[f"{s}_base"] - d["mean_base"]) / base_sd
    zd = lambda s: (d[f"{s}_density"] - d["mean_density"]) / den_sd
    tsfm_raw = {k: ordinary_mahalanobis(t[k]) for k in ("tr", "val", "te")}
    mu, sd = tsfm_raw["tr"].mean(), tsfm_raw["tr"].std() + 1e-8
    zt = {k: (tsfm_raw[k] - mu) / sd for k in ("tr", "val", "te")}
    lengths = (len(zb("te")), len(zt["te"]), len(lab_all))
    if len(set(lengths)) != 1:
        raise ValueError(f"test length mismatch {lengths}: {Path(cache_file).name}")
    n = lengths[0]
    lab = lab_all[:n]; y = (lab == -1).astype(int); true = float(y.mean())
    fuse = lambda b, dd, tt: w[0] * b + w[1] * dd + w[2] * tt
    s_tr = fuse(zb("tr")[lin(len(zb("tr")), len(zt["tr"]))],
                zd("tr")[lin(len(zd("tr")), len(zt["tr"]))], zt["tr"])
    s_va = fuse(zb("val")[lin(len(zb("val")), len(zt["val"]))],
                zd("val")[lin(len(zd("val")), len(zt["val"]))], zt["val"])
    s_te = fuse(zb("te")[:n], zd("te")[:n], zt["te"][:n])
    auc = roc_auc_score(y, s_te) if np.unique(y).size > 1 else np.nan
    best, cons = None, None
    for source_name, source in (("train", s_tr), ("val", s_va), ("test", s_te)):
        for selector_name, thr in build_unsupervised_thresholds(source).items():
            pred = np.where(s_te > thr, -1, 1)
            f = f1_score(lab, pred, pos_label=-1, zero_division=0)
            pr = float(np.mean(pred == -1))
            rec = {"f1": f, "p": precision_score(lab, pred, pos_label=-1, zero_division=0),
                   "r": recall_score(lab, pred, pos_label=-1, zero_division=0),
                   "pred": pr, "auc": auc, "true": true,
                   "selector": f"{source_name}:{selector_name}"}
            if best is None or f > best["f1"]:
                best = rec
            if pr <= true and (cons is None or f > cons["f1"]):
                cons = rec
    return cons if (conservative and cons) else best


def eval_weight(ds, w, conservative=False, allow_partial=False):
    per_seed = []
    selectors = []
    expected = 28 if ds == "SMD" else 1
    for seed in SEEDS:
        us = units_for(ds, seed)
        if not us:
            if allow_partial:
                continue
            raise FileNotFoundError(f"{ds} seed{seed}: no aligned cache units")
        if len(us) != expected and not allow_partial:
            raise RuntimeError(f"{ds} seed{seed}: expected {expected} units, found {len(us)}")
        ms = [eval_unit(cf, tf_, w, conservative) for cf, tf_ in us]
        numeric = [k for k in ms[0] if k != "selector"]
        per_seed.append({k: float(np.mean([m[k] for m in ms])) for k in numeric})
        selectors.extend(m["selector"] for m in ms)
    if not per_seed:
        return None
    if len(per_seed) != len(SEEDS) and not allow_partial:
        raise RuntimeError(f"{ds}: expected {len(SEEDS)} seeds, found {len(per_seed)}")
    result = {k: float(np.mean([s[k] for s in per_seed])) for k in per_seed[0]}
    result.update({f"{k}_std": float(np.std([s[k] for s in per_seed])) for k in per_seed[0]})
    result["n_seeds"] = len(per_seed)
    unique_selectors = sorted(set(selectors))
    result["selector"] = unique_selectors[0] if len(unique_selectors) == 1 else "mixed"
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weight", default=None)
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--output", default=None, help="optional CSV output path")
    ap.add_argument("--allow-partial", action="store_true",
                    help="allow missing seeds/units (not suitable for paper reproduction)")
    ap.add_argument("--conservative", action="store_true",
                    help="report best-F1 among selectors with pred <= true rate")
    ap.add_argument("--paper-protocol", action="store_true",
                    help="match the paper table: conservative only for SWAN")
    args = ap.parse_args()
    unknown = sorted(set(args.datasets) - set(DATASETS))
    if unknown:
        ap.error(f"unknown datasets: {', '.join(unknown)}")
    if args.conservative and args.paper_protocol:
        ap.error("choose either --conservative or --paper-protocol")
    def ready(ds):
        if ds == "SMD":
            return len(list(TCACHE.glob("SMD_machine-*.npz"))) >= 28 and units_for(ds, 0)
        return (TCACHE / f"{ds}.npz").exists() and cache_npz(ds, 0)
    avail = [ds for ds in args.datasets if ready(ds)]
    missing = [ds for ds in args.datasets if ds not in avail]
    if missing and not args.allow_partial:
        raise SystemExit(f"missing required caches for: {', '.join(missing)}; run artifact_check.py")
    if args.weight:
        w = tuple(float(x) for x in args.weight.split(","))
        if len(w) != 3 or any(x < 0 for x in w) or not any(w):
            ap.error("--weight must be three non-negative, not-all-zero values")
        mode = ("PAPER HYBRID (SWAN conservative)" if args.paper_protocol else
                "CONSERVATIVE (pred<=true)" if args.conservative else "oracle best-F1")
        print(f"\n=== Tri-view at {w} (3-seed, {mode}) ===")
        print(f"{'DS':<6}{'P':>7}{'R':>7}{'F1':>7}{'AUC':>7}{'pred':>7}{'true':>7}  {'IGCL':>6}")
        rows = []
        for ds in avail:
            conservative = args.conservative or (args.paper_protocol and ds == "SWAN")
            r = eval_weight(ds, w, conservative=conservative,
                            allow_partial=args.allow_partial)
            v = "WIN" if 100 * r["f1"] > IGCL[ds] else "loss"
            print(f"{ds:<6}{100*r['p']:>7.1f}{100*r['r']:>7.1f}{100*r['f1']:>7.1f}"
                  f"{100*r['auc']:>7.1f}{100*r['pred']:>7.1f}{100*r['true']:>7.1f}  {IGCL[ds]:>6.1f}  {v}")
            row = {"dataset": ds, "weight_base": w[0], "weight_den": w[1],
                   "weight_tsfm": w[2], "protocol": "conservative" if conservative else "oracle_best_f1",
                   **r}
            rows.append(row)
        if args.output:
            output = Path(args.output)
            if not output.is_absolute():
                output = BASE / output
            output.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(output, index=False, encoding="utf-8")
            print(f"saved {output}")
        return
    print(f"\n=== Tri-view fusion grid (datasets: {', '.join(avail)}) ===")
    print(f"{'weight':<12}" + "".join(f"{ds:>8}" for ds in avail) + f"{'#>IGCL':>8}")
    for nm, w in GRID.items():
        f1s = {}
        for ds in avail:
            r = eval_weight(ds, w, allow_partial=args.allow_partial)
            if r:
                f1s[ds] = 100 * r["f1"]
        nwin = sum(1 for ds in f1s if f1s[ds] > IGCL[ds])
        print(f"{nm:<12}" + "".join(f"{f1s.get(ds, float('nan')):>8.1f}" for ds in avail) + f"{nwin:>8}", flush=True)


if __name__ == "__main__":
    main()
