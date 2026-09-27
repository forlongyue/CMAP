# -*- coding: utf-8 -*-
"""Phase A: decompose the anomaly score into its two components and report the
ROC-AUC of each, per dataset, by LOADING the saved seed0 checkpoints (no retrain).

score = dev_term + tf_score_weight * tf_term
  dev_term = mean_t( sum_nodes (pred_future - pred_normal_reference)^2 )
  tf_term  = tf_gap = 1 - cos(time_repr, freq_repr)

AUC < 0.5 for a component => that component is INVERTED (ranks anomalies low).
We validate the reconstruction by checking the COMBINED AUC against the values
already in the summary CSVs (GECCO ~0.544, SWAT ~0.817).
"""
import types
from pathlib import Path

import numpy as np
import torch
from sklearn import preprocessing
from sklearn.covariance import EmpiricalCovariance
from sklearn.metrics import roc_auc_score

import cmap.models.main as M
from cmap.data.data_provider import dataset2path, read_dataset, get_loader

BASE_DIR = Path(__file__).resolve().parents[2]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Make module globals that gwnet/compute paths rely on.
M.device = DEVICE
M.args = types.SimpleNamespace(device=str(DEVICE))

# Register the datasets main.py adds at runtime.
for name in ("PSM", "SWAN", "GECCO"):
    dataset2path[name] = {
        "train": BASE_DIR / "utils" / "datasets" / "train" / name,
        "test": BASE_DIR / "utils" / "datasets" / "test" / name,
        "test_label": BASE_DIR / "utils" / "datasets" / "test_label" / name,
    }

# dataset -> (h_dim, rolling_size, checkpoint filename)
RUNS = {
    "GECCO": (8, 32, "GWN_hdim_8_rollingsize_32_GECCO_pid=gecco_main_seed0_0605223214.pt"),
    "SWAT":  (8, 32, "GWN_hdim_8_rollingsize_32_swat_pid=swat_main_seed0_0605234926.pt"),
    "PSM":   (8, 64, "GWN_hdim_8_rollingsize_64_PSM_pid=psm_main_seed0_0606213605.pt"),
    "SMAP":  (4, 32, "GWN_hdim_4_rollingsize_32_SMAP_pid=smap_main_seed0_0606234521.pt"),
    "MSL":   (8, 32, "GWN_hdim_8_rollingsize_32_MSL_pid=msl_main_seed0_0607011608.pt"),
    "SWAN":  (4, 32, "GWN_hdim_4_rollingsize_32_SWAN_pid=swan_main_seed0_0607015925.pt"),
}

OUT_DIM = 4
TF_SCORE_WEIGHT = 0.3


def make_config(dataset, h_dim, rolling_size, num_nodes):
    return types.SimpleNamespace(
        dataset=dataset, in_dim=1, h_dim=h_dim, out_dim=OUT_DIM, rolling_size=rolling_size,
        num_nodes=num_nodes, gcn_bool=True, addaptadj=True, dropout=0.2,
        continue_training=False, robustness=False, pid="diag", epochs=20, display_epoch=1,
        lr=5e-5, weight_decay=1e-4, milestone_epochs=20, batch_size=256, gamma=0.95,
        early_stopping=True, preprocessing=True, use_overlapping=True,
        dual_loss_weight=0.5, freq_loss_weight=0.2, recon_loss_weight=0.5, freq_keep_ratio=0.35,
        tf_cl_weight=0.1, tf_ctx_weight=0.2, tf_score_weight=TF_SCORE_WEIGHT,
        tf_hidden_dim=32, tf_num_layers=1, tf_num_heads=4,
        igcl_margin=0.5, igcl_contrast_weight=0.0, igcl_reg_weight=0.0, redf_aux_weight=0.0,
        use_density=True, use_correlation=False,
        save_model=False, load_model=False,
    )


def graph_init_from_train(train_data):
    sc = preprocessing.StandardScaler()
    sc.fit(train_data[:-1])
    g = sc.transform(train_data[:-1], copy=True)
    cov = EmpiricalCovariance(store_precision=True, assume_centered=True).fit(g)
    adj = np.abs(cov.precision_)
    d = np.array(adj.sum(1))
    d_inv = np.power(d, -0.5).flatten()
    d_inv[np.isinf(d_inv)] = 0.0
    D = np.diag(d_inv)
    return D.dot(adj).dot(D).astype("float32")


def auc_dir(y_bin, score):
    """ROC-AUC with anomaly as positive; returns nan if single-class."""
    if np.unique(y_bin).size < 2:
        return float("nan")
    return float(roc_auc_score(y_bin, score))


def diagnose(dataset, h_dim, rolling_size, ckpt):
    paths = dataset2path[dataset]
    train_file = next(Path(paths["train"]).iterdir())
    test_file = Path(paths["test"]) / train_file.name
    label_file = Path(paths["test_label"]) / train_file.name

    import logging
    logger = logging.getLogger("diag")

    train_data, abn_data, abn_label = read_dataset(
        train_file, test_file, label_file, normalize=True, file_logger=logger,
        negative_sample=False, ratio=0.05, predicted=False, pre_window=OUT_DIM,
    )
    train_data = np.nan_to_num(train_data)
    abn_data = np.nan_to_num(abn_data)

    num_nodes = train_data.shape[1]
    cfg = make_config(dataset, h_dim, rolling_size, num_nodes)
    graph_init = graph_init_from_train(train_data)

    test_inputs, _, test_labels = M.build_future_windows(abn_data, abn_label, rolling_size, OUT_DIM)

    model = M.gwnet(file_name=str(train_file), config=cfg, graph_init=graph_init).to(DEVICE)
    state = torch.load(BASE_DIR / "save_model" / dataset / ckpt, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    loader = get_loader(input=test_inputs, label=test_labels, batch_size=256, from_numpy=True, shuffle=False, drop_last=False)
    dev_all, tf_all, lab_all = [], [], []
    with torch.no_grad():
        for bx, by in loader:
            bx = bx.to(DEVICE)
            pred = model.forward(bx)
            pred_norm = model.forward(model.build_normal_reference(bx))
            point = torch.sum((pred - pred_norm) ** 2, dim=2)
            dev = torch.mean(point, dim=1)
            tf = model.inference_time_frequency_gap(bx)
            dev_all.append(dev.cpu().numpy())
            tf_all.append(tf.cpu().numpy())
            lab_all.append(by.numpy())

    dev = np.nan_to_num(np.concatenate(dev_all).reshape(-1))
    tf = np.nan_to_num(np.concatenate(tf_all).reshape(-1))
    lab = np.concatenate(lab_all).reshape(-1)
    y_bin = (lab == -1).astype(np.int32)
    combined = dev + TF_SCORE_WEIGHT * tf

    return {
        "dataset": dataset,
        "auc_dev": auc_dir(y_bin, dev),
        "auc_tf": auc_dir(y_bin, tf),
        "auc_combined": auc_dir(y_bin, combined),
        "true_ratio": float(np.mean(y_bin)),
    }


def main():
    print(f"\nDevice: {DEVICE}\n")
    print(f"{'Dataset':<8} {'AUC_dev':>9} {'AUC_tf':>9} {'AUC_comb':>9} {'true%':>7}   verdict")
    print("-" * 70)
    for ds, (h, rs, ckpt) in RUNS.items():
        try:
            r = diagnose(ds, h, rs, ckpt)
        except Exception as e:
            print(f"{ds:<8} ERROR: {e}")
            continue
        # verdict on the dev term (the main forecasting-deviation score)
        if np.isnan(r["auc_dev"]):
            v = "single-class"
        elif r["auc_dev"] < 0.5 and r["auc_tf"] < 0.5:
            v = "BOTH inverted"
        elif r["auc_dev"] < 0.5:
            v = "dev INVERTED"
        elif r["auc_tf"] < 0.5:
            v = "tf inverted (drop tf?)"
        else:
            v = "both ok"
        print(f"{r['dataset']:<8} {r['auc_dev']:>9.4f} {r['auc_tf']:>9.4f} "
              f"{r['auc_combined']:>9.4f} {100*r['true_ratio']:>6.2f}%   {v}")
    print("\nValidation: AUC_comb for GECCO should be ~0.544, SWAT ~0.817 (matches summary CSVs).")


if __name__ == "__main__":
    main()
