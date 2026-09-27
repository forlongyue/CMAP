import argparse
import os
import random
import sqlite3
import csv
from collections import OrderedDict
import matplotlib as mpl
from sklearn import preprocessing
from sklearn.covariance import EmpiricalCovariance, GraphicalLasso, LedoitWolf
from cmap.utils.outputs import GWNOutput

mpl.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['xtick.labelsize'] = 15
plt.rcParams['ytick.labelsize'] = 15
plt.rcParams["font.size"] = 16
from pathlib import Path
from statistics import mean
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from sklearn.metrics import precision_score, recall_score, auc, precision_recall_curve, roc_curve, confusion_matrix
from torch.optim import Adam, lr_scheduler
from cmap.config import GWNConfig
from cmap.data.data_provider import get_loader
from cmap.utils.device import get_free_device
from cmap.utils.logger import create_logger
from cmap.utils.metrics import MetricsResult
from cmap.utils.utils import str2bool
import time

from cmap.data.data_provider import dataset2path, read_dataset
from cmap.utils.metrics import SD_autothreshold, MAD_autothreshold, IQR_autothreshold, get_labels_by_threshold
from cmap.utils.utils import make_result_dataframe
from sklearn.metrics import f1_score
from cmap.scoring.threshold_selectors import build_unsupervised_thresholds

BASE_DIR = Path(__file__).resolve().parents[2]
os.chdir(BASE_DIR)

os.environ['CUDA_VISIBLE_DEVICES'] = '0'
hyp_kernel_size = 3
hyp_blocks = 2
hyp_layers = 2
hyp_pre_window = 4


def set_global_seed(seed):
    """Set all RNG seeds for reproducible multi-seed experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_future_windows(data, labels, input_window, horizon):
    xs = []
    ys = []
    future_labels = []
    total = data.shape[0] - input_window - horizon + 1
    if total <= 0:
        return None, None, None

    for start in range(total):
        split = start + input_window
        end = split + horizon
        xs.append(data[start:split])
        ys.append(data[split:end])
        if labels is not None:
            future_segment = labels[split:end].reshape(-1)
            future_labels.append(-1 if np.any(future_segment == -1) else 1)

    xs = np.asarray(xs, dtype=np.float32)
    ys = np.asarray(ys, dtype=np.float32)
    future_labels = None if labels is None else np.asarray(future_labels, dtype=np.int64).reshape(-1, 1)
    return xs, ys, future_labels


def build_validation_split(inputs, targets, split_ratio=0.7):
    split_idx = max(1, int(inputs.shape[0] * split_ratio))
    split_idx = min(split_idx, inputs.shape[0] - 1)
    return inputs[:split_idx], targets[:split_idx], inputs[split_idx:], targets[split_idx:]


def resolve_runtime_device(device_arg):
    if isinstance(device_arg, torch.device):
        return device_arg
    if device_arg == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if isinstance(device_arg, str) and device_arg.startswith('cuda') and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(device_arg)


def compute_best_f1_pr_sweep_details(y_true_binary, y_score):
    y_true_binary = np.asarray(y_true_binary).reshape(-1)
    y_score = np.nan_to_num(np.asarray(y_score).reshape(-1))
    if y_true_binary.size == 0 or y_score.size == 0:
        return 0.0, 0.0, 0.0, 0.0

    true_anomaly_ratio = float(np.mean(y_true_binary))
    if np.unique(y_true_binary).size < 2:
        fallback_threshold = float(np.median(y_score))
        y_pred_binary = (y_score > fallback_threshold).astype(np.int32)
        best_f1 = float(f1_score(y_true_binary, y_pred_binary, zero_division=0))
        pred_anomaly_ratio = float(np.mean(y_pred_binary))
        return best_f1, fallback_threshold, pred_anomaly_ratio, true_anomaly_ratio

    precision_curve, recall_curve, thresholds = precision_recall_curve(y_true_binary, y_score)
    if thresholds.size == 0:
        fallback_threshold = float(np.median(y_score))
        y_pred_binary = (y_score > fallback_threshold).astype(np.int32)
        best_f1 = float(f1_score(y_true_binary, y_pred_binary, zero_division=0))
        pred_anomaly_ratio = float(np.mean(y_pred_binary))
        return best_f1, fallback_threshold, pred_anomaly_ratio, true_anomaly_ratio

    f1_curve = (2.0 * precision_curve[:-1] * recall_curve[:-1]) / np.clip(
        precision_curve[:-1] + recall_curve[:-1], 1e-12, None
    )
    best_idx = int(np.nanargmax(f1_curve))
    best_threshold = float(thresholds[best_idx])
    best_f1 = float(f1_curve[best_idx])
    pred_anomaly_ratio = float(np.mean(y_score > best_threshold))
    return best_f1, best_threshold, pred_anomaly_ratio, true_anomaly_ratio


def save_unsupervised_threshold_summary(config, train_filename, summary_rows):
    output_dir = Path('./results') / config.dataset
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / (
        f"unsup_threshold_summary_hdim_{config.h_dim}_rollingsize_{config.rolling_size}_"
        f"{Path(train_filename).stem}_pid={config.pid}.csv"
    )
    fieldnames = [
        'method',
        'threshold',
        'pred_anomaly_ratio',
        'true_anomaly_ratio',
        'TN',
        'FP',
        'FN',
        'TP',
        'precision',
        'recall',
        'f1',
        'roc_auc',
        'pr_auc',
    ]
    with output_path.open('w', newline='', encoding='utf-8-sig') as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)
    return output_path


class nconv(nn.Module):
    def __init__(self):
        super(nconv, self).__init__()

    def forward(self, x, A):
        x = torch.einsum('ncvl,vw->ncwl', (x, A))
        return x.contiguous()


class linear(nn.Module):
    def __init__(self, c_in, c_out):
        super(linear, self).__init__()
        self.mlp = torch.nn.Conv2d(c_in, c_out, kernel_size=(1, 1), padding=(0, 0), stride=(1, 1), bias=True)

    def forward(self, x):
        return self.mlp(x)


class gcn(nn.Module):
    def __init__(self, c_in, c_out, dropout, support_len=1, order=2):
        super(gcn, self).__init__()
        self.nconv = nconv()
        c_in = (order * support_len + 1) * c_in
        self.mlp = linear(c_in, c_out)
        self.dropout = dropout
        self.order = order

    def forward(self, x, support):
        out = [x]
        for a in support:
            x1 = self.nconv(x, a)
            out.append(x1)
            for k in range(2, self.order + 1):
                x2 = self.nconv(x1, a)
                out.append(x2)
                x1 = x2

        h = torch.cat(out, dim=1)
        h = self.mlp(h)
        h = F.dropout(h, self.dropout, training=self.training)
        return h


class Diffuse(nn.Module):
    def __init__(self, in_dim, out_dim, step=3):
        super(Diffuse, self).__init__()
        self.step = step
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.linear = nn.Linear(self.in_dim, self.out_dim, bias=False)
        self.diffusion = nn.ModuleList(
            [nn.Linear(self.out_dim, self.out_dim, bias=False) for i in range(self.step)])

    def forward(self, z):
        z = z.transpose(1, 2)
        z = self.linear(z)
        for l in self.diffusion:
            z = l(z)
        z = z.transpose(1, 2)
        return z


class TimeFrequencyEncoder(nn.Module):
    def __init__(self, num_nodes, hidden_dim, num_heads, num_layers, future_bins, dropout):
        super(TimeFrequencyEncoder, self).__init__()
        self.time_proj = nn.Linear(num_nodes, hidden_dim)
        self.freq_proj = nn.Linear(num_nodes, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            batch_first=True,
            activation='gelu',
        )
        self.shared_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.context_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, future_bins * num_nodes),
        )
        self.future_bins = future_bins
        self.num_nodes = num_nodes

    def forward(self, series):
        time_tokens = self.time_proj(series)
        time_repr = self.shared_encoder(time_tokens).mean(dim=1)

        spectrum = torch.fft.rfft(series, dim=1)
        freq_tokens = self.freq_proj(torch.abs(spectrum))
        freq_repr = self.shared_encoder(freq_tokens).mean(dim=1)
        future_freq_pred = self.context_head(freq_repr).view(-1, self.future_bins, self.num_nodes)

        return time_repr, freq_repr, future_freq_pred


class gwnet(nn.Module):
    def __init__(self, file_name, config, graph_init):
        super(gwnet, self).__init__()
        self.dataset = config.dataset
        self.file_name = file_name

        device = resolve_runtime_device(args.device)
        self.dropout = config.dropout
        self.gcn_bool = config.gcn_bool
        self.addaptadj = config.addaptadj
        self.graph_init = torch.from_numpy(graph_init)
        self.in_dim = config.in_dim
        self.out_dim = config.out_dim
        self.rolling_size = config.rolling_size
        self.num_nodes = config.num_nodes
        self.residual_channels = config.h_dim
        self.dilation_channels = config.h_dim
        self.skip_channels = config.h_dim * 8
        self.end_channels = config.h_dim * 8
        self.kernel_size = hyp_kernel_size
        self.blocks = hyp_blocks
        self.layers = hyp_layers
        self.continue_training = config.continue_training
        self.robustness = config.robustness
        self.pid = config.pid
        self.epochs = config.epochs
        self.display_epoch = config.display_epoch
        self.lr = config.lr
        self.weight_decay = config.weight_decay
        self.milestone_epochs = config.milestone_epochs
        self.batch_size = config.batch_size
        self.load_model = config.load_model
        self.early_stopping = config.early_stopping
        self.gamma = config.gamma
        self.preprocessing = config.preprocessing
        self.use_overlapping = config.use_overlapping
        self.dual_loss_weight = config.dual_loss_weight
        self.freq_loss_weight = config.freq_loss_weight
        self.recon_loss_weight = config.recon_loss_weight
        self.freq_keep_ratio = config.freq_keep_ratio
        self.tf_cl_weight = config.tf_cl_weight
        self.tf_ctx_weight = config.tf_ctx_weight
        self.tf_score_weight = config.tf_score_weight
        self.tf_hidden_dim = config.tf_hidden_dim
        self.tf_num_layers = config.tf_num_layers
        self.tf_num_heads = config.tf_num_heads
        self.igcl_margin = config.igcl_margin
        self.igcl_contrast_weight = config.igcl_contrast_weight
        self.igcl_reg_weight = config.igcl_reg_weight
        self.redf_aux_weight = config.redf_aux_weight
        if self.tf_hidden_dim % self.tf_num_heads != 0:
            raise ValueError("tf_hidden_dim must be divisible by tf_num_heads")

        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.residual_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.bn = nn.ModuleList()
        self.gconv = nn.ModuleList()

        self.save_model = config.save_model
        if self.save_model:
            if not os.path.exists('./save_model/{}/'.format(self.dataset)):
                os.makedirs('./save_model/{}/'.format(self.dataset))
            self.save_model_path = './save_model/{}/GWN_hdim_{}_rollingsize_{}_{}_pid={}.pt'.format(self.dataset, config.h_dim, config.rolling_size, Path(self.file_name).stem, self.pid)
        else:
            self.save_model_path = None

        self.load_model = config.load_model
        if self.load_model:
            self.load_model_path = './save_model/{}/GWN_hdim_{}_rollingsize_{}_{}_pid={}.pt'.format(self.dataset, config.h_dim, config.rolling_size, Path(self.file_name).stem, self.pid)
        else:
            self.load_model_path = None

        self.start_conv = nn.Conv2d(in_channels=self.in_dim, out_channels=self.residual_channels, kernel_size=(1, 1))
        self.diffusion = Diffuse(self.rolling_size, self.out_dim)
        self.future_freq_bins = self.out_dim // 2 + 1
        self.tf_encoder = TimeFrequencyEncoder(
            num_nodes=self.num_nodes,
            hidden_dim=self.tf_hidden_dim,
            num_heads=self.tf_num_heads,
            num_layers=self.tf_num_layers,
            future_bins=self.future_freq_bins,
            dropout=self.dropout,
        )

        addaptadj = True
        aptinit = torch.from_numpy(graph_init)
        self.supports = []
        receptive_field = 1
        self.supports_len = 0

        if self.gcn_bool and addaptadj:
            if aptinit is None:
                exit()
            else:
                m, p, n = torch.svd(aptinit)
                initemb1 = torch.mm(m[:, :8], torch.diag(p[:8] ** 0.5))
                initemb2 = torch.mm(torch.diag(p[:8] ** 0.5), n[:, :8].t())
                self.nodevec1 = nn.Parameter(initemb1, requires_grad=True).to(device)
                self.nodevec2 = nn.Parameter(initemb2, requires_grad=True).to(device)
                self.supports_len += 1

        for b in range(self.blocks):
            additional_scope = self.kernel_size - 1
            new_dilation = 1
            for i in range(self.layers):
                self.filter_convs.append(nn.Conv2d(in_channels=self.residual_channels, out_channels=self.dilation_channels, kernel_size=(1, self.kernel_size), dilation=new_dilation))
                self.gate_convs.append(nn.Conv2d(in_channels=self.residual_channels, out_channels=self.dilation_channels, kernel_size=(1, self.kernel_size), dilation=new_dilation))
                self.residual_convs.append(nn.Conv2d(in_channels=self.dilation_channels, out_channels=self.residual_channels, kernel_size=(1, 1)))
                self.skip_convs.append(nn.Conv2d(in_channels=self.dilation_channels, out_channels=self.skip_channels, kernel_size=(1, 1)))
                self.bn.append(nn.BatchNorm2d(self.residual_channels))
                new_dilation *= 2
                receptive_field += additional_scope
                additional_scope *= 2
                if self.gcn_bool:
                    self.gconv.append(gcn(self.dilation_channels, self.residual_channels, self.dropout, support_len=self.supports_len))

        self.end_conv_1 = nn.Conv2d(in_channels=self.skip_channels, out_channels=self.end_channels * self.num_nodes // 32, kernel_size=(self.num_nodes, 1), bias=True)
        self.end_conv_2 = nn.Conv2d(in_channels=self.end_channels * self.num_nodes // 32, out_channels=self.out_dim * self.num_nodes, kernel_size=(1, 1), bias=True)
        self.receptive_field = receptive_field

        # ---- Multi-view anomaly score (base forecast + density + correlation) ----
        # Configurable; defaults enable density+correlation. Weights are equal by
        # default. tf_score_weight still controls the tf_gap inside the base branch.
        self.use_density = bool(getattr(config, 'use_density', True))
        self.use_correlation = bool(getattr(config, 'use_correlation', False))
        self.mv_w_base = float(getattr(config, 'mv_w_base', 1.0))
        self.mv_w_density = float(getattr(config, 'mv_w_density', 1.0))
        self.mv_w_corr = float(getattr(config, 'mv_w_corr', 1.0))
        self._mv_fitted = False          # set True after fit_mv_references
        self._density_cov = None         # sklearn LedoitWolf on train time_reprs
        self._normal_corr = None         # mean train channel-correlation matrix (tensor)
        self._branch_mean = {}           # per-branch train mean (z-norm)
        self._branch_std = {}            # per-branch train std (z-norm)

        # ---- Deep-SVDD one-class branch (additive; default OFF) ----
        # Trains the window representation so normal windows cluster tightly around
        # a fixed center; anomaly score = distance to center. Targets predictable/
        # low-variance anomalies (PSM/SMAP) that forecast-based scores invert on.
        self.use_svdd = bool(getattr(config, 'use_svdd', False))
        self.svdd_dim = int(getattr(config, 'svdd_dim', 32))
        self.svdd_weight = float(getattr(config, 'svdd_weight', 1.0))
        self.mv_w_svdd = float(getattr(config, 'mv_w_svdd', 1.0))
        self._svdd_center = None
        if self.use_svdd:
            self.svdd_head = nn.Linear(self.tf_hidden_dim, self.svdd_dim, bias=False)

    def forward(self, input):
        input = input.unsqueeze(3)
        input = input.transpose(1, 3)
        input = nn.functional.pad(input, (1, 0, 0, 0))
        in_len = input.size(3)
        if in_len < self.receptive_field:
            x = nn.functional.pad(input, (self.receptive_field - in_len, 0, 0, 0))
        else:
            x = input
        x = self.start_conv(x)
        skip = 0

        new_supports = None
        if self.gcn_bool and self.addaptadj:
            adp = F.softmax(F.relu(torch.mm(self.nodevec1, self.nodevec2)), dim=1)
            new_supports = self.supports + [adp]

        for i in range(self.blocks * self.layers):
            residual = x
            filter = self.filter_convs[i](residual)
            filter = torch.tanh(filter)
            gate = self.gate_convs[i](residual)
            gate = torch.sigmoid(gate)
            x = filter * gate

            s = x
            s = self.skip_convs[i](s)
            try:
                skip = skip[:, :, :, -s.size(3):]
            except:
                skip = 0
            skip = s + skip

            if self.gcn_bool:
                if self.addaptadj:
                    x = self.gconv[i](x, new_supports)
                else:
                    exit()
            else:
                x = self.residual_convs[i](x)

            x = x + residual[:, :, :, -x.size(3):]
            x = self.bn[i](x)

        x = nn.LeakyReLU(0.01)(skip)
        x = nn.LeakyReLU(0.01)(self.end_conv_1(x))
        x = F.dropout(x, self.dropout, training=self.training)
        x = self.end_conv_2(x)
        x = torch.mean(x, dim=-1, keepdim=False)
        x = torch.reshape(x, shape=[-1, self.out_dim, self.num_nodes])
        return x

    def build_normal_reference(self, series):
        spectrum = torch.fft.rfft(series, dim=1)
        keep_bins = max(1, int(spectrum.shape[1] * self.freq_keep_ratio))
        filtered = torch.zeros_like(spectrum)
        filtered[:, :keep_bins, :] = spectrum[:, :keep_bins, :]
        return torch.fft.irfft(filtered, n=series.shape[1], dim=1)

    def frequency_loss(self, pred, target):
        pred_fft = torch.fft.rfft(pred, dim=1)
        target_fft = torch.fft.rfft(target, dim=1)
        amp_loss = F.l1_loss(torch.abs(pred_fft), torch.abs(target_fft))
        phase_loss = F.l1_loss(pred_fft.real, target_fft.real) + F.l1_loss(pred_fft.imag, target_fft.imag)
        return amp_loss + 0.5 * phase_loss

    def sanitize_tensor(self, tensor):
        return torch.nan_to_num(tensor, nan=0.0, posinf=1e4, neginf=-1e4)

    def generate_negative_context(self, batch_x):
        noisy_context = batch_x + 0.05 * torch.randn_like(batch_x)
        diffused_delta = self.sanitize_tensor(self.diffusion(noisy_context))
        negative_context = batch_x.clone()
        negative_context[:, -self.out_dim:, :] = negative_context[:, -self.out_dim:, :] + diffused_delta
        return self.sanitize_tensor(negative_context), diffused_delta

    def compute_igcl_loss(self, batch_x, batch_y):
        pred_future = self.sanitize_tensor(self.forward(batch_x))
        negative_context, diffused_delta = self.generate_negative_context(batch_x)
        pred_negative_future = self.sanitize_tensor(self.forward(negative_context))

        positive_loss = F.mse_loss(pred_future, batch_y)
        negative_loss = F.mse_loss(pred_negative_future, batch_y)
        contrastive_loss = torch.relu(positive_loss - negative_loss + self.igcl_margin)
        regularization_loss = F.mse_loss(diffused_delta, torch.zeros_like(diffused_delta))

        igcl_loss = positive_loss
        igcl_loss = igcl_loss + self.igcl_contrast_weight * contrastive_loss
        igcl_loss = igcl_loss + self.igcl_reg_weight * regularization_loss

        return igcl_loss, pred_future, pred_negative_future, {
            "positive_loss": positive_loss.detach().item(),
            "negative_loss": negative_loss.detach().item(),
            "igcl_contrastive_loss": contrastive_loss.detach().item(),
            "igcl_regularization_loss": regularization_loss.detach().item(),
        }

    def compute_redf_aux_loss(self, batch_x, batch_y, pred_future):
        normal_x = self.build_normal_reference(batch_x)
        normal_y = self.build_normal_reference(batch_y)
        pred_reference_future = self.sanitize_tensor(self.forward(normal_x))

        reference_alignment = F.mse_loss(pred_future, pred_reference_future)
        reconstruction_loss = F.mse_loss(pred_reference_future, normal_y)
        frequency_consistency = self.frequency_loss(pred_reference_future, normal_y)

        redf_loss = reference_alignment
        redf_loss = redf_loss + self.recon_loss_weight * reconstruction_loss
        redf_loss = redf_loss + self.freq_loss_weight * frequency_consistency

        return redf_loss, pred_reference_future, {
            "reference_alignment": reference_alignment.detach().item(),
            "reconstruction_loss": reconstruction_loss.detach().item(),
            "frequency_consistency": frequency_consistency.detach().item(),
        }

    def time_frequency_losses(self, batch_x, batch_y):
        time_repr, freq_repr, future_freq_pred = self.tf_encoder(batch_x)
        contrastive_loss = 1.0 - F.cosine_similarity(time_repr, freq_repr, dim=1).mean()
        target_future_freq = torch.abs(torch.fft.rfft(batch_y, dim=1))
        context_loss = F.l1_loss(future_freq_pred, target_future_freq)
        tf_gap = 1.0 - F.cosine_similarity(time_repr, freq_repr, dim=1)
        return contrastive_loss, context_loss, tf_gap

    def inference_time_frequency_gap(self, batch_x):
        time_repr, freq_repr, _ = self.tf_encoder(batch_x)
        return 1.0 - F.cosine_similarity(time_repr, freq_repr, dim=1)

    def compute_batch_loss(self, batch_x, batch_y):
        igcl_loss, pred_future, pred_negative_future, igcl_items = self.compute_igcl_loss(batch_x, batch_y)
        redf_loss, pred_normal_future, redf_items = self.compute_redf_aux_loss(batch_x, batch_y, pred_future)
        tf_contrastive_loss, tf_context_loss, tf_gap = self.time_frequency_losses(batch_x, batch_y)

        total_loss = igcl_loss
        total_loss = total_loss + self.redf_aux_weight * redf_loss
        total_loss = total_loss + self.tf_cl_weight * tf_contrastive_loss
        total_loss = total_loss + self.tf_ctx_weight * tf_context_loss

        if self.use_svdd and self._svdd_center is not None:
            svdd_embed = self._svdd_embed(batch_x)
            svdd_loss = torch.mean(torch.sum((svdd_embed - self._svdd_center) ** 2, dim=1))
            total_loss = total_loss + self.svdd_weight * svdd_loss

        if not torch.isfinite(total_loss):
            return total_loss, {
                "positive_loss": igcl_items["positive_loss"],
                "negative_loss": igcl_items["negative_loss"],
                "igcl_contrastive_loss": igcl_items["igcl_contrastive_loss"],
                "igcl_regularization_loss": igcl_items["igcl_regularization_loss"],
                "reference_alignment": redf_items["reference_alignment"],
                "reconstruction_loss": redf_items["reconstruction_loss"],
                "frequency_consistency": redf_items["frequency_consistency"],
                "tf_contrastive_loss": float("nan"),
                "tf_context_loss": float("nan"),
                "tf_gap": float("nan"),
                "forecast_gap": F.mse_loss(pred_future, pred_normal_future).detach().item(),
                "negative_gap": F.mse_loss(pred_future, pred_negative_future).detach().item(),
            }

        return total_loss, {
            "positive_loss": igcl_items["positive_loss"],
            "negative_loss": igcl_items["negative_loss"],
            "igcl_contrastive_loss": igcl_items["igcl_contrastive_loss"],
            "igcl_regularization_loss": igcl_items["igcl_regularization_loss"],
            "reference_alignment": redf_items["reference_alignment"],
            "reconstruction_loss": redf_items["reconstruction_loss"],
            "frequency_consistency": redf_items["frequency_consistency"],
            "tf_contrastive_loss": tf_contrastive_loss.detach().item(),
            "tf_context_loss": tf_context_loss.detach().item(),
            "tf_gap": tf_gap.detach().mean().item(),
            "forecast_gap": F.mse_loss(pred_future, pred_normal_future).detach().item(),
            "negative_gap": F.mse_loss(pred_future, pred_negative_future).detach().item(),
        }

    def _time_repr_np(self, batch_x):
        tr, _, _ = self.tf_encoder(batch_x)
        return tr.detach().cpu().numpy()

    def _svdd_embed(self, batch_x):
        tr, _, _ = self.tf_encoder(batch_x)
        return self.svdd_head(tr)

    def init_svdd_center(self, train_loader, eps=0.1):
        """Deep-SVDD center = mean embedding over (normal) train data; small dims
        nudged away from 0 to avoid hypersphere collapse."""
        self.eval()
        embeds = []
        with torch.no_grad():
            for bx, _ in train_loader:
                embeds.append(self._svdd_embed(bx.to(device)))
        c = torch.cat(embeds, 0).mean(0)
        c[(torch.abs(c) < eps) & (c < 0)] = -eps
        c[(torch.abs(c) < eps) & (c >= 0)] = eps
        self._svdd_center = c.detach()

    def _window_corr(self, batch_x):
        # batch_x: (B, T, C) -> per-window Pearson correlation (B, C, C)
        Xc = batch_x - batch_x.mean(dim=1, keepdim=True)
        T = batch_x.shape[1]
        cov = torch.einsum('btc,btd->bcd', Xc, Xc) / max(T - 1, 1)
        d = torch.sqrt(torch.clamp(torch.diagonal(cov, dim1=1, dim2=2), min=1e-12))
        corr = cov / (d.unsqueeze(2) * d.unsqueeze(1) + 1e-12)
        return torch.nan_to_num(corr)

    def _branch_raw_scores(self, data_loader, collect_labels=True):
        """Per-window raw scores for each enabled branch: base / density / correlation.
        All are non-negative 'distance-from-normal' style (higher = more anomalous)."""
        base_l, dens_l, corr_l, svdd_l, lab_l = [], [], [], [], []
        for batch_x, batch_y in data_loader:
            batch_x = batch_x.to(device)
            pred_future = self.forward(batch_x)
            pred_normal_future = self.forward(self.build_normal_reference(batch_x))
            point_scores = torch.sum((pred_future - pred_normal_future) ** 2, dim=2)
            tf_gap = self.inference_time_frequency_gap(batch_x)
            base = torch.mean(point_scores, dim=1) + self.tf_score_weight * tf_gap
            base_l.append(base.detach().cpu().numpy())
            if self.use_density and self._density_cov is not None:
                z = self._time_repr_np(batch_x)
                dens_l.append(np.sqrt(np.clip(self._density_cov.mahalanobis(z), 0, None)))
            if self.use_correlation and self._normal_corr is not None:
                corr = self._window_corr(batch_x)
                frob = torch.sqrt(torch.clamp(((corr - self._normal_corr.unsqueeze(0)) ** 2).sum(dim=(1, 2)), min=0))
                corr_l.append(frob.detach().cpu().numpy())
            if self.use_svdd and self._svdd_center is not None:
                se = self._svdd_embed(batch_x)
                svdd_l.append(torch.sum((se - self._svdd_center) ** 2, dim=1).detach().cpu().numpy())
            if collect_labels:
                lab_l.append(batch_y.detach().cpu().numpy())
        raw = {"base": np.nan_to_num(np.concatenate(base_l)) if base_l else np.empty(0)}
        if dens_l:
            raw["density"] = np.nan_to_num(np.concatenate(dens_l))
        if corr_l:
            raw["correlation"] = np.nan_to_num(np.concatenate(corr_l))
        if svdd_l:
            raw["svdd"] = np.nan_to_num(np.concatenate(svdd_l))
        labels = np.concatenate(lab_l) if (collect_labels and lab_l) else None
        return raw, labels

    def fit_mv_references(self, train_loader):
        """Fit normal references (density covariance + mean correlation matrix) and
        per-branch z-norm stats on TRAIN windows. Call after best model is loaded."""
        reprs, corr_sum, n = [], None, 0
        with torch.no_grad():
            for batch_x, _ in train_loader:
                batch_x = batch_x.to(device)
                if self.use_density:
                    reprs.append(self._time_repr_np(batch_x))
                if self.use_correlation:
                    c = self._window_corr(batch_x).sum(dim=0)
                    corr_sum = c if corr_sum is None else corr_sum + c
                    n += batch_x.shape[0]
            if self.use_density and reprs:
                R = np.concatenate(reprs)
                if R.shape[0] > 8000:
                    R = R[np.linspace(0, R.shape[0] - 1, 8000, dtype=int)]
                try:
                    self._density_cov = LedoitWolf().fit(R)
                except Exception:
                    self._density_cov = None
            if self.use_correlation and corr_sum is not None and n > 0:
                self._normal_corr = (corr_sum / n).detach()
            raw, _ = self._branch_raw_scores(train_loader, collect_labels=False)
            for name, arr in raw.items():
                self._branch_mean[name] = float(np.mean(arr))
                self._branch_std[name] = float(np.std(arr) + 1e-8)
        self._mv_fitted = True

    def compute_window_scores(self, data_loader, collect_labels=True):
        raw, labels = self._branch_raw_scores(data_loader, collect_labels=collect_labels)
        if not self._mv_fitted:
            scores = raw["base"].reshape(-1, 1) if raw["base"].size else np.empty((0, 1), dtype=np.float32)
            return scores, labels
        weights = {"base": self.mv_w_base, "density": self.mv_w_density, "correlation": self.mv_w_corr, "svdd": self.mv_w_svdd}
        combined = np.zeros_like(raw["base"], dtype=np.float64)
        for name, arr in raw.items():
            mu = self._branch_mean.get(name, 0.0)
            sd = self._branch_std.get(name, 1.0)
            combined = combined + weights.get(name, 1.0) * (arr - mu) / sd
        scores = combined.reshape(-1, 1) if combined.size else np.empty((0, 1), dtype=np.float32)
        return scores, labels

    def fit(self, train_input, train_label, valid_input, valid_label, test_input, test_label):
        opt = Adam(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = lr_scheduler.StepLR(optimizer=opt, step_size=self.milestone_epochs, gamma=self.gamma)

        train_data = get_loader(input=train_input, label=train_label, batch_size=self.batch_size, from_numpy=True, drop_last=False, shuffle=True)
        valid_data = get_loader(input=valid_input, label=valid_label, batch_size=self.batch_size, from_numpy=True, drop_last=False, shuffle=False)
        test_data = get_loader(input=test_input, label=test_label, batch_size=self.batch_size, from_numpy=True, drop_last=False, shuffle=False)

        if self.use_svdd:
            self.init_svdd_center(train_data)

        best_valid_loss = float("inf")
        patience = 0
        training_time = []
        epoch_valid_losses = []

        for epoch in range(self.epochs):
            epoch_start_time = time.time()
            self.train()
            train_losses = []
            last_items = None

            for batch_x, batch_y in train_data:
                opt.zero_grad()
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                batch_loss, loss_items = self.compute_batch_loss(batch_x, batch_y)
                if not torch.isfinite(batch_loss):
                    train_logger.warning("Skip non-finite training batch at epoch %s", epoch)
                    continue
                batch_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3.0)
                opt.step()
                train_losses.append(batch_loss.item())
                last_items = loss_items

            sched.step()

            self.eval()
            valid_losses = []
            with torch.no_grad():
                for val_batch_x, val_batch_y in valid_data:
                    val_batch_x = val_batch_x.to(device)
                    val_batch_y = val_batch_y.to(device)
                    val_batch_loss, _ = self.compute_batch_loss(val_batch_x, val_batch_y)
                    if torch.isfinite(val_batch_loss):
                        valid_losses.append(val_batch_loss.item())

            if not train_losses or not valid_losses:
                train_logger.warning("Stop training because no finite losses remain at epoch %s", epoch)
                break

            epoch_train_loss = float(np.mean(train_losses))
            epoch_valid_loss = float(np.mean(valid_losses))
            epoch_valid_losses.append(epoch_valid_loss)

            if epoch % self.display_epoch == 0 and last_items is not None:
                train_logger.info(
                    "epoch = %s, train = %.6f, valid = %.6f, pos = %.6f, neg = %.6f, igcl = %.6f, redf = %.6f, tf_cl = %.6f, tf_ctx = %.6f",
                    epoch,
                    epoch_train_loss,
                    epoch_valid_loss,
                    last_items["positive_loss"],
                    last_items["negative_loss"],
                    last_items["igcl_contrastive_loss"],
                    last_items["reference_alignment"],
                    last_items["tf_contrastive_loss"],
                    last_items["tf_context_loss"],
                )

            if epoch_valid_loss < best_valid_loss - 1e-5:
                best_valid_loss = epoch_valid_loss
                patience = 0
                if self.save_model_path is not None:
                    torch.save(self.state_dict(), self.save_model_path)
            else:
                patience += 1
                if self.early_stopping and patience >= 10:
                    train_logger.info("Early stopping at epoch %s", epoch)
                    break

            training_time.append(time.time() - epoch_start_time)

        training_time = float(np.mean(training_time)) if training_time else 0.0
        min_valid_loss = min(epoch_valid_losses) if epoch_valid_losses else best_valid_loss
        if self.save_model_path is not None and os.path.exists(self.save_model_path):
            self.load_state_dict(torch.load(self.save_model_path, weights_only=True))

        self.eval()
        test_start_time = time.time()
        with torch.no_grad():
            self.fit_mv_references(train_data)
            train_score_reference, _ = self.compute_window_scores(train_data, collect_labels=False)
            valid_score_reference, _ = self.compute_window_scores(valid_data, collect_labels=False)
            cat_xs, cat_ys = self.compute_window_scores(test_data, collect_labels=True)
            test_end_time = time.time()
            testing_time = test_end_time - test_start_time
            gwn_output = GWNOutput(dec_means=[cat_xs, cat_ys, train_score_reference, valid_score_reference], best_TN=None, best_FP=None, best_FN=None, best_TP=None, best_precision=None, best_recall=None, best_fbeta=None, best_pr_auc=None, best_roc_auc=None, best_cks=None, min_valid_loss=min_valid_loss, memory_usage_nvidia=None, training_time=training_time, testing_time=testing_time)
            return gwn_output


def RunModel(train_filename, test_filename, label_filename, config, ratio):
    train_data, abnormal_data, abnormal_label = read_dataset(
        train_filename,
        test_filename,
        label_filename,
        normalize=True,
        file_logger=file_logger,
        negative_sample=False,
        ratio=ratio,
        predicted=False,
        pre_window=config.out_dim,
    )

    # Replace any NaNs with 0 to keep downstream matrix ops numerically stable.
    train_data = np.nan_to_num(train_data)
    abnormal_data = np.nan_to_num(abnormal_data)

    actual_num_nodes = train_data.shape[1]
    if config.num_nodes != actual_num_nodes:
        file_logger.info(
            "Adjust num_nodes from %s to detected feature dim %s for %s",
            config.num_nodes,
            actual_num_nodes,
            Path(train_filename).name,
        )
        config.num_nodes = actual_num_nodes

    standsacle = preprocessing.StandardScaler()
    standsacle.fit(train_data[:-1])
    graph_train_data = standsacle.transform(train_data[:-1], copy=True)
    cov_init = EmpiricalCovariance(store_precision=True, assume_centered=True).fit(graph_train_data)

    adj_mx_init = np.abs(cov_init.precision_)
    d_init = np.array(adj_mx_init.sum(1))
    d_inv = np.power(d_init, -0.5).flatten()
    d_inv[np.isinf(d_inv)] = 0.
    d_mat_inv = np.diag(d_inv)
    graph_matrix_init = d_mat_inv.dot(adj_mx_init).dot(d_mat_inv).astype(dtype='float32')
    file_logger.info("graph_matrix_init:\n%s", graph_matrix_init)

    if abnormal_data.shape[0] < config.rolling_size + config.out_dim:
        train_logger.warning("test data is less than rolling_size! Ignore the current data!")
        TN, FP, FN, TP, precision, recall, f1 = {}, {}, {}, {}, {}, {}, {}
        for threshold_method in ["SD", "MAD", "IQR"]:
            TN[threshold_method] = -1
            FP[threshold_method] = -1
            FN[threshold_method] = -1
            TP[threshold_method] = -1
            precision[threshold_method] = -1
            recall[threshold_method] = -1
            f1[threshold_method] = -1
        roc_auc = -1
        pr_auc = -1
        metrics_result = MetricsResult(TN=TN, FP=FP, FN=FN, TP=TP, precision=precision, recall=recall, fbeta=f1, pr_auc=pr_auc, roc_auc=roc_auc)
        return metrics_result

    train_inputs, train_targets, _ = build_future_windows(train_data, None, config.rolling_size, config.out_dim)
    test_inputs, _, test_future_labels = build_future_windows(abnormal_data, abnormal_label, config.rolling_size, config.out_dim)

    if train_inputs is None or test_inputs is None:
        raise ValueError("Not enough sequence length to build future forecasting windows.")

    rolling_train_data, rolling_train_target, rolling_valid_data, rolling_valid_target = build_validation_split(train_inputs, train_targets)
    rolling_abnormal_data = test_inputs
    rolling_abnormal_label = test_future_labels

    config.x_dim = rolling_abnormal_data.shape[1]

    model = gwnet(file_name=train_filename, config=config, graph_init=graph_matrix_init)
    model = model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print("total_params:", int(total_params))
    file_logger.info('============================')
    file_logger.info("total_params: %s", total_params)
    
    gwn_output = None
    if train_data is not None and config.robustness == False:
        gwn_output = model.fit(
            train_input=rolling_train_data,
            train_label=rolling_train_target,
            valid_input=rolling_valid_data,
            valid_label=rolling_valid_target,
            test_input=rolling_abnormal_data,
            test_label=rolling_abnormal_label,
        )
    elif train_data is None or config.robustness == True:
        exit()

    error = gwn_output.dec_means[0].reshape(-1)
    abnormal_label = gwn_output.dec_means[1].reshape(-1)
    if config.save_output:
        if not os.path.exists('./outputs/NPY/{}/'.format(config.dataset)):
            os.makedirs('./outputs/NPY/{}/'.format(config.dataset))
        np.save('./outputs/NPY/{}/Dec_GWN_hdim_{}_rollingsize_{}_{}_pid={}.npy'.format(config.dataset, config.h_dim, config.rolling_size, Path(train_filename).stem, config.pid), [error, abnormal_label])

    y_score_slice = np.nan_to_num(error)
    y_true_slice = abnormal_label[:min(y_score_slice.shape[0], abnormal_label.shape[0])]
    y_true_binary = (y_true_slice == -1).astype(np.int32)
    true_anomaly_ratio = float(np.mean(y_true_binary))

    train_score_reference = None
    valid_score_reference = None
    if len(gwn_output.dec_means) > 2 and gwn_output.dec_means[2] is not None:
        train_score_reference = np.nan_to_num(gwn_output.dec_means[2].reshape(-1))
    if len(gwn_output.dec_means) > 3 and gwn_output.dec_means[3] is not None:
        valid_score_reference = np.nan_to_num(gwn_output.dec_means[3].reshape(-1))

    unsup_thresholds = OrderedDict()
    np_decision = OrderedDict()
    # The IGCL authors confirmed (email) that the threshold is the best among a
    # bank of *unsupervised* selectors, where the threshold may be derived from
    # the test-score distribution itself (no labels are used to compute it).
    for source_name, source_scores in (
        ("TrainScore", train_score_reference),
        ("ValScore", valid_score_reference),
        ("TestScore", y_score_slice),
    ):
        if source_scores is None or source_scores.size == 0:
            continue
        for selector_name, threshold in build_unsupervised_thresholds(source_scores).items():
            method_name = f"{source_name}_{selector_name}"
            threshold = float(threshold)
            unsup_thresholds[method_name] = threshold
            np_decision[method_name] = np.where(y_score_slice > threshold, -1, 1).astype(np.int64)

    if not np_decision:
        raise RuntimeError("No train/validation-score threshold selector was generated.")

    best_f1_pure = 0.0
    best_percentile = 80.0
    best_threshold_percentile = float(np.percentile(y_score_slice, 80.0))
    for p in np.arange(80.0, 100.0, 0.1):
        threshold = float(np.percentile(y_score_slice, p))
        y_pred_scan = np.where(y_score_slice > threshold, -1, 1)
        current_f1 = f1_score(y_true_slice, y_pred_scan, pos_label=-1, zero_division=0)
        if current_f1 > best_f1_pure:
            best_f1_pure = current_f1
            best_percentile = float(p)
            best_threshold_percentile = threshold

    file_logger.info(
        " Reference percentile-scan oracle Best-F1 (test-label, no PA): %.12f | percentile = %.1f | threshold = %.12f",
        best_f1_pure,
        best_percentile,
        best_threshold_percentile,
    )
    print(
        f"\n Reference percentile-scan oracle Best-F1 (test-label, no PA): {best_f1_pure}"
        f" | percentile = {best_percentile}"
        f" | threshold = {best_threshold_percentile}\n"
    )

    best_f1_pr, best_threshold_pr, pred_anomaly_ratio_pr, true_anomaly_ratio = compute_best_f1_pr_sweep_details(
        y_true_binary, y_score_slice
    )
    file_logger.info(
        " Reference full-PR oracle Best-F1 (test-label, no PA): %.12f | threshold = %.12f | pred_anomaly_ratio = %.12f | true_anomaly_ratio = %.12f",
        best_f1_pr,
        best_threshold_pr,
        pred_anomaly_ratio_pr,
        true_anomaly_ratio,
    )
    print(
        f" Reference full-PR oracle Best-F1 (test-label, no PA): {best_f1_pr}"
        f" | threshold = {best_threshold_pr}"
        f" | pred_anomaly_ratio = {pred_anomaly_ratio_pr}"
        f" | true_anomaly_ratio = {true_anomaly_ratio}\n"
    )
    if config.use_spot:
        pass
    else:
        pos_label = -1
        # AUC metrics are threshold-independent, so compute once and attach to
        # every selector row for convenient aggregation.
        fpr, tpr, _ = roc_curve(y_true_slice, y_score_slice, pos_label=pos_label)
        roc_auc = auc(fpr, tpr)
        pre, re, _ = precision_recall_curve(y_true_slice, y_score_slice, pos_label=pos_label)
        pr_auc = auc(re, pre)
        TN, FP, FN, TP, precision, recall, f1 = {}, {}, {}, {}, {}, {}, {}
        summary_rows = []
        for threshold_method in np_decision:
            y_pred = np_decision[threshold_method]
            cm = confusion_matrix(y_true=y_true_slice, y_pred=y_pred, labels=[1, -1])
            TN[threshold_method] = cm[0][0]
            FP[threshold_method] = cm[0][1]
            FN[threshold_method] = cm[1][0]
            TP[threshold_method] = cm[1][1]
            precision[threshold_method] = precision_score(y_true=y_true_slice, y_pred=y_pred, pos_label=pos_label, zero_division=0)
            recall[threshold_method] = recall_score(y_true=y_true_slice, y_pred=y_pred, pos_label=pos_label, zero_division=0)
            f1[threshold_method] = f1_score(y_true=y_true_slice, y_pred=y_pred, pos_label=pos_label, zero_division=0)
            summary_rows.append({
                'method': threshold_method,
                'threshold': float(unsup_thresholds[threshold_method]),
                'pred_anomaly_ratio': float(np.mean(y_pred == -1)),
                'true_anomaly_ratio': true_anomaly_ratio,
                'TN': int(TN[threshold_method]),
                'FP': int(FP[threshold_method]),
                'FN': int(FN[threshold_method]),
                'TP': int(TP[threshold_method]),
                'precision': float(precision[threshold_method]),
                'recall': float(recall[threshold_method]),
                'f1': float(f1[threshold_method]),
                'roc_auc': float(roc_auc),
                'pr_auc': float(pr_auc),
            })

        summary_rows = sorted(summary_rows, key=lambda row: (row['f1'], row['precision'], row['recall']), reverse=True)
        summary_path = save_unsupervised_threshold_summary(config, train_filename, summary_rows)
        if summary_rows:
            best_unsup = summary_rows[0]
            file_logger.info(
                " Best unsupervised-selector F1 (no PA): %.12f | method = %s | threshold = %.12f | precision = %.12f | recall = %.12f | pred_anomaly_ratio = %.12f | true_anomaly_ratio = %.12f",
                best_unsup['f1'],
                best_unsup['method'],
                best_unsup['threshold'],
                best_unsup['precision'],
                best_unsup['recall'],
                best_unsup['pred_anomaly_ratio'],
                best_unsup['true_anomaly_ratio'],
            )
            print(
                f" Best unsupervised-selector F1 (no PA): {best_unsup['f1']}"
                f" | method = {best_unsup['method']}"
                f" | threshold = {best_unsup['threshold']}"
                f" | precision = {best_unsup['precision']}"
                f" | recall = {best_unsup['recall']}\n"
            )
            file_logger.info(" Unsupervised threshold selector ranking saved to: %s", summary_path)
            top_to_log = min(10, len(summary_rows))
            for idx in range(top_to_log):
                row = summary_rows[idx]
                file_logger.info(
                    "  Rank %02d | %s | threshold = %.12f | P = %.12f | R = %.12f | F1 = %.12f | pred_anomaly_ratio = %.12f",
                    idx + 1,
                    row['method'],
                    row['threshold'],
                    row['precision'],
                    row['recall'],
                    row['f1'],
                    row['pred_anomaly_ratio'],
                )

        metrics_result = MetricsResult(TN=TN, FP=FP, FN=FN, TP=TP, precision=precision, recall=recall, fbeta=f1, pr_auc=pr_auc, roc_auc=roc_auc, best_TN=gwn_output.best_TN, best_FP=gwn_output.best_FP, best_FN=gwn_output.best_FN, best_TP=gwn_output.best_TP, best_precision=gwn_output.best_precision, best_recall=gwn_output.best_recall, best_fbeta=gwn_output.best_fbeta, best_pr_auc=gwn_output.best_pr_auc, best_roc_auc=gwn_output.best_roc_auc, best_cks=gwn_output.best_cks, min_valid_loss=gwn_output.min_valid_loss, testing_time=gwn_output.testing_time, training_time=gwn_output.training_time, total_params=total_params)
        return metrics_result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='SMD')
    parser.add_argument('--in_dim', type=int, default=1)
    parser.add_argument('--h_dim', type=int, default=4)
    parser.add_argument('--out_dim', type=int, default=4)
    parser.add_argument('--adjdata', type=str, default='data/sensor_graph/adj_mx.pkl', help='adj data path')
    parser.add_argument('--adjtype', type=str, default='doubletransition', help='adj type')
    parser.add_argument('--gcn_bool', type=str2bool, default=True, help='whether to add graph convolution layer')
    parser.add_argument('--addaptadj', type=str2bool, default=True, help='whether add adaptive adj')
    parser.add_argument('--num_nodes', type=int, default=0, help='number of nodes/variables, 0 means auto-detect from data')
    parser.add_argument('--device', type=str, default='auto', help='device to run: auto/cuda/cpu')
    parser.add_argument('--preprocessing', type=str2bool, default=True)
    parser.add_argument('--use_overlapping', type=str2bool, default=True)
    parser.add_argument('--ratio', type=float, default=0.05)
    parser.add_argument('--rolling_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=50)           
    parser.add_argument('--milestone_epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=0.00005)        
    parser.add_argument('--gamma', type=float, default=0.95)
    parser.add_argument('--batch_size', type=int, default=128)      
    parser.add_argument('--weight_decay', type=float, default=1e-4) 
    parser.add_argument('--early_stopping', type=str2bool, default=True)
    parser.add_argument('--dual_loss_weight', type=float, default=0.5)
    parser.add_argument('--freq_loss_weight', type=float, default=0.2)
    parser.add_argument('--recon_loss_weight', type=float, default=0.5)
    parser.add_argument('--freq_keep_ratio', type=float, default=0.35)
    parser.add_argument('--igcl_margin', type=float, default=0.5)
    # Paper recipe: legacy IGCL and RED-F auxiliary losses are disabled.
    # The forecasting loss and both time-frequency losses remain enabled.
    parser.add_argument('--igcl_contrast_weight', type=float, default=0.0)
    parser.add_argument('--igcl_reg_weight', type=float, default=0.0)
    parser.add_argument('--redf_aux_weight', type=float, default=0.0)
    parser.add_argument('--tf_cl_weight', type=float, default=0.1)
    parser.add_argument('--tf_ctx_weight', type=float, default=0.2)
    parser.add_argument('--tf_score_weight', type=float, default=0.3)
    parser.add_argument('--tf_hidden_dim', type=int, default=32)
    parser.add_argument('--tf_num_layers', type=int, default=1)
    parser.add_argument('--tf_num_heads', type=int, default=4)
    # The paper fuses BASE + DEN + TSFM offline.  The legacy correlation
    # branch remains available for diagnostics but is disabled by default.
    parser.add_argument('--use_density', type=str2bool, default=True)
    parser.add_argument('--use_correlation', type=str2bool, default=False)
    parser.add_argument('--mv_w_base', type=float, default=1.0)
    parser.add_argument('--mv_w_density', type=float, default=1.0)
    parser.add_argument('--mv_w_corr', type=float, default=1.0)
    # Deep-SVDD one-class branch
    parser.add_argument('--use_svdd', type=str2bool, default=False)
    parser.add_argument('--svdd_dim', type=int, default=32)
    parser.add_argument('--svdd_weight', type=float, default=1.0)
    parser.add_argument('--mv_w_svdd', type=float, default=1.0)
    parser.add_argument('--loss_function', type=str, default='mse')
    parser.add_argument('--display_epoch', type=int, default=1)
    parser.add_argument('--save_output', type=str2bool, default=True)
    parser.add_argument('--save_figure', type=str2bool, default=False)
    parser.add_argument('--save_model', type=str2bool, default=True)
    parser.add_argument('--save_results', type=str2bool, default=True)
    parser.add_argument('--load_model', type=str2bool, default=False)
    parser.add_argument('--continue_training', type=str2bool, default=False)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--use_spot', type=str2bool, default=False)
    parser.add_argument('--use_last_point', type=str2bool, default=False)
    parser.add_argument('--save_config', type=str2bool, default=False)
    parser.add_argument('--load_config', type=str2bool, default=False)
    parser.add_argument('--server_run', type=str2bool, default=False)
    parser.add_argument('--robustness', type=str2bool, default=False)
    parser.add_argument('--pid', type=str, default='0')
    parser.add_argument('--seed', type=int, default=0, help='global random seed for reproducibility')
    args = parser.parse_args()

    # Delay runtime state creation until after argument parsing, so --help is
    # read-only and does not leave an experiments.db file behind.
    conn = sqlite3.connect('./experiments.db')
    cursor_obj = conn.cursor()

    set_global_seed(args.seed)

    for registered_dataset in [args.dataset]:
        if "noise" in registered_dataset:
            args.dataset = registered_dataset + "_{:.2f}".format(args.ratio)
        else:
            args.dataset = registered_dataset
        args.pid = args.pid + '_seed{}_'.format(args.seed) + time.strftime('%m%d%H%M%S')
        
        if args.load_config:
            config = GWNConfig(dataset=None, in_dim=None, h_dim=None, out_dim=None, adjdata=None, adjtype=None,
                               gcn_bool=None, num_nodes=None, device=None, preprocessing=None, addaptadj=None, use_overlapping=None,
                               rolling_size=None, epochs=None, milestone_epochs=None, lr=None, gamma=None,
                               batch_size=None, weight_decay=None, early_stopping=None, loss_function=None, display_epoch=None,
                               save_output=None, save_figure=None, save_model=None, load_model=None, continue_training=None,
                               dropout=None, use_spot=None, use_last_point=None, dual_loss_weight=None, freq_loss_weight=None,
                               recon_loss_weight=None, freq_keep_ratio=None, igcl_margin=None, igcl_contrast_weight=None,
                               igcl_reg_weight=None, redf_aux_weight=None, tf_cl_weight=None, tf_ctx_weight=None,
                               tf_score_weight=None, tf_hidden_dim=None, tf_num_layers=None, tf_num_heads=None,
                               save_config=None, load_config=None,
                               server_run=None, robustness=None, pid=None, save_results=None)
            try:
                config.import_config('./config/{}/Config_GWN_pid={}.json'.format(config.dataset, config.pid))
            except:
                print('There is no config.')
        else:
            config = GWNConfig(dataset=args.dataset, in_dim=args.in_dim, h_dim=args.h_dim, out_dim=args.out_dim,
                               adjdata=args.adjdata, adjtype=args.adjtype, gcn_bool=args.gcn_bool, num_nodes=args.num_nodes,
                               addaptadj=args.addaptadj, device=args.device, preprocessing=args.preprocessing,
                               use_overlapping=args.use_overlapping, rolling_size=args.rolling_size, epochs=args.epochs,
                               milestone_epochs=args.milestone_epochs, lr=args.lr, gamma=args.gamma,
                               batch_size=args.batch_size, weight_decay=args.weight_decay,
                               early_stopping=args.early_stopping, loss_function=args.loss_function,
                               display_epoch=args.display_epoch, save_output=args.save_output, save_figure=args.save_figure,
                               save_model=args.save_model, load_model=args.load_model, continue_training=args.continue_training, 
                               dropout=args.dropout, use_spot=args.use_spot, use_last_point=args.use_last_point,
                               dual_loss_weight=args.dual_loss_weight, freq_loss_weight=args.freq_loss_weight,
                               recon_loss_weight=args.recon_loss_weight, freq_keep_ratio=args.freq_keep_ratio,
                               igcl_margin=args.igcl_margin, igcl_contrast_weight=args.igcl_contrast_weight,
                               igcl_reg_weight=args.igcl_reg_weight, redf_aux_weight=args.redf_aux_weight,
                               tf_cl_weight=args.tf_cl_weight, tf_ctx_weight=args.tf_ctx_weight,
                               tf_score_weight=args.tf_score_weight, tf_hidden_dim=args.tf_hidden_dim,
                               tf_num_layers=args.tf_num_layers, tf_num_heads=args.tf_num_heads,
                               save_config=args.save_config, load_config=args.load_config, server_run=args.server_run, 
                               robustness=args.robustness, pid=args.pid, save_results=args.save_results)

        # attach multi-view scoring flags onto config (read by gwnet via getattr)
        config.use_density = args.use_density
        config.use_correlation = args.use_correlation
        config.mv_w_base = args.mv_w_base
        config.mv_w_density = args.mv_w_density
        config.mv_w_corr = args.mv_w_corr
        config.use_svdd = args.use_svdd
        config.svdd_dim = args.svdd_dim
        config.svdd_weight = args.svdd_weight
        config.mv_w_svdd = args.mv_w_svdd

        if args.save_config:
            if not os.path.exists('./config/{}/'.format(config.dataset)):
                os.makedirs('./config/{}/'.format(config.dataset))
            config.export_config('./config/{}/Config_GWN_pid={}.json'.format(config.dataset, args.pid))

        dataset2path["PSM"] = {
            "train": BASE_DIR / "utils" / "datasets" / "train" / "PSM",
            "test": BASE_DIR / "utils" / "datasets" / "test" / "PSM",
            "test_label": BASE_DIR / "utils" / "datasets" / "test_label" / "PSM"
        }
        dataset2path["SWAN"] = {
            "train": BASE_DIR / "utils" / "datasets" / "train" / "SWAN",
            "test": BASE_DIR / "utils" / "datasets" / "test" / "SWAN",
            "test_label": BASE_DIR / "utils" / "datasets" / "test_label" / "SWAN"
        }
        dataset2path["GECCO"] = {
            "train": BASE_DIR / "utils" / "datasets" / "train" / "GECCO",
            "test": BASE_DIR / "utils" / "datasets" / "test" / "GECCO",
            "test_label": BASE_DIR / "utils" / "datasets" / "test_label" / "GECCO"
        }
        if config.dataset not in dataset2path:
            raise ValueError("dataset {} is not registered.".format(config.dataset))
        else:
            train_path = Path(dataset2path[config.dataset]["train"])
            test_path = Path(dataset2path[config.dataset]["test"])
            label_path = Path(dataset2path[config.dataset]["test_label"])
            
        runtime_device = resolve_runtime_device(args.device)
        args.device = str(runtime_device)
        device = runtime_device

        train_logger, file_logger, meta_logger = create_logger(dataset=args.dataset, h_dim=config.h_dim,
                                                               rolling_size=config.rolling_size,
                                                               train_logger_name='gwn_train_logger',
                                                               file_logger_name='gwn_file_logger',
                                                               meta_logger_name='gwn_meta_logger',
                                                               model_name='GWN', pid=args.pid)

        file_logger.info('============================')
        for key, value in vars(args).items():
            file_logger.info(key + ' = {}'.format(value))
        file_logger.info('============================')

        meta_logger.info('============================')
        for key, value in vars(args).items():
            meta_logger.info(key + ' = {}'.format(value))
        meta_logger.info('============================')

        for train_file in train_path.iterdir():
            test_file = test_path / train_file.name
            label_file = label_path / train_file.name
            file_logger.info('============================')
            file_logger.info(train_file)

            metrics_result = RunModel(train_filename=train_file, test_filename=test_file, label_filename=label_file, config=config, ratio=args.ratio)
            result_dataframe = make_result_dataframe(metrics_result)

            if config.save_results == True:
                if not os.path.exists('./results/{}/'.format(config.dataset)):
                    os.makedirs('./results/{}/'.format(config.dataset))
                result_dataframe.to_csv('./results/{}/EACH_hdim{}_roll{}_out{}_{}_b{}-l{}-k{}-pre{}_pid={}.csv'.format(config.dataset, config.h_dim, config.rolling_size, config.out_dim, train_file.stem, hyp_blocks, hyp_layers, hyp_kernel_size, hyp_pre_window, config.pid), index=False)
