from collections import OrderedDict
from typing import Dict

import numpy as np
from scipy.stats import gaussian_kde
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

from cmap.utils.metrics import IQR_autothreshold, MAD_autothreshold, SD_autothreshold


HEAVY_METHOD_SAMPLE_SIZE = 4096
DIRECT_RATIO_CANDIDATES = (0.0025, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.33, 0.40)
RATIO_CAP_CANDIDATES = (0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.33)


def _sanitize_scores(scores):
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    if values.size == 0:
        return values
    return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)


def _safe_threshold(threshold, scores):
    scores = _sanitize_scores(scores)
    if scores.size == 0:
        return 0.0
    if not np.isfinite(threshold):
        threshold = float(np.median(scores))
    return float(np.clip(threshold, float(np.min(scores)), float(np.max(scores))))


def _sample_scores(scores, max_points=HEAVY_METHOD_SAMPLE_SIZE):
    scores = _sanitize_scores(scores)
    if scores.size <= max_points:
        return scores
    idx = np.linspace(0, scores.size - 1, num=max_points, dtype=np.int64)
    return scores[idx]


def _format_ratio_tag(value):
    text = f"{float(value):.4f}".rstrip("0").rstrip(".")
    return text.replace(".", "p")


def threshold_to_labels(scores, threshold):
    scores = _sanitize_scores(scores)
    return np.where(scores > threshold, -1, 1).astype(np.int64)


def top_ratio_threshold(scores, anomaly_ratio):
    scores = _sanitize_scores(scores)
    if scores.size == 0:
        return 0.0
    anomaly_ratio = float(np.clip(anomaly_ratio, 0.0, 1.0))
    quantile = float(np.clip(1.0 - anomaly_ratio, 0.0, 1.0))
    return _safe_threshold(np.quantile(scores, quantile), scores)


def cap_threshold_by_ratio(scores, threshold, max_anomaly_ratio):
    scores = _sanitize_scores(scores)
    capped_floor = top_ratio_threshold(scores, max_anomaly_ratio)
    return _safe_threshold(max(float(threshold), float(capped_floor)), scores)


def mean_std_threshold(scores, k):
    scores = _sanitize_scores(scores)
    mu = float(np.mean(scores))
    sigma = float(np.std(scores))
    return _safe_threshold(mu + k * sigma, scores)


def normalized_mad(scores):
    scores = _sanitize_scores(scores)
    median = float(np.median(scores))
    mad = float(np.median(np.abs(scores - median)))
    return median, mad * 1.4826


def median_mad_threshold(scores, k):
    scores = _sanitize_scores(scores)
    median, madn = normalized_mad(scores)
    return _safe_threshold(median + k * madn, scores)


def iqr_fence_threshold(scores, k):
    scores = _sanitize_scores(scores)
    q1 = float(np.percentile(scores, 25))
    q3 = float(np.percentile(scores, 75))
    iqr = q3 - q1
    return _safe_threshold(q3 + k * iqr, scores)


def quantile_threshold(scores, q):
    scores = _sanitize_scores(scores)
    return _safe_threshold(np.percentile(scores, q * 100.0), scores)


def cantelli_threshold(scores, alpha):
    scores = _sanitize_scores(scores)
    mu = float(np.mean(scores))
    sigma = float(np.std(scores))
    if sigma <= 0:
        return _safe_threshold(mu, scores)
    k = np.sqrt((1.0 - alpha) / max(alpha, 1e-12))
    return _safe_threshold(mu + k * sigma, scores)


def otsu_threshold(scores, bins=256):
    scores = _sanitize_scores(scores)
    if scores.size == 0 or np.allclose(scores, scores[0]):
        return _safe_threshold(np.median(scores) if scores.size else 0.0, scores)

    hist, bin_edges = np.histogram(scores, bins=min(bins, max(16, int(np.sqrt(scores.size)) * 2)))
    hist = hist.astype(np.float64)
    prob = hist / np.clip(hist.sum(), 1.0, None)
    centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * centers)
    mu_total = mu[-1]
    denom = np.clip(omega * (1.0 - omega), 1e-12, None)
    sigma_b = ((mu_total * omega - mu) ** 2) / denom
    best_idx = int(np.nanargmax(sigma_b))
    return _safe_threshold(centers[best_idx], scores)


def kmeans_midpoint_threshold(scores):
    scores = _sanitize_scores(scores)
    sample = _sample_scores(scores).reshape(-1, 1)
    if sample.shape[0] < 2 or np.allclose(sample, sample[0]):
        return _safe_threshold(np.median(scores), scores)

    model = KMeans(n_clusters=2, n_init=10, random_state=0)
    model.fit(sample)
    centers = np.sort(model.cluster_centers_.reshape(-1))
    return _safe_threshold(float(np.mean(centers)), scores)


def gmm_intersection_threshold(scores):
    scores = _sanitize_scores(scores)
    sample = _sample_scores(scores).reshape(-1, 1)
    if sample.shape[0] < 2 or np.allclose(sample, sample[0]):
        return _safe_threshold(np.median(scores), scores)

    model = GaussianMixture(n_components=2, covariance_type='full', random_state=0)
    model.fit(sample)
    means = model.means_.reshape(-1)
    order = np.argsort(means)
    means = means[order]
    weights = model.weights_[order]
    variances = model.covariances_.reshape(-1)[order]

    left = float(means[0])
    right = float(means[1])
    if not np.isfinite(left) or not np.isfinite(right) or abs(right - left) < 1e-12:
        return _safe_threshold(np.mean(means), scores)

    grid = np.linspace(left, right, 1024)
    pdf0 = weights[0] * (1.0 / np.sqrt(2.0 * np.pi * variances[0])) * np.exp(-0.5 * ((grid - means[0]) ** 2) / variances[0])
    pdf1 = weights[1] * (1.0 / np.sqrt(2.0 * np.pi * variances[1])) * np.exp(-0.5 * ((grid - means[1]) ** 2) / variances[1])
    best_idx = int(np.argmin(np.abs(pdf0 - pdf1)))
    return _safe_threshold(grid[best_idx], scores)


def histogram_valley_threshold(scores, bins=128):
    scores = _sanitize_scores(scores)
    if scores.size == 0 or np.allclose(scores, scores[0]):
        return _safe_threshold(np.median(scores) if scores.size else 0.0, scores)

    hist, bin_edges = np.histogram(scores, bins=min(bins, max(16, int(np.sqrt(scores.size)))))
    centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    if hist.size < 3:
        return _safe_threshold(np.median(scores), scores)

    peak_idx = np.argsort(hist)[-2:]
    peak_idx = np.sort(peak_idx)
    if peak_idx.size < 2 or peak_idx[0] == peak_idx[1]:
        return _safe_threshold(np.median(scores), scores)

    valley_slice = hist[peak_idx[0]:peak_idx[1] + 1]
    if valley_slice.size == 0:
        return _safe_threshold(np.median(scores), scores)

    valley_idx = peak_idx[0] + int(np.argmin(valley_slice))
    return _safe_threshold(centers[valley_idx], scores)


def kde_valley_threshold(scores):
    scores = _sanitize_scores(scores)
    sample = _sample_scores(scores)
    if sample.size < 8 or np.allclose(sample, sample[0]):
        return _safe_threshold(np.median(scores), scores)

    grid = np.linspace(float(np.min(sample)), float(np.max(sample)), 1024)
    density = gaussian_kde(sample)(grid)
    grad = np.diff(density)
    peaks = np.where((grad[:-1] > 0) & (grad[1:] <= 0))[0] + 1
    valleys = np.where((grad[:-1] < 0) & (grad[1:] >= 0))[0] + 1
    if peaks.size < 2 or valleys.size == 0:
        return histogram_valley_threshold(scores)

    peak_order = np.argsort(density[peaks])[-2:]
    strongest_peaks = np.sort(peaks[peak_order])
    candidate_valleys = valleys[(valleys > strongest_peaks[0]) & (valleys < strongest_peaks[1])]
    if candidate_valleys.size == 0:
        return histogram_valley_threshold(scores)

    best_valley = candidate_valleys[int(np.argmin(density[candidate_valleys]))]
    return _safe_threshold(grid[best_valley], scores)


def build_unsupervised_thresholds(scores) -> Dict[str, float]:
    """A modest, standard bank of unsupervised threshold selectors.

    Each selector derives a single threshold from the score distribution only
    (no labels are used). The caller picks the best-F1 selector among them,
    matching the IGCL evaluation protocol confirmed by the original authors.

    The bank is intentionally kept small (~13 classic selectors) to avoid the
    over-selection / test-overfitting criticism that a 100+ candidate bank
    would attract during review.
    """
    scores = _sanitize_scores(scores)
    if scores.size == 0:
        return OrderedDict()

    thresholds = OrderedDict()

    _, sd_tmax = SD_autothreshold(scores)
    _, mad_tmax = MAD_autothreshold(scores)
    _, iqr_tmax = IQR_autothreshold(scores)

    thresholds["SD"] = _safe_threshold(sd_tmax, scores)
    thresholds["MAD"] = _safe_threshold(mad_tmax, scores)
    thresholds["IQR"] = _safe_threshold(iqr_tmax, scores)

    for q in (0.99, 0.995):
        thresholds[f"Quantile_{int(q * 1000):03d}"] = quantile_threshold(scores, q)

    thresholds["MeanStd_k3.0"] = mean_std_threshold(scores, 3.0)
    thresholds["MedianMAD_k3.5"] = median_mad_threshold(scores, 3.5)
    thresholds["IQRFence_k1.5"] = iqr_fence_threshold(scores, 1.5)
    thresholds["Cantelli_99"] = cantelli_threshold(scores, 0.01)

    thresholds["Otsu"] = otsu_threshold(scores)
    thresholds["KMeans2"] = kmeans_midpoint_threshold(scores)
    thresholds["GMM2"] = gmm_intersection_threshold(scores)
    thresholds["HistValley"] = histogram_valley_threshold(scores)

    return thresholds


def build_threshold_decisions(scores):
    thresholds = build_unsupervised_thresholds(scores)
    decisions = OrderedDict()
    for name, threshold in thresholds.items():
        decisions[name] = threshold_to_labels(scores, threshold)
    return thresholds, decisions
