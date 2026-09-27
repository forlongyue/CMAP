"""Label-free routers for complementary anomaly-prediction score views."""

from __future__ import annotations

import numpy as np

from .fingerprint import ShiftFingerprint

PRIOR_WEIGHTS = np.asarray((2.0, 1.0, 2.0), dtype=np.float64)
VIEW_INDEX = {"BASE": 0, "DEN": 1, "TSFM": 2}
EPS = 1e-12


def _softmax(values):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(values)):
        raise ValueError("softmax values must be finite")
    shifted = values - np.max(values)
    exponential = np.exp(shifted)
    return exponential / np.sum(exponential)


def _sigmoid(value):
    value = float(np.clip(value, -60.0, 60.0))
    return float(1.0 / (1.0 + np.exp(-value)))


def _robust_scale(values, floor=1e-3):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    return max(1.4826 * mad, float(floor))


def _largest_gap_calibration(values):
    values = np.sort(np.asarray(values, dtype=np.float64).reshape(-1))
    if len(values) < 2 or not np.all(np.isfinite(values)):
        raise ValueError("at least two finite source fingerprints are required")
    gaps = np.diff(values)
    if np.max(gaps) <= 1e-12:
        raise ValueError("source fingerprints do not contain a separable gap")
    index = int(np.argmax(gaps))
    left, right = float(values[index]), float(values[index + 1])
    return float(0.5 * (left + right)), float(0.5 * (right - left))


def _largest_gap_threshold(values):
    return _largest_gap_calibration(values)[0]


class ComplementarityRegimeRouter:
    """Infer which score mechanism should receive extra weight.

    The first source-only gap separates domains where DEN shifts more strongly
    than BASE. Remaining domains are separated by their joint graph-score shift:
    pervasive task-model shift routes toward BASE, while low graph-score shift
    routes toward the frozen TSFM representation. No dataset identity or target
    labels are accepted. The target is excluded when source cut points are fit.
    """

    def __init__(self, specialist_blend=0.5):
        if not 0 <= specialist_blend <= 1:
            raise ValueError("specialist_blend must be in [0, 1]")
        self.specialist_blend = float(specialist_blend)
        self.fitted_ = False

    def fit(self, source_fingerprints):
        sources = list(source_fingerprints)
        if len(sources) < 4 or any(
            not isinstance(item, ShiftFingerprint) for item in sources
        ):
            raise ValueError("at least four ShiftFingerprint sources are required")
        self.density_gap_threshold_ = _largest_gap_threshold(
            [item.density_advantage for item in sources]
        )
        non_density = [
            item for item in sources
            if item.density_advantage <= self.density_gap_threshold_
        ]
        if len(non_density) < 2:
            raise ValueError("source fingerprints cannot define the BASE/TSFM gap")
        self.graph_shift_threshold_ = _largest_gap_threshold(
            [item.joint_graph_shift for item in non_density]
        )
        self.fitted_ = True
        return self

    def predict_regime(self, target_fingerprint):
        if not self.fitted_:
            raise RuntimeError("fit must be called before predict_regime")
        if not isinstance(target_fingerprint, ShiftFingerprint):
            raise TypeError("target_fingerprint must be a ShiftFingerprint")
        if target_fingerprint.density_advantage > self.density_gap_threshold_:
            return "DEN"
        if target_fingerprint.joint_graph_shift > self.graph_shift_threshold_:
            return "BASE"
        return "TSFM"

    def weights(self, target_fingerprint):
        regime = self.predict_regime(target_fingerprint)
        specialist = np.zeros(3, dtype=np.float64)
        specialist[VIEW_INDEX[regime]] = PRIOR_WEIGHTS.sum()
        result = (
            (1.0 - self.specialist_blend) * PRIOR_WEIGHTS
            + self.specialist_blend * specialist
        )
        return result

    def decision(self, target_fingerprint):
        regime = self.predict_regime(target_fingerprint)
        return {
            "regime": regime,
            "weights": self.weights(target_fingerprint),
            "specialist_blend": self.specialist_blend,
            "density_gap_threshold": self.density_gap_threshold_,
            "graph_shift_threshold": self.graph_shift_threshold_,
        }


class DirectKSSoftmaxRouter:
    """DCASE-style target-only KS router.

    The exact DCASE rule standardises the per-view KS vector before softmax:
    ``softmax((K - max(K)) / std(K))``.  ``standardize=False`` implements the
    simplified ``softmax(K / temperature)`` form often shown in diagrams.
    The class only creates weights; downstream experiments deliberately retain
    the same z-score/linear fusion operator as every other router.
    """

    def __init__(self, temperature=1.0, standardize=True, epsilon=1e-12):
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = float(temperature)
        self.standardize = bool(standardize)
        self.epsilon = float(epsilon)

    def logits(self, target_fingerprint):
        if not isinstance(target_fingerprint, ShiftFingerprint):
            raise TypeError("target_fingerprint must be a ShiftFingerprint")
        values = target_fingerprint.ks_values
        if not np.all(np.isfinite(values)):
            raise ValueError("KS values must be finite")
        if self.standardize:
            scale = float(np.std(values, ddof=0))
            if scale <= self.epsilon:
                return np.zeros(3, dtype=np.float64)
            values = (values - np.max(values)) / scale
        return values / self.temperature

    def weights(self, target_fingerprint):
        return _softmax(self.logits(target_fingerprint))

    def decision(self, target_fingerprint):
        return {
            "regime": "DIRECT_KS",
            "weights": self.weights(target_fingerprint),
            "direct_logits": self.logits(target_fingerprint),
            "temperature": self.temperature,
            "standardize_ks": self.standardize,
        }


class SourceCalibratedSoftRouter:
    """Prior-free continuous hierarchy from relative and joint shift.

    Cut points and robust scales are fitted only on source fingerprints.  The
    resulting hierarchy is differentiable in the target fingerprint and never
    references the historical 2:1:2 weights:

    ``p_den = sigmoid((Delta - c_delta) / scale_delta)``
    ``p_base = sigmoid((J - c_joint) / scale_joint)``
    ``w = ((1-p_den)*p_base, p_den, (1-p_den)*(1-p_base))``.
    """

    def __init__(self, scale_floor=1e-3):
        if scale_floor <= 0:
            raise ValueError("scale_floor must be positive")
        self.scale_floor = float(scale_floor)
        self.fitted_ = False

    def fit(self, source_fingerprints):
        sources = list(source_fingerprints)
        if len(sources) < 4 or any(
            not isinstance(item, ShiftFingerprint) for item in sources
        ):
            raise ValueError("at least four ShiftFingerprint sources are required")
        density_values = [item.density_advantage for item in sources]
        (
            self.density_gap_threshold_,
            self.density_gap_half_width_,
        ) = _largest_gap_calibration(density_values)
        non_density = [
            item for item in sources
            if item.density_advantage <= self.density_gap_threshold_
        ]
        if len(non_density) < 2:
            raise ValueError("source fingerprints cannot define the BASE/TSFM gap")
        graph_values = [item.joint_graph_shift for item in non_density]
        (
            self.graph_shift_threshold_,
            self.graph_gap_half_width_,
        ) = _largest_gap_calibration(graph_values)
        self.density_scale_ = _robust_scale(density_values, self.scale_floor)
        self.graph_shift_scale_ = _robust_scale(graph_values, self.scale_floor)
        self.fitted_ = True
        return self

    def probabilities(self, target_fingerprint):
        if not self.fitted_:
            raise RuntimeError("fit must be called before probabilities")
        if not isinstance(target_fingerprint, ShiftFingerprint):
            raise TypeError("target_fingerprint must be a ShiftFingerprint")
        density_logit = (
            target_fingerprint.density_advantage
            - self.density_gap_threshold_
        ) / self.density_scale_
        graph_logit = (
            target_fingerprint.joint_graph_shift
            - self.graph_shift_threshold_
        ) / self.graph_shift_scale_
        return _sigmoid(density_logit), _sigmoid(graph_logit)

    def weights(self, target_fingerprint):
        p_den, p_base = self.probabilities(target_fingerprint)
        weights = np.asarray(
            (
                (1.0 - p_den) * p_base,
                p_den,
                (1.0 - p_den) * (1.0 - p_base),
            ),
            dtype=np.float64,
        )
        return weights / np.sum(weights)

    def decision(self, target_fingerprint):
        p_den, p_base = self.probabilities(target_fingerprint)
        weights = self.weights(target_fingerprint)
        return {
            "regime": max(VIEW_INDEX, key=lambda name: weights[VIEW_INDEX[name]]),
            "weights": weights,
            "prob_den": p_den,
            "prob_base_given_not_den": p_base,
            "density_gap_threshold": self.density_gap_threshold_,
            "graph_shift_threshold": self.graph_shift_threshold_,
            "density_scale": self.density_scale_,
            "graph_shift_scale": self.graph_shift_scale_,
        }


class PriorFreeContinuousRouter:
    """Confidence-gated correction of direct KS evidence, with no fixed prior.

    The target-only DCASE weights provide the initial simplex point. Relative
    BASE/DEN shift and joint graph shift infer a complementary specialist using
    source-held-out cut points.  A label-free confidence, computed from cut-point
    margin and unit-level routing agreement, moves continuously from the direct
    weights toward that specialist.  No 2:1:2 vector is read or referenced.
    """

    def __init__(
        self,
        use_joint_shift=True,
        use_stability=True,
        use_evidence_agreement=True,
    ):
        self.use_joint_shift = bool(use_joint_shift)
        self.use_stability = bool(use_stability)
        self.use_evidence_agreement = bool(use_evidence_agreement)
        self.direct_router = DirectKSSoftmaxRouter(standardize=True)
        self.fitted_ = False

    def fit(self, source_fingerprints):
        sources = list(source_fingerprints)
        if len(sources) < 4 or any(
            not isinstance(item, ShiftFingerprint) for item in sources
        ):
            raise ValueError("at least four ShiftFingerprint sources are required")
        density_values = np.asarray(
            [item.density_advantage for item in sources], dtype=np.float64
        )
        (
            self.density_gap_threshold_,
            self.density_gap_half_width_,
        ) = _largest_gap_calibration(density_values)
        non_density = [
            item for item in sources
            if item.density_advantage <= self.density_gap_threshold_
        ]
        if len(non_density) < 2:
            raise ValueError("source fingerprints cannot define the BASE/TSFM gap")
        graph_values = np.asarray(
            [item.joint_graph_shift for item in non_density], dtype=np.float64
        )
        (
            self.graph_shift_threshold_,
            self.graph_gap_half_width_,
        ) = _largest_gap_calibration(graph_values)
        self.density_range_ = max(float(np.ptp(density_values)), EPS)
        self.graph_shift_range_ = max(float(np.ptp(graph_values)), EPS)
        # Finite-source Laplace shrinkage keeps every weight in the simplex
        # interior. With n independent source domains, confidence cannot exceed
        # n/(n+1), avoiding an unjustified one-hot claim from a small meta-set.
        self.max_confidence_ = float(len(sources) / (len(sources) + 1.0))
        self.fitted_ = True
        return self

    def predict_regime(self, target_fingerprint):
        if not self.fitted_:
            raise RuntimeError("fit must be called before predict_regime")
        if not isinstance(target_fingerprint, ShiftFingerprint):
            raise TypeError("target_fingerprint must be a ShiftFingerprint")
        if target_fingerprint.density_advantage > self.density_gap_threshold_:
            return "DEN"
        if not self.use_joint_shift:
            return "DIRECT_KS"
        if target_fingerprint.joint_graph_shift > self.graph_shift_threshold_:
            return "BASE"
        return "TSFM"

    def margin_confidence(self, target_fingerprint):
        regime = self.predict_regime(target_fingerprint)
        if regime == "DIRECT_KS":
            return 0.0
        density = min(
            1.0,
            abs(
                target_fingerprint.density_advantage
                - self.density_gap_threshold_
            )
            / max(self.density_gap_half_width_, EPS),
        )
        if regime == "DEN" or not self.use_joint_shift:
            return float(density)
        graph = min(
            1.0,
            abs(
                target_fingerprint.joint_graph_shift
                - self.graph_shift_threshold_
            )
            / max(self.graph_gap_half_width_, EPS),
        )
        return float(min(density, graph))

    def stability_confidence(self, target_fingerprint, unit_fingerprints=None):
        if not self.use_stability or unit_fingerprints is None:
            return 1.0
        units = list(unit_fingerprints)
        if not units:
            raise ValueError("unit_fingerprints must be non-empty when supplied")
        regime = self.predict_regime(target_fingerprint)
        agreement = np.mean(
            [self.predict_regime(item) == regime for item in units], dtype=np.float64
        )
        return float(agreement)

    def confidence_components(self, target_fingerprint, unit_fingerprints=None):
        """Combine gap margin, unit stability, and independent-view agreement."""
        regime = self.predict_regime(target_fingerprint)
        direct = self.direct_router.weights(target_fingerprint)
        margin = self.margin_confidence(target_fingerprint)
        stability = self.stability_confidence(
            target_fingerprint, unit_fingerprints
        )
        base_confidence = float(np.clip(margin * stability, 0.0, 1.0))
        entropy = -float(np.sum(direct * np.log(np.clip(direct, EPS, 1.0))))
        direct_confidence = float(
            np.clip(1.0 - entropy / np.log(len(direct)), 0.0, 1.0)
        )
        direct_regime = tuple(VIEW_INDEX)[int(np.argmax(direct))]
        evidence_agreement = (
            self.use_evidence_agreement and regime == direct_regime
        )
        if evidence_agreement:
            raw_confidence = 1.0 - (
                (1.0 - base_confidence) * (1.0 - direct_confidence)
            )
        else:
            raw_confidence = base_confidence
        return {
            "margin_confidence": margin,
            "stability_confidence": stability,
            "base_route_confidence": base_confidence,
            "direct_entropy_confidence": direct_confidence,
            "evidence_agreement": evidence_agreement,
            "raw_route_confidence": float(raw_confidence),
            "route_confidence": float(
                min(raw_confidence, self.max_confidence_)
            ),
        }

    def weights(self, target_fingerprint, unit_fingerprints=None):
        direct = self.direct_router.weights(target_fingerprint)
        regime = self.predict_regime(target_fingerprint)
        if regime == "DIRECT_KS":
            return direct
        confidence = self.confidence_components(
            target_fingerprint, unit_fingerprints
        )["route_confidence"]
        specialist = np.zeros(3, dtype=np.float64)
        specialist[VIEW_INDEX[regime]] = 1.0
        weights = (1.0 - confidence) * direct + confidence * specialist
        return weights / np.sum(weights)

    def decision(self, target_fingerprint, unit_fingerprints=None):
        regime = self.predict_regime(target_fingerprint)
        confidence = self.confidence_components(
            target_fingerprint, unit_fingerprints
        )
        return {
            "regime": regime,
            "weights": self.weights(target_fingerprint, unit_fingerprints),
            "direct_weights": self.direct_router.weights(target_fingerprint),
            "max_route_confidence": self.max_confidence_,
            **confidence,
            "density_gap_threshold": self.density_gap_threshold_,
            "graph_shift_threshold": self.graph_shift_threshold_,
            "density_range": self.density_range_,
            "graph_shift_range": self.graph_shift_range_,
            "density_gap_half_width": self.density_gap_half_width_,
            "graph_gap_half_width": self.graph_gap_half_width_,
            "uses_joint_shift": self.use_joint_shift,
            "uses_stability": self.use_stability,
            "uses_evidence_agreement": self.use_evidence_agreement,
        }
