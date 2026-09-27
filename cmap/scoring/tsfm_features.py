"""Frozen Chronos-T5 window embeddings used by the TSFM score view.

Each channel is encoded independently. Token embeddings are mean pooled and
then aggregated across channels by mean and standard deviation, yielding the
paper's 1024-dimensional window representation.
"""

from __future__ import annotations

import numpy as np

from cmap.paper_config import CHRONOS_MODEL_ID, CHRONOS_REVISION

_pipeline = None
_model_id = CHRONOS_MODEL_ID
_revision = CHRONOS_REVISION
_device = "auto"
_window_batch = 64


def configure(model_id=CHRONOS_MODEL_ID, revision=CHRONOS_REVISION,
              device="auto", window_batch=64):
    """Configure the lazy Chronos loader before the first embedding call."""
    global _pipeline, _model_id, _revision, _device, _window_batch
    if _pipeline is not None:
        raise RuntimeError("Chronos is already loaded; configure it before embedding")
    _model_id = model_id
    _revision = revision or None
    _device = device
    _window_batch = int(window_batch)


def _resolved_device():
    import torch

    if _device != "auto":
        return _device
    return "cuda" if torch.cuda.is_available() else "cpu"


def pipeline():
    """Load the pinned model on first use."""
    global _pipeline
    if _pipeline is None:
        import torch
        from chronos import ChronosPipeline

        kwargs = {
            "device_map": _resolved_device(),
            "torch_dtype": torch.float32,
        }
        if _revision:
            kwargs["revision"] = _revision
        _pipeline = ChronosPipeline.from_pretrained(_model_id, **kwargs)
    return _pipeline


def embed_windows(windows):
    """Embed ``(n_windows, lookback, channels)`` into ``(n_windows, 1024)``."""
    import torch

    wins = np.asarray(windows, dtype=np.float32)
    if wins.ndim != 3:
        raise ValueError(f"expected a 3-D window array, got shape {wins.shape}")
    n, lookback, channels = wins.shape
    out = np.empty((n, 1024), dtype=np.float32)
    for start in range(0, n, _window_batch):
        chunk = wins[start:start + _window_batch]
        batch = len(chunk)
        series = torch.from_numpy(
            np.ascontiguousarray(chunk.transpose(0, 2, 1).reshape(batch * channels, lookback))
        ).float()
        with torch.inference_mode():
            embedding, _ = pipeline().embed(series)
            pooled = embedding.mean(dim=1).float().cpu().numpy()
        pooled = pooled.reshape(batch, channels, -1)
        if pooled.shape[-1] != 512:
            raise RuntimeError(
                f"expected Chronos hidden size 512, got {pooled.shape[-1]}; "
                "use the pinned chronos-t5-small revision"
            )
        out[start:start + batch, :512] = pooled.mean(axis=1)
        out[start:start + batch, 512:] = pooled.std(axis=1)
    return np.nan_to_num(out, copy=False)

