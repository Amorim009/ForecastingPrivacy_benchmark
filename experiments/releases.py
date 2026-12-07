import os
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.timediff_wrapper import TIMEDIFF_ARGS, TimeDiffWrapper
from .common import ROOT, stable_int, validate_frame


SYNTH_METHODS_ARGS = {
    "TimeDiff": TIMEDIFF_ARGS,
    "SeasonalMBB": ["seas_period", "log", "max_samples_in_stl"],
    "Jittering": ["sigma"],
    "Scaling": ["sigma"],
    "MagnitudeWarping": ["sigma", "knot"],
    "TimeWarping": ["sigma", "knot"],
    "DBA": ["max_n_uids", "dirichlet_alpha", "max_iter"],
    "TSMixup": ["max_n_uids", "max_len", "min_len", "dirichlet_alpha"],
    "TimeVAE": [
        "seas_period",
        "window_size",
        "latent_dim",
        "reconstruction_wt",
        "max_epochs",
        "device",
        "require_gpu",
    ],
    "TSDiff": [
        "window_size",
        "max_epochs",
        "max_steps",
        "batch_size",
        "num_batches_per_epoch",
        "learning_rate",
        "context_length",
        "prediction_length",
        "transform_mode",
        "clip_scaled",
        "freq",
        "diffusion_config",
        "normalization",
        "restore_scale",
        "clip_to_observed_range",
        "use_lags",
        "use_features",
        "use_length_bucketing",
        "max_length_ratio_per_bucket",
        "min_bucket_size",
        "max_buckets",
        "preserve_train_size",
        "max_samples_per_uid",
        "show_progress",
        "device",
        "require_gpu",
    ],
}


def normalize_params(params: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(params)
    if "dba_iter" in out:
        out["max_iter"] = out.pop("dba_iter")

    int_like = {
        "knot",
        "max_samples_in_stl",
        "max_n_uids",
        "latent_dim",
        "max_epochs",
        "max_iter",
        "n_quantiles",
        "ensemble_size",
        "num_batches_per_epoch",
        "batch_size",
        "context_length",
        "prediction_length",
    }
    for key in int_like:
        if key in out and out[key] is not None:
            out[key] = int(round(float(out[key])))
    return out


def tsdiff_fixed_params(freq_int: int, horizon: int, n_lags: int) -> Dict[str, Any]:


    context_length = int(max(horizon * 2, freq_int, n_lags + horizon))
    prediction_length = int(horizon)
    return {
        "window_size": context_length + prediction_length,
        "context_length": context_length,
        "prediction_length": prediction_length,
        "transform_mode": "sample",
        "normalization": "mean",
        "restore_scale": True,
        "clip_to_observed_range": True,
        "use_lags": False,
        "use_features": False,
        "clip_scaled": False,
        "preserve_train_size": True,
        "max_samples_per_uid": 8,
        "show_progress": False,
    }


def laplace_noise(rng: np.random.Generator, size, scale: float) -> np.ndarray:
    if scale <= 0:
        return np.zeros(size, dtype=float)
    return rng.laplace(loc=0.0, scale=scale, size=size)


def sequence_l1_sensitivity(series_len: int, per_timestamp_sensitivity: float) -> float:
    return float(series_len) * float(per_timestamp_sensitivity)


def sequence_l2_sensitivity(series_len: int, per_timestamp_sensitivity: float) -> float:
    return float(np.sqrt(float(series_len)) * float(per_timestamp_sensitivity))


def lpa_noise_scale(series_len: int, per_timestamp_sensitivity: float, epsilon: float) -> float:
    return sequence_l1_sensitivity(series_len, per_timestamp_sensitivity) / max(epsilon, 1e-12)


def fpa_noise_scale(series_len: int, fourier_k: int, per_timestamp_sensitivity: float, epsilon: float) -> float:


    delta2 = sequence_l2_sensitivity(series_len, per_timestamp_sensitivity)
    return float(np.sqrt(2.0 * float(fourier_k)) * delta2 / max(epsilon, 1e-12))

def timediff_path():
    return Path(os.environ.get("GRASYNDA_TIMEDIFF_DIR", ROOT / "external" / "TimeDiff")).resolve()


def clipping_bounds(reference):
    lower, upper = reference.y.quantile([0.01, 0.99])
    if upper <= lower:
        lower, upper = reference.y.min(), reference.y.max()
    return float(lower), float(upper if upper > lower else lower + 1.0)


def anonymize(frame, method, seed, *, reference=None):

    epsilon = 1.0
    lower, upper = clipping_bounds(frame if reference is None else reference)
    sensitivity = upper - lower
    rows = []
    for uid, series in frame.groupby("unique_id", sort=False):
        ordered = series.sort_values("ds").copy()
        values = np.clip(ordered.y.to_numpy(dtype=float), lower, upper)
        rng = np.random.default_rng(stable_int(seed, method, epsilon, uid))
        if method == "LPA":
            scale = lpa_noise_scale(len(values), sensitivity, epsilon)
            result = values + laplace_noise(rng, values.shape, scale)
        elif method == "FPA":
            coefficients = np.fft.rfft(values, norm="ortho")
            k = min(30, len(coefficients))
            scale = fpa_noise_scale(len(values), k, sensitivity, epsilon)
            noisy = np.zeros_like(coefficients)
            noisy[:k] = (coefficients[:k].real + laplace_noise(rng, (k,), scale)
                         + 1j * (coefficients[:k].imag + laplace_noise(rng, (k,), scale)))
            result = np.fft.irfft(noisy, n=len(values), norm="ortho")
        else:
            raise ValueError(f"Unknown anonymization baseline: {method}")
        ordered["y"] = np.clip(result, lower, upper)
        rows.append(ordered)
    return pd.concat(rows, ignore_index=True)


def generator_constructor(method):
    if method == "TimeDiff":
        return TimeDiffWrapper
    if method == "TimeVAE":
        from src.timevae_wrapper_gpu import TimeVAEWrapper
        return TimeVAEWrapper
    if method == "TSDiff":
        from src.tsdiff_wrapper_gpu import TSDiffWrapper
        return TSDiffWrapper

    from metaforecast import synth

    return getattr(synth, method)


def anonymize_ids(frame):
    ids = {uid: f"released_{i:06d}" for i, uid in enumerate(frame.unique_id.unique())}
    return frame.assign(unique_id=frame.unique_id.map(ids))


def generate(train, method, varied, dimensions, seed, accelerator, *,
             mia_reference=None, checkpoint=None, effective=None):
    from .fit_forecaster import set_seed
    from .common import sorted_frame

    set_seed(seed)
    if method == "Original":
        return train.copy()
    if method in {"LPA", "FPA"}:
        if effective is not None:
            effective.update(epsilon=1.0, clipping_quantiles=[0.01, 0.99])
            if method == "FPA":
                effective["maximum_fourier_coefficients"] = 30
        return anonymize_ids(anonymize(train, method, seed, reference=mia_reference))

    period = dimensions["seasonality"]
    horizon = dimensions["horizon"]
    lengths = train.groupby("unique_id").size()
    if method == "Grasynda":
        from src.grasynda_unified import GrasyndaUnified

        params = {"period": period, "graph_type": "quantile", **normalize_params(varied)}
        generator = GrasyndaUnified(**params)
    else:
        params = {
            "seas_period": period, "freq": dimensions["frequency"],
            "max_n_uids": max(2, int(round(np.log(max(len(lengths), 2)), 0))),
            "max_len": int(lengths.max()), "min_len": int(lengths.min()),
            "max_steps": 1000, "prediction_length": horizon,
        }
        if method in {"TSDiff", "TimeDiff"}:
            params.update(device="cpu" if accelerator == "cpu" else "cuda:0",
                          require_gpu=accelerator == "gpu", random_seed=seed)
        if method == "TSDiff":
            params.update(tsdiff_fixed_params(period, horizon, dimensions["input_size"]))
            params.update(window_size=None, context_length=None, preserve_train_size=False,
                          max_samples_per_uid=1, random_seed=seed, max_steps=None)
            if mia_reference is not None:
                length = int(lengths.min())
                if length - horizon < dimensions["input_size"]:
                    raise ValueError("TSDiff MIA context is shorter than the dataset input window")
                params.update(window_size=length, context_length=length - horizon)
        if method == "TimeDiff":
            params.update(max_steps=1000, timesteps=1000, batch_size=32, window_size=None,
                          repo_path=str(timediff_path()), checkpoint_dir=checkpoint)
        if method == "TimeVAE":
            import tensorflow as tf

            tf.random.set_seed(seed)
            for device in tf.config.list_physical_devices("GPU"):
                if not tf.config.experimental.get_memory_growth(device):
                    tf.config.experimental.set_memory_growth(device, True)
            params.update(window_size=None, random_seed=seed,
                          device="gpu" if accelerator == "gpu" and tf.config.list_physical_devices("GPU") else "cpu",
                          require_gpu=False)
        params.update(varied)
        params = normalize_params(params)
        if method == "DBA":
            params["max_n_uids"] = min(params["max_n_uids"], len(lengths))
        allowed = set(SYNTH_METHODS_ARGS[method]) | {"random_seed"} if method in {
            "TSDiff", "TimeVAE",
        } else set(SYNTH_METHODS_ARGS[method])
        if set(normalize_params(varied)) - allowed:
            raise ValueError(f"Unsupported {method} parameters: {sorted(set(normalize_params(varied)) - allowed)}")
        params = {key: value for key, value in params.items() if key in allowed}
        generator = generator_constructor(method)(**params)
    if effective is not None:
        effective.update({k: v for k, v in params.items() if k not in {"repo_path", "checkpoint_dir", "python_executable"}})
    generated = generator.transform(train.copy())
    release = sorted_frame(generated.loc[~generated.unique_id.isin(train.unique_id)])
    validate_frame(release, len(lengths))
    return anonymize_ids(release)
