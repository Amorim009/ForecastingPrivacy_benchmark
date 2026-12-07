from contextlib import contextmanager
from functools import lru_cache
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import tempfile


ROOT = Path(__file__).resolve().parents[1]
CONFIG = Path(__file__).resolve().parent / "config"
OUTPUT = ROOT / "output"
PAPER_SETTINGS = CONFIG / "paper_settings.json"
COHORTS = CONFIG / "cohorts.json"
CANDIDATES = CONFIG / "forecaster_candidates.json"
GENERATOR_DEFAULTS = CONFIG / "generator_defaults.json"
DATASETS = (
    ("Gluonts", "m1_monthly"), ("Gluonts", "m1_quarterly"), ("M3", "Monthly"),
    ("M3", "Quarterly"), ("NN3", "Monthly"), ("Tourism", "Monthly"),
    ("Tourism", "Quarterly"),
)
LABELS = dict(zip(DATASETS, ("M1-M", "M1-Q", "M3-M", "M3-Q", "NN3-M", "T-M", "T-Q")))
REPORT_ORDER = ("M3-M", "M3-Q", "T-M", "T-Q", "M1-M", "M1-Q", "NN3-M")
GENERATORS = (
    "Grasynda", "SeasonalMBB", "Jittering", "Scaling", "MagnitudeWarping",
    "TimeWarping", "DBA", "TSMixup", "TimeVAE", "TSDiff", "TimeDiff",
)
METHODS = ("Original", *GENERATORS[:-1], "LPA", "FPA", "TimeDiff")
STEPS = {"NHITS": 1000, "PatchTST": 5000}
SEED = 42


@lru_cache(maxsize=2)
def runtime_environment(accelerator):
    import torch

    packages = ("torch", "pytorch-lightning", "lightning", "tensorflow", "keras",
                "numpy", "pandas", "scipy", "scikit-learn", "neuralforecast", "gluonts",
                "metaforecast", "datasetsforecast", "ema-pytorch", "torchcde")
    return {"python": platform.python_version(), "platform": platform.system(),
            "accelerator": accelerator, "torch_cuda": torch.version.cuda,
            "cuda_capability": list(torch.cuda.get_device_capability()) if accelerator == "gpu" else None,
            "packages": {name: version(name) for name in packages}}


def read(path):
    return path.read_text(encoding="utf-8")


def read_json(path):
    return json.loads(read(path))


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def source_hash():
    sources = {}
    for folder in ("experiments", "src", "utils"):
        for path in (ROOT / folder).rglob("*.py"):
            sources[path.relative_to(ROOT).as_posix()] = hashlib.sha256(
                read(path).encode("utf-8")
            ).hexdigest()
    return digest(sources)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def stable_int(*parts):
    return int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


@contextmanager
def atomic_file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_json(path, value):
    with atomic_file(path) as temporary:
        temporary.write_bytes((json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())


def freeze(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Existing output belongs to a different experiment: {path.name}")
    else:
        save_json(path, value)


@contextmanager
def task_lock(folder):
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / "running.lock"
    with lock.open("x", encoding="utf-8"):
        pass
    try:
        yield
    finally:
        lock.unlink()


def save_csv(path, frame, *, compressed=False):
    with atomic_file(path) as temporary:
        frame.to_csv(temporary, index=False, float_format="%.17g",
                     compression="gzip" if compressed else None)


def load_release(path):
    import pandas as pd

    return pd.read_csv(path, compression="gzip", dtype={"unique_id": str},
                       parse_dates=["ds"], float_precision="round_trip")


def frame_hash(frame):
    import pandas as pd

    return hashlib.sha256(pd.util.hash_pandas_object(frame, index=True).values.tobytes()).hexdigest()


def sorted_frame(frame):
    return (frame.assign(unique_id=frame.unique_id.astype(str))
            .sort_values(["unique_id", "ds"]).reset_index(drop=True))


def validate_frame(frame, expected_count=None, minimum_length=2):
    import numpy as np

    columns = ["unique_id", "ds", "y"]
    if frame.empty or frame[columns].isna().any().any() or not np.isfinite(frame.y).all():
        raise ValueError("Empty release or nonfinite observations")
    if frame.duplicated(["unique_id", "ds"]).any():
        raise ValueError("Duplicate series timestamps")
    sizes = frame.groupby("unique_id").size()
    if expected_count is not None and len(sizes) != expected_count:
        raise ValueError(f"Expected {expected_count} series, got {len(sizes)}")
    if sizes.min() < minimum_length:
        raise ValueError(f"A series is shorter than {minimum_length} observations")


def split(frame, horizon):
    from utils.load_data.base import LoadDataset

    train, test = (sorted_frame(part) for part in LoadDataset.train_test_split(frame, horizon))
    validate_frame(train)
    validate_frame(test, minimum_length=horizon)
    if set(train.unique_id) != set(test.unique_id) or not test.groupby("unique_id").size().eq(horizon).all():
        raise ValueError("Missing or incomplete holdout")
    if not train.groupby("unique_id").ds.max().lt(test.groupby("unique_id").ds.min()).all():
        raise ValueError("Temporal partitions overlap")
    return train, test


def load_target(dataset, group):
    from .inputs import check_files
    from utils.load_data.config import DATASETS as LOADERS

    check_files(dataset=dataset)
    monthly = "monthly" in group.lower()
    loader = LOADERS[dataset]
    frame = loader.load_data(group)
    freq = loader.frequency_pd[group]
    horizon = 12 if monthly else 4
    seasonality = 12 if monthly else 4
    return sorted_frame(frame), horizon, 2 * seasonality, str(freq), seasonality


def paper_split(dataset, group):
    frame, h, lags, freq, period = load_target(dataset, group)
    train, test = split(frame, h)
    observed = {"horizon": h, "input_size": lags, "frequency": freq, "seasonality": period,
                "train_sha256": frame_hash(train), "test_sha256": frame_hash(test)}
    frozen = read_json(COHORTS)
    key = f"{dataset}_{group}"
    if observed != frozen["expected_datasets"][key]:
        raise ValueError(f"Paper split fingerprint differs for {key}")
    validate_frame(train, frozen["expected_series"][key])
    return train, test, observed


def validation_split(dataset, group):
    train, _, dims = paper_split(dataset, group)
    context, validation = split(train, dims["horizon"])
    return train, context, validation, dims


def paper_table(rows, metric, controls, *, mia=False):
    import numpy as np

    values = rows.pivot(index="Method", columns="Dataset", values=metric).loc[:, list(REPORT_ORDER)]
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError(f"Incomplete or invalid {metric} table")
    shown = values.round(3)
    evaluated = values.loc[~values.index.isin(controls)]
    ranking = (evaluated - 0.5).abs() if mia else evaluated
    ranks = ranking.rank(ascending=mia, method="average").mean(axis=1)
    if mia:
        shown["Avg. AUC"] = values.mean(axis=1).round(3)
    shown["Average_Rank"] = ranks.round(2)
    order = list(ranks.sort_values(kind="stable").index)
    controls = [name for name in controls if name in shown.index]
    return shown.loc[order + controls if mia else controls + order].reset_index()
