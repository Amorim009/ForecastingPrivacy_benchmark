from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from . import forecast_benchmark
from .common import (
    DATASETS, LABELS, SEED, digest, frame_hash, freeze, paper_split, paper_table,
    read_json, runtime_environment, save_csv, save_json, source_hash, split,
    stable_int, task_lock, validate_frame,
)
from .generate_series import generate


CONTROLS = ("OriginalBaseline", "GaussianReference")
POOL_SIZE, SHADOW_SIZE, TARGET_COUNT = 64, 32, 6
TRAIN_RELEASES, EVAL_RELEASES = 20, 40


def subset_uids(df: pd.DataFrame, uids: Iterable[str]) -> pd.DataFrame:
    return df[df["unique_id"].astype(str).isin(set(map(str, uids)))].copy().reset_index(drop=True)


def records(df: pd.DataFrame) -> list[dict]:
    output = []
    for uid, group in df.groupby("unique_id", sort=False):
        ordered = group.sort_values("ds")
        output.append({
            "uid": str(uid),
            "values": ordered["y"].to_numpy(dtype=float),
            "length": len(ordered),
        })
    if not output:
        raise ValueError("A release contains no time series.")
    return output


def series_descriptors(values: np.ndarray, period: int) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError('Cannot extract features from non-finite values.')
    x = np.arange(len(finite), dtype=float)
    slope = float(np.polyfit(x, finite, 1)[0]) if len(finite) > 1 else 0.0
    diff = np.diff(finite)

    def autocorrelation(lag: int) -> float:
        if len(finite) <= lag:
            return 0.0
        left = finite[:-lag] - np.mean(finite[:-lag])
        right = finite[lag:] - np.mean(finite[lag:])
        denominator = np.linalg.norm(left) * np.linalg.norm(right)
        return float(np.dot(left, right) / denominator) if denominator > 1e-12 else 0.0

    centered = finite - np.mean(finite)
    power = np.abs(np.fft.rfft(centered)) ** 2
    total_power = float(power[1:].sum()) if len(power) > 1 else 0.0
    seasonal_index = int(round(len(finite) / period)) if period > 0 else 0
    seasonal_power = float(power[seasonal_index]) if 0 < seasonal_index < len(power) else 0.0
    return np.asarray([
        np.mean(finite), np.std(finite), np.quantile(finite, 0.10),
        np.quantile(finite, 0.50), np.quantile(finite, 0.90), slope,
        np.mean(diff) if len(diff) else 0.0, np.std(diff) if len(diff) else 0.0,
        autocorrelation(1), autocorrelation(period),
        seasonal_power / total_power if total_power > 1e-12 else 0.0,
    ], dtype=float)


def standardized(values: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (values - mean) / np.where(std > 1e-12, std, 1.0)


def correlation_distance(matrix: np.ndarray, target: np.ndarray) -> np.ndarray:
    left = matrix - matrix.mean(axis=1, keepdims=True)
    right = target - target.mean()
    denominator = np.linalg.norm(left, axis=1) * np.linalg.norm(right)
    correlation = np.divide(left @ right, denominator, out=np.zeros(len(left)), where=denominator > 1e-12)
    return 1.0 - correlation


def distance_summary(prefix: str, distances: np.ndarray) -> dict[str, float]:
    distances = np.asarray(distances, dtype=float)
    distances = distances[np.isfinite(distances)]
    if not len(distances):
        return {f"{prefix}_{name}": np.nan for name in ("min", "mean3", "median", "mean", "std")}
    closest = np.partition(distances, min(2, len(distances) - 1))[: min(3, len(distances))]
    return {
        f"{prefix}_min": float(np.min(distances)),
        f"{prefix}_mean3": float(np.mean(closest)),
        f"{prefix}_median": float(np.median(distances)),
        f"{prefix}_mean": float(np.mean(distances)),
        f"{prefix}_std": float(np.std(distances)),
    }


def build_reference_state(target: dict, background: Sequence[dict], period: int) -> dict:
    descriptors = np.vstack([series_descriptors(row["values"], period) for row in background])
    desc_mean = descriptors.mean(axis=0)
    desc_std = descriptors.std(axis=0)
    state = {
        "period": period,
        "descriptor_mean": desc_mean,
        "descriptor_std": desc_std,
        "target_descriptor": standardized(series_descriptors(target["values"], period), desc_mean, desc_std),
        "suffix": {},
    }
    for seasons in (1, 2):
        length = period * seasons
        eligible = [row["values"][-length:] for row in background if len(row["values"]) >= length]
        if len(target["values"]) < length or not eligible:
            continue
        matrix = np.vstack(eligible)
        mean = matrix.mean(axis=0)
        std = matrix.std(axis=0)
        state["suffix"][seasons] = {
            "length": length,
            "mean": mean,
            "std": std,
            "target": standardized(target["values"][-length:], mean, std),
        }
    return state


def extract_features(released_df: pd.DataFrame, state: dict) -> dict[str, float]:
    released = records(released_df)
    period = state["period"]
    release_descriptors = np.vstack([series_descriptors(row["values"], period) for row in released])
    release_descriptors = standardized(
        release_descriptors,
        state["descriptor_mean"],
        state["descriptor_std"],
    )
    descriptor_distances = np.linalg.norm(
        release_descriptors - state["target_descriptor"].reshape(1, -1),
        axis=1,
    )
    features = distance_summary("value_descriptor", descriptor_distances)

    for seasons in (1, 2):
        suffix_state = state["suffix"].get(seasons)
        prefix = f"value_suffix{seasons}"
        if suffix_state is None:
            features.update(distance_summary(f"{prefix}_euclidean", np.asarray([])))
            features.update(distance_summary(f"{prefix}_correlation", np.asarray([])))
            continue
        length = suffix_state["length"]
        eligible = [row["values"][-length:] for row in released if row["length"] >= length]
        if not eligible:
            features.update(distance_summary(f"{prefix}_euclidean", np.asarray([])))
            features.update(distance_summary(f"{prefix}_correlation", np.asarray([])))
            continue
        matrix = standardized(np.vstack(eligible), suffix_state["mean"], suffix_state["std"])
        euclidean = np.linalg.norm(matrix - suffix_state["target"].reshape(1, -1), axis=1)
        correlation = correlation_distance(matrix, suffix_state["target"])
        features.update(distance_summary(f"{prefix}_euclidean", euclidean))
        features.update(distance_summary(f"{prefix}_correlation", correlation))
    return features


def prepare_matrix(frame: pd.DataFrame, columns: Sequence[str], train_mask: np.ndarray):
    clean = frame.replace([np.inf, -np.inf], np.nan).copy()
    for column in columns:
        train_values = clean.loc[train_mask, column].dropna()
        fill = float(train_values.median()) if len(train_values) else 0.0
        clean[column] = clean[column].fillna(fill)
    return clean[list(columns)].to_numpy(dtype=float)


def gaussian_release(train_size: int, reference_df: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    templates = list(reference_df.groupby("unique_id", sort=False))
    indexes = rng.choice(len(templates), size=train_size, replace=train_size > len(templates))
    mean = float(reference_df["y"].mean())
    std = max(float(reference_df["y"].std()), 1.0)
    output = []
    for release_index, template_index in enumerate(indexes):
        _, template = templates[int(template_index)]
        generated = template.sort_values("ds").copy()
        generated["unique_id"] = f"gaussian_{release_index:06d}"
        generated["y"] = rng.normal(mean, std, len(generated))
        output.append(generated)
    return pd.concat(output, ignore_index=True)


def mia_pool(dataset, group):
    frame, test, cohort = paper_split(dataset, group)
    frame = pd.concat([frame, test], ignore_index=True)
    period = cohort["seasonality"]
    horizon = 12 if period == 12 else 8
    lags = cohort["input_size"]
    train, _ = split(frame, horizon)
    window = 36 if period == 12 else 24
    lengths = train.groupby("unique_id").size()
    eligible = sorted(lengths[lengths >= window].index)
    if len(eligible) < POOL_SIZE:
        raise ValueError(f"{dataset}/{group} does not have {POOL_SIZE} eligible series")
    rng = np.random.default_rng(stable_int(SEED, dataset, group, "fast_pool"))
    chosen = sorted(rng.choice(eligible, size=POOL_SIZE, replace=False).tolist())
    frequency = "MS" if period == 12 else "QE"
    dates = pd.date_range("2000-01-01" if period == 12 else "2000-03-31",
                          periods=window, freq=frequency)
    blocks = [series.tail(window).assign(ds=dates)
              for _, series in subset_uids(train, chosen).groupby("unique_id", sort=True)]
    pool = pd.concat(blocks, ignore_index=True)
    rng = np.random.default_rng(stable_int(SEED, dataset, group, "targets"))
    targets = rng.choice(pool.unique_id.unique(), size=TARGET_COUNT, replace=False).tolist()
    dims = {"horizon": horizon, "input_size": lags, "seasonality": period, "frequency": frequency}
    return pool, targets, dates, dims


def games(pool, dataset, group, target):
    other = [uid for uid in pool.unique_id.unique() if uid != target]
    for stage, count in (("attack_train", TRAIN_RELEASES), ("attack_eval", EVAL_RELEASES)):
        for pair in range(count // 2):
            seed = stable_int(SEED, dataset, group, target, stage, pair)
            rng = np.random.default_rng(seed)
            replacement = rng.choice(other)
            background = rng.choice([uid for uid in other if uid != replacement],
                                    size=SHADOW_SIZE - 1, replace=False)
            yield stage, pair, seed, background.tolist(), str(replacement)


def release_features(pool, shadow, method, params, dates, dims, seed, accelerator, state):
    if method == "OriginalBaseline":
        release = shadow
    elif method == "GaussianReference":
        release = gaussian_release(SHADOW_SIZE, pool, seed)
    else:
        release = generate(shadow, method, params, dims, seed, accelerator, mia_reference=pool)
    validate_frame(release, SHADOW_SIZE, minimum_length=len(dates))
    blocks = []
    for index, (_, series) in enumerate(release.groupby("unique_id", sort=False)):
        series = series.sort_values("ds")
        if not pd.DatetimeIndex(series.ds).equals(dates):
            raise ValueError("A shadow release changed the common record calendar")
        blocks.append(series.assign(unique_id=f"released_{index:06d}"))
    return extract_features(pd.concat(blocks, ignore_index=True), state)


def attack_target(pool, target, dates, dims, task, method, accelerator):
    dataset, group = task["Dataset"], task["Group"]
    original = {row["uid"]: row for row in records(pool)}
    reference_state = build_reference_state(original[target], [v for k, v in original.items() if k != target],
                                           dims["seasonality"])
    alias = f"{method}__benchmark" if method not in {*CONTROLS, "LPA", "FPA"} else method
    epsilon = 1.0 if method in {"LPA", "FPA"} else None
    features = []
    for stage, _, seed, background, replacement in games(pool, dataset, group, target):
        for member in (1, 0):
            shadow = subset_uids(pool, [*background, target if member else replacement])
            release_seed = stable_int(seed, alias, epsilon, "generation", member)
            params = task["Parameters"] if method == task["Method"] else {}
            row = release_features(pool, shadow, method, params, dates, dims, release_seed,
                                   accelerator, reference_state)
            features.append({**row, "Split": stage, "Is_Member": member})
    frame = pd.DataFrame(features)
    training = frame.Split.eq("attack_train").to_numpy()
    values = sorted(column for column in frame if column.startswith("value_"))
    matrix = prepare_matrix(frame, values, training)
    labels = frame.Is_Member.to_numpy()
    model = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=SEED, n_jobs=1)
    model.fit(matrix[training], labels[training])
    auc = roc_auc_score(labels[~training], model.predict_proba(matrix[~training])[:, 1])
    return float(auc)


def mia_run(task, manifest, output, accelerator):
    dataset, group, method = (task[key] for key in ("Dataset", "Group", "Method"))
    if method == "TimeDiff":
        forecast_benchmark.check_timediff(manifest)
    pool, targets, dates, dims = mia_pool(dataset, group)
    key = f"{dataset}_{group}"
    for arm in (*CONTROLS, method):
        folder = output / "mia" / key / arm
        config = {"source_sha256": source_hash(), "selection_sha256": manifest["selection_sha256"],
                  "pool_sha256": frame_hash(pool), "targets_sha256": digest(targets),
                  "environment": runtime_environment(accelerator), "method": arm,
                  "parameters": {} if arm in CONTROLS else task["Parameters"]}
        with task_lock(folder):
            freeze(folder / "config.json", config)
            for i, target in enumerate(targets):
                path = folder / f"target_{i+1}.json"
                if path.exists():
                    continue
                auc = attack_target(pool, target, dates, dims, task, arm, accelerator)
                save_json(path, {"Target": i + 1, "AUC": auc, "identity": digest(config)})
                print(f"{key}/{arm}, target {i+1}: AUC={auc:.4f}", flush=True)


def mia_summarize(tasks, output, selection_hash):
    rows = []
    methods = [(d, g, arm) for d, g in DATASETS for arm in CONTROLS]
    methods.extend((task["Dataset"], task["Group"], task["Method"]) for task in tasks)
    datasets = {}
    for dataset, group, arm in methods:
        folder = output / "mia" / f"{dataset}_{group}" / arm
        config = read_json(folder / "config.json")
        if config["source_sha256"] != source_hash() or config["selection_sha256"] != selection_hash:
            raise ValueError(f"Mixed MIA settings for {dataset}/{group}/{arm}")
        identity = (config["pool_sha256"], config["targets_sha256"], digest(config["environment"]))
        if datasets.setdefault((dataset, group), identity) != identity:
            raise ValueError(f"Different MIA pools, targets, or accelerators for {dataset}/{group}")
        for i in range(TARGET_COUNT):
            result = read_json(folder / f"target_{i+1}.json")
            if (result["identity"] != digest(config) or result["Target"] != i + 1
                    or not 0 <= result["AUC"] <= 1):
                raise ValueError(f"Mixed MIA results for {dataset}/{group}/{arm}")
            rows.append({"Dataset": LABELS[(dataset, group)], "Method": arm,
                         "Target": i + 1, "AUC": result["AUC"]})
    frame = pd.DataFrame(rows)
    save_csv(output / "mia_targets.csv", frame)
    means = frame.groupby(["Dataset", "Method"], as_index=False).AUC.mean()
    save_csv(output / "mia_table.csv", paper_table(means, "AUC", CONTROLS, mia=True))
