from typing import List, Sequence, Tuple

import numpy as np
from scipy.spatial.distance import cdist
import pandas as pd


def load_series_as_lists(df: pd.DataFrame) -> Tuple[List[np.ndarray], List[str]]:
    series_list = []
    series_ids = []
    for uid, group_df in df.groupby("unique_id", sort=False):
        values = group_df.sort_values("ds")["y"].to_numpy(dtype=float)
        series_list.append(values)
        series_ids.append(uid)
    return series_list, series_ids


def truncate_to_length(series_list: Sequence[np.ndarray], length: int) -> np.ndarray:
    return np.asarray([series[-length:] for series in series_list], dtype=float)


def load_series_matrix(df: pd.DataFrame) -> Tuple[np.ndarray, int]:
    series_list, _ = load_series_as_lists(df)
    common_len = int(np.min([len(series) for series in series_list]))
    if common_len <= 1:
        raise ValueError(f"Common truncation length too small: {common_len}")
    return truncate_to_length(series_list, common_len), common_len


def zscore_with_real_reference(real_matrix: np.ndarray, candidate_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean = real_matrix.mean(axis=0, keepdims=True)
    std = real_matrix.std(axis=0, keepdims=True)
    std = np.where(std == 0, 1.0, std)
    return (real_matrix - mean) / std, (candidate_matrix - mean) / std


def finite_mean(values):
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if finite.size else float("nan")


def compute(real, release, *, length=None):
    real_series, _ = load_series_as_lists(real)
    released_series, _ = load_series_as_lists(release)
    common_length = min(map(len, [*real_series, *released_series]))
    if length is None:
        length = common_length
    if not 2 <= length <= common_length or len(real_series) < 2:
        raise ValueError("DCR/NNDR require at least two originals and a common suffix of length two")
    real_matrix, release_matrix = zscore_with_real_reference(
        truncate_to_length(real_series, length), truncate_to_length(released_series, length),
    )
    distances = cdist(release_matrix, real_matrix, metric="euclidean")
    nearest = np.partition(distances, kth=1, axis=1)[:, :2]
    first, second = nearest[:, 0], nearest[:, 1]
    ratios = np.divide(first, second, out=np.full_like(first, np.nan), where=second > 0)
    return {
        "DCR_Mean": float(first.mean()), "NNDR_Mean": finite_mean(ratios),
        "NNDR_Valid_Count": int(np.isfinite(ratios).sum()),
        "NNDR_Undefined_Count": int(np.isnan(ratios).sum()), "Common_Length": length,
    }
