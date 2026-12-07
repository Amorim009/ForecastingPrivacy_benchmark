import numpy as np
import pandas as pd
import tensorflow as tf

from src.timevae.timevae import TimeVAE


class MaskedGlobalMinMaxScaler:
    def __init__(self):
        self.mini = None
        self.range = None

    def fit(self, data: np.ndarray, mask: np.ndarray):
        n, t, f = data.shape
        d2 = data.reshape(-1, f)
        m = mask.reshape(-1) > 0
        if not np.any(m):
            raise ValueError("Cannot fit TimeVAE scaler: mask has no observed values.")
        self.mini = np.min(d2[m], axis=0, keepdims=True).astype(np.float32)
        self.range = (
            np.max(d2[m], axis=0, keepdims=True).astype(np.float32) - self.mini
        )
        self.range[self.range < 1e-7] = 1.0
        return self

    def fit_transform(self, data: np.ndarray, mask: np.ndarray) -> np.ndarray:
        self.fit(data, mask)
        return self.transform(data, mask)

    def transform(self, data: np.ndarray, mask: np.ndarray) -> np.ndarray:
        n, t, f = data.shape
        d2 = data.reshape(-1, f).astype(np.float32)
        out = np.zeros_like(d2, dtype=np.float32)
        m = mask.reshape(-1) > 0
        out[m] = (d2[m] - self.mini) / self.range
        return out.reshape(n, t, f)

    def inverse_transform(self, data: np.ndarray, mask: np.ndarray) -> np.ndarray:
        n, t, f = data.shape
        d2 = data.reshape(-1, f).astype(np.float32)
        out = np.zeros_like(d2, dtype=np.float32)
        m = mask.reshape(-1) > 0
        out[m] = d2[m] * self.range + self.mini
        return out.reshape(n, t, f)


class TimeVAEWrapper:
    def __init__(
        self,
        latent_dim=8,
        hidden_layer_sizes=None,
        reconstruction_wt=3.0,
        batch_size=16,
        max_epochs=100,
        window_size=None,
        seas_period=None,
        trend_poly=0,
        custom_seas=None,
        use_residual_conn=True,
        enable_length_bucketing=True,
        max_length_ratio_per_bucket=1.35,
        min_bucket_size=24,
        max_buckets=6,
        random_seed=42,
        device="auto",
        require_gpu=False,
    ):
        if hidden_layer_sizes is None:
            hidden_layer_sizes = [50, 100, 200]

        self.latent_dim = latent_dim
        self.hidden_layer_sizes = hidden_layer_sizes
        self.reconstruction_wt = reconstruction_wt
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.window_size = None if window_size in (None, 0) else int(window_size)
        self.seas_period = seas_period
        self.trend_poly = int(trend_poly)
        self.custom_seas = custom_seas
        self.use_residual_conn = bool(use_residual_conn)
        self.enable_length_bucketing = bool(enable_length_bucketing)
        self.max_length_ratio_per_bucket = float(max_length_ratio_per_bucket)
        self.min_bucket_size = int(min_bucket_size)
        self.max_buckets = int(max_buckets)
        self.random_seed = int(random_seed)
        self.device = device
        self.require_gpu = bool(require_gpu)

        self.vae_model = None
        self.scaler = MaskedGlobalMinMaxScaler()
        self._transform_calls = 0

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        call_id = self._transform_calls
        self._transform_calls += 1

        print(f"[TimeVAE] Starting with {df['unique_id'].nunique()} series")
        lengths_by_uid = df.groupby("unique_id").size().sort_index()
        buckets = self._build_length_buckets(lengths_by_uid)
        bucket_sizes = [len(bucket) for bucket in buckets]
        print(
            f"[TimeVAE] Using {len(buckets)} length bucket(s): "
            + ", ".join(str(size) for size in bucket_sizes)
        )

        synth_parts = []
        for bucket_id, bucket_uids in enumerate(buckets):
            bucket_df = df[df["unique_id"].isin(bucket_uids)].copy()
            synth_parts.append(
                self._transform_bucket(
                    df=bucket_df,
                    call_id=call_id,
                    bucket_id=bucket_id,
                )
            )

        synthetic_df = pd.concat(synth_parts, ignore_index=True)
        print(
            f"[TimeVAE] Complete! Generated {synthetic_df['unique_id'].nunique()} series"
        )
        return synthetic_df

    def _transform_bucket(self, df: pd.DataFrame, call_id: int, bucket_id: int) -> pd.DataFrame:
        uids = sorted(df["unique_id"].unique())
        (
            data_3d,
            mask_3d,
            seq_len,
            original_dates_per_series,
            original_lengths,
        ) = self._df_to_3d_array(df, uids)
        print(
            f"[TimeVAE] bucket={bucket_id} series={len(uids)} "
            f"shape={data_3d.shape} seq_len={seq_len}"
        )

        self.scaler = MaskedGlobalMinMaxScaler()
        scaled_3d = self.scaler.fit_transform(data_3d, mask_3d)
        scaled_3d = scaled_3d * mask_3d

        device = self._resolve_device()
        print(f"[TimeVAE] device={device}")

        seed = (self.random_seed + call_id + bucket_id) % (2 ** 32)
        tf.keras.utils.set_random_seed(seed)
        with tf.device(device):
            self.vae_model = TimeVAE(
                seq_len=seq_len, feat_dim=1, batch_size=self.batch_size,
                latent_dim=self.latent_dim, hidden_layer_sizes=self.hidden_layer_sizes,
                reconstruction_wt=self.reconstruction_wt, trend_poly=self.trend_poly,
                custom_seas=self._resolve_custom_seas(), use_residual_conn=self.use_residual_conn,
            )
            self.vae_model.compile(optimizer=tf.keras.optimizers.Adam())
            self.vae_model.fit(scaled_3d, epochs=self.max_epochs, batch_size=self.batch_size,
                               sample_weight=mask_3d[..., 0], verbose=0)
            mean, log_variance, _ = self.vae_model.encoder(scaled_3d, training=False)
            noise = np.random.default_rng(seed).standard_normal(mean.shape).astype(np.float32)
            latent = mean + tf.exp(0.5 * log_variance) * noise
            variants = self.vae_model.decoder(latent, training=False)

        synthetic_3d = self.scaler.inverse_transform(np.asarray(variants), mask_3d) * mask_3d

        return self._3d_array_to_df(
            synthetic_3d,
            uids,
            original_dates_per_series,
            original_lengths,
            suffix=f"timevae_{call_id}",
        )

    def _resolve_device(self) -> str:
        requested = "auto" if self.device is None else str(self.device).strip()
        requested_lower = requested.lower()
        gpu_devices = tf.config.list_physical_devices("GPU")

        if requested_lower == "auto":
            resolved = "/GPU:0" if gpu_devices else "/CPU:0"
        elif requested_lower in {"gpu", "cuda", "cuda:0", "/gpu:0"}:
            resolved = "/GPU:0"
        elif requested_lower in {"cpu", "/cpu:0"}:
            resolved = "/CPU:0"
        elif requested_lower.startswith("cuda:"):
            resolved = f"/GPU:{requested_lower.split(':', 1)[1]}"
        elif requested_lower.startswith("/gpu:"):
            resolved = f"/GPU:{requested_lower.split(':', 1)[1]}"
        elif requested_lower.startswith("/cpu:"):
            resolved = f"/CPU:{requested_lower.split(':', 1)[1]}"
        else:
            resolved = requested

        if resolved.startswith("/GPU:") and not gpu_devices:
            if self.require_gpu or requested_lower != "auto":
                raise RuntimeError(
                    "TimeVAE requested GPU execution, but TensorFlow does not detect a GPU."
                )
            return "/CPU:0"

        return resolved

    def _df_to_3d_array(self, df: pd.DataFrame, uids: list[str]):
        grouped = df.groupby("unique_id")
        series_lengths = grouped.size()
        seq_len = (
            int(self.window_size)
            if self.window_size is not None
            else int(series_lengths.max())
        )

        n_series = len(uids)
        array_3d = np.zeros((n_series, seq_len, 1), dtype=np.float32)
        mask_3d = np.zeros((n_series, seq_len, 1), dtype=np.float32)
        original_dates_per_series = []
        original_lengths = np.zeros(n_series, dtype=np.int64)

        for i, uid in enumerate(uids):
            group = grouped.get_group(uid).sort_values("ds")
            values = group["y"].to_numpy(dtype=np.float32)
            dates = pd.to_datetime(group["ds"]).reset_index(drop=True)

            if len(values) > seq_len:
                values = values[-seq_len:]
                dates = dates.iloc[-seq_len:].reset_index(drop=True)

            n = len(values)
            array_3d[i, :n, 0] = values
            mask_3d[i, :n, 0] = 1.0
            original_dates_per_series.append(dates)
            original_lengths[i] = n

        return array_3d, mask_3d, seq_len, original_dates_per_series, original_lengths

    def _resolve_custom_seas(self):
        if self.custom_seas is not None:
            return self.custom_seas
        if self.seas_period is None:
            return None
        try:
            period = int(self.seas_period)
        except Exception:
            return None
        if period > 1:
            return [(period, 1)]
        return None

    def _build_length_buckets(self, lengths_by_uid: pd.Series):
        items = sorted(
            ((str(uid), int(length)) for uid, length in lengths_by_uid.items()),
            key=lambda item: item[1],
        )
        if not items:
            return []

        if (not self.enable_length_bucketing) or len(items) <= self.min_bucket_size:
            return [[uid for uid, _ in items]]

        global_ratio = items[-1][1] / max(1, items[0][1])
        if global_ratio <= self.max_length_ratio_per_bucket:
            return [[uid for uid, _ in items]]

        buckets = []
        current = []
        cur_min = None
        cur_max = None

        for uid, length in items:
            next_min = length if cur_min is None else min(cur_min, length)
            next_max = length if cur_max is None else max(cur_max, length)
            next_ratio = next_max / max(1, next_min)

            if current and next_ratio > self.max_length_ratio_per_bucket and len(current) >= self.min_bucket_size:
                buckets.append(current)
                current = [(uid, length)]
                cur_min = length
                cur_max = length
            else:
                current.append((uid, length))
                cur_min = next_min
                cur_max = next_max

        if current:
            buckets.append(current)

        buckets = self._merge_small_buckets(buckets)

        while len(buckets) > self.max_buckets:
            best_idx = None
            best_ratio = None
            for i in range(len(buckets) - 1):
                merged = buckets[i] + buckets[i + 1]
                merged_lengths = [length for _, length in merged]
                ratio = max(merged_lengths) / max(1, min(merged_lengths))
                if best_ratio is None or ratio < best_ratio:
                    best_ratio = ratio
                    best_idx = i
            buckets[best_idx] = buckets[best_idx] + buckets[best_idx + 1]
            del buckets[best_idx + 1]

        return [[uid for uid, _ in bucket] for bucket in buckets]

    def _merge_small_buckets(self, buckets):
        if len(buckets) <= 1:
            return buckets

        buckets = [list(bucket) for bucket in buckets]
        changed = True
        while changed and len(buckets) > 1:
            changed = False
            for idx, bucket in enumerate(list(buckets)):
                if len(bucket) >= self.min_bucket_size:
                    continue

                candidates = []
                if idx > 0:
                    merged = buckets[idx - 1] + bucket
                    lengths = [length for _, length in merged]
                    candidates.append((max(lengths) / max(1, min(lengths)), idx - 1))
                if idx < len(buckets) - 1:
                    merged = bucket + buckets[idx + 1]
                    lengths = [length for _, length in merged]
                    candidates.append((max(lengths) / max(1, min(lengths)), idx))

                if not candidates:
                    continue

                _, merge_idx = min(candidates, key=lambda item: item[0])
                buckets[merge_idx] = buckets[merge_idx] + buckets[merge_idx + 1]
                del buckets[merge_idx + 1]
                changed = True
                break

        return buckets

    def _3d_array_to_df(
        self,
        array_3d: np.ndarray,
        uids: list[str],
        original_dates_per_series: list[pd.Series],
        original_lengths: np.ndarray,
        suffix: str,
    ) -> pd.DataFrame:
        dfs = []
        for i, uid in enumerate(uids):
            n = int(original_lengths[i])
            values = array_3d[i, :n, 0]
            dates = pd.to_datetime(original_dates_per_series[i]).iloc[:n]
            dfs.append(
                pd.DataFrame(
                    {
                        "unique_id": f"{uid}_{suffix}",
                        "ds": dates.to_numpy(),
                        "y": values,
                    }
                )
            )
        return pd.concat(dfs, ignore_index=True)
