import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time

import numpy as np


TIMEDIFF_ARGS = [
    "window_size", "max_steps", "batch_size", "learning_rate", "hidden",
    "num_layers", "model", "bidirectional", "embed_dim", "time_dim",
    "dropout", "timesteps", "gradient_accumulate_every", "ema_decay",
    "random_seed", "freq", "device", "require_gpu", "repo_path", "python_executable",
    "checkpoint_dir", "checkpoint_every",
]
UPSTREAM_COMMIT = "811e22d06ff521008b43fa80374506921d764c6c"


def check_timediff_checkout(repo):
    if not (repo / "models/ETDiff/gaussian_diffusion.py").is_file():
        raise FileNotFoundError("Set GRASYNDA_TIMEDIFF_DIR or place pinned TimeDiff under external/TimeDiff")
    git = ["git", "-C", str(repo)]
    commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if commit != UPSTREAM_COMMIT:
        raise ValueError("TimeDiff checkout differs from the benchmark revision")
    if subprocess.check_output([*git, "diff", "--name-only", "HEAD", "--", "models/ETDiff"], text=True).strip():
        raise ValueError("TimeDiff model files have local modifications")
    return commit


class TimeDiffWrapper:
    def __init__(self, window_size=None, max_steps=700000, batch_size=32,
                 learning_rate=8e-5, hidden=256, num_layers=3, model="lstm",
                 bidirectional=True, embed_dim=64, time_dim=256, dropout=0.0,
                 timesteps=1000, gradient_accumulate_every=2, ema_decay=0.995,
                 random_seed=42, freq=None, device=None, require_gpu=False,
                 repo_path=None, python_executable=None, checkpoint_dir=None, checkpoint_every=100):
        self.params = {key: value for key, value in locals().items() if key != "self"}
        self.repo_path = Path(repo_path or Path(__file__).resolve().parents[1] / "external/TimeDiff")
        self.python_executable = python_executable or sys.executable
        self.metadata_ = None
        self._calls = 0

    def _prepare(self, df):
        import pandas as pd

        if not {"unique_id", "ds", "y"}.issubset(df.columns) or df.empty:
            raise ValueError("TimeDiff requires a nonempty unique_id, ds, y dataframe.")
        if df[["unique_id", "ds", "y"]].isna().any().any():
            raise ValueError("TimeDiff requires complete observations; impute upstream explicitly.")
        if df.duplicated(["unique_id", "ds"]).any():
            raise ValueError("Duplicate timestamps within a series.")
        groups = [g.sort_values("ds") for _, g in df.groupby("unique_id", sort=False)]
        length = self.params["window_size"]
        length = None if length is None else int(length)
        if any(len(g) < 2 for g in groups) or (length is not None and
                (length < 2 or any(len(g) < length for g in groups))):
            raise ValueError("window_size must be >=2 and no longer than the shortest training series.")
        freq = self.params["freq"]
        for group in groups:
            dates = pd.DatetimeIndex(pd.to_datetime(group.ds))
            candidate = freq or (pd.infer_freq(dates) if len(dates) >= 3 else None)
            if candidate is None:
                raise ValueError("Supply freq for short series or ambiguous timestamps.")
            expected = pd.date_range(dates[0], periods=len(dates), freq=candidate)
            if not dates.equals(expected):
                raise ValueError("TimeDiff requires regularly spaced series at one frequency.")
            if freq is None:
                freq = candidate
        values = [g.y.to_numpy(dtype=np.float64) for g in groups]
        if length is not None:
            values = [v[-length:] for v in values]
        if not all(np.isfinite(v).all() for v in values):
            raise ValueError("TimeDiff received nonfinite values.")
        return values, freq

    def transform(self, df):


        import pandas as pd

        values, freq = self._prepare(df)
        config = {k: v for k, v in self.params.items()
                  if k not in {"repo_path", "python_executable", "freq"}}
        config["random_seed"] = int(config["random_seed"]) + self._calls
        config["repo_path"] = str(self.repo_path.resolve())
        if config["checkpoint_dir"] is not None:
            config["checkpoint_dir"] = str(Path(config["checkpoint_dir"]).resolve())
        with tempfile.TemporaryDirectory(prefix="grasynda_timediff_") as directory:
            path = Path(directory)
            np.savez(path / "input.npz", values=np.concatenate(values),
                     lengths=np.asarray([len(v) for v in values], dtype=np.int64))
            (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
            subprocess.run([self.python_executable, str(Path(__file__).resolve()), str(path)], check=True)
            with np.load(path / "output.npz", allow_pickle=False) as output:
                lengths = output["lengths"]
                flat = output["values"]
            if (lengths.ndim != 1 or not np.issubdtype(lengths.dtype, np.integer)
                    or sorted(lengths.tolist()) != sorted(map(len, values))
                    or flat.ndim != 1 or len(flat) != int(lengths.sum())
                    or not np.isfinite(flat).all()):
                raise RuntimeError("TimeDiff returned invalid samples or lengths.")
            synthetic = np.split(flat, np.cumsum(lengths)[:-1])
            self.metadata_ = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        result = pd.concat([pd.DataFrame({"unique_id": f"timediff_{i:06d}",
                                         "ds": pd.date_range("2000-01-01", periods=len(sequence), freq=freq),
                                         "y": sequence})
                            for i, sequence in enumerate(synthetic)], ignore_index=True)
        self._calls += 1
        return result


def group_draws_by_length(lengths, indices):

    groups = {}
    for index in indices:
        groups.setdefault(int(lengths[index]), []).append(int(index))
    return groups


def _run_worker(directory):
    import torch
    try:
        from ema_pytorch import EMA
        import torchcde
    except ImportError as exc:
        raise RuntimeError("Install torchcde and ema-pytorch from requirements.txt in the worker Python environment.") from exc

    path = Path(directory)
    cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
    repo = Path(cfg["repo_path"])
    commit = check_timediff_checkout(repo)
    sys.path.insert(0, str(repo))
    from models.ETDiff.blocks import RNN
    from models.ETDiff.gaussian_diffusion import GaussianDiffusion

    for name in ("max_steps", "batch_size", "hidden", "num_layers", "time_dim", "timesteps", "gradient_accumulate_every"):
        if int(cfg[name]) < 1:
            raise ValueError(f"{name} must be positive.")
    if cfg["embed_dim"] < 4 or cfg["embed_dim"] % 2:
        raise ValueError("embed_dim must be even and at least 4.")
    if cfg["learning_rate"] <= 0 or not 0 <= cfg["ema_decay"] < 1:
        raise ValueError("Invalid learning rate or EMA decay.")
    device = torch.device(cfg["device"] or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    if cfg["require_gpu"] and device.type != "cuda":
        raise RuntimeError("TimeDiff requires CUDA for this configuration.")
    seed = int(cfg["random_seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    with np.load(path / "input.npz", allow_pickle=False) as payload:
        raw, lengths = payload["values"], payload["lengths"]
    if (raw.ndim != 1 or lengths.ndim != 1 or len(lengths) == 0
            or not np.issubdtype(lengths.dtype, np.integer) or np.any(lengths < 2)
            or int(lengths.sum()) != len(raw) or not np.isfinite(raw).all()):
        raise ValueError("Invalid packed TimeDiff training data.")
    lower, upper = float(raw.min()), float(raw.max())
    span = upper - lower
    if not np.isfinite(span):
        raise ValueError("Training value range exceeds finite floating-point limits.")
    scaled = (raw - lower) / span if span else np.full_like(raw, 0.5)
    data = [torch.tensor(v, dtype=torch.float32).unsqueeze(0)
            for v in np.split(scaled, np.cumsum(lengths)[:-1])]
    model = RNN(input_channels=1, hidden_channels=cfg["hidden"], output_channels=1,
                layers=cfg["num_layers"], model=cfg["model"], dropout=cfg["dropout"],
                bidirectional=cfg["bidirectional"], self_condition=False,
                embed_dim=cfg["embed_dim"], time_dim=cfg["time_dim"])
    diffusion = GaussianDiffusion(model, seq_length=int(lengths[0]), channels=1,
                                  timesteps=cfg["timesteps"], auto_normalize=True).to(device)
    optimizer = torch.optim.Adam(diffusion.parameters(), lr=cfg["learning_rate"], betas=(0.9, 0.99))
    ema = EMA(diffusion, beta=cfg["ema_decay"], update_every=10).to(device)


    train_rng = np.random.default_rng(seed)
    length_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    checkpoint = None
    identity_config = {k: v for k, v in cfg.items() if k not in {"checkpoint_dir", "checkpoint_every", "repo_path"}}
    identity = hashlib.sha256(json.dumps(identity_config, sort_keys=True).encode()
                              + raw.tobytes() + lengths.tobytes()
                              + Path(__file__).read_bytes()
                              + str(torch.__version__).encode()).hexdigest()
    if int(cfg.get("checkpoint_every", 100)) < 1:
        raise ValueError("checkpoint_every must be positive")
    if cfg.get("checkpoint_dir"):
        checkpoint = Path(cfg["checkpoint_dir"]) / "checkpoint.pt"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
    start_step, previous_seconds = 0, 0.0
    samples = [None] * len(data)
    output_lengths = length_rng.permutation(lengths)
    step_losses = []
    if checkpoint is not None and checkpoint.exists():

        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["identity"] != identity:
            raise RuntimeError("Checkpoint data, settings or worker code differ; use a new checkpoint directory.")
        diffusion.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        ema.load_state_dict(saved["ema"])
        start_step, previous_seconds = saved["step"], saved["training_seconds"]
        step_losses = saved["losses"]
        samples = [None if s is None else s.numpy() for s in saved["samples"]]
        output_lengths = saved["output_lengths"].numpy()
        train_rng.bit_generator.state = saved["train_rng"]
        random.setstate(saved["python_rng"])
        name, keys, pos, has_gaussian, gaussian = saved["numpy_rng"]
        np.random.set_state((name, keys.numpy().astype(np.uint32), pos, has_gaussian, gaussian))
        torch.set_rng_state(saved["torch_rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state_all([s.cpu() for s in saved["cuda_rng"]])
        print(f"Resuming TimeDiff at step {start_step}/{cfg['max_steps']}; "
              f"{sum(s is not None for s in samples)}/{len(samples)} samples saved", flush=True)

    def save_checkpoint(step, elapsed):
        if checkpoint is None:
            return
        name, keys, pos, has_gaussian, gaussian = np.random.get_state()
        payload = {"identity": identity, "step": step, "training_seconds": elapsed,
                   "model": diffusion.state_dict(), "optimizer": optimizer.state_dict(),
                   "ema": ema.state_dict(), "train_rng": train_rng.bit_generator.state,
                   "python_rng": random.getstate(),
                   "numpy_rng": (name, torch.as_tensor(keys.astype(np.int64)), pos, has_gaussian, gaussian),
                   "torch_rng": torch.get_rng_state(),
                   "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                   "losses": step_losses,
                   "samples": [None if part is None else torch.from_numpy(part) for part in samples],
                   "output_lengths": torch.from_numpy(output_lengths)}
        temporary = checkpoint.with_suffix(".tmp")
        with temporary.open("wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, checkpoint)

    diffusion.train()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    training_start = time.perf_counter()
    for step in range(start_step, cfg["max_steps"]):
        step_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        for _ in range(cfg["gradient_accumulate_every"]):
            indices = train_rng.integers(0, len(data), size=cfg["batch_size"])
            for length, members in group_draws_by_length(lengths, indices).items():
                batch = torch.stack([data[i] for i in members]).to(device)


                diffusion.seq_length = length
                weight = len(members) / cfg["batch_size"]
                loss = diffusion(batch) * weight / cfg["gradient_accumulate_every"]
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite TimeDiff loss.")
                loss.backward()
                step_loss += float(loss.detach().cpu())
        torch.nn.utils.clip_grad_norm_(diffusion.parameters(), 1.0)
        optimizer.step()
        ema.update()
        if step == 0 or step == cfg["max_steps"] - 1:
            step_losses.append({"step": step + 1, "loss": step_loss})
        if step == 0 or (step + 1) % 100 == 0 or step == cfg["max_steps"] - 1:
            print(f"TimeDiff step {step + 1}/{cfg['max_steps']}: loss={step_loss:.6f}, "
                  f"training elapsed={time.perf_counter() - training_start:.1f}s", flush=True)
        if (step + 1) % cfg.get("checkpoint_every", 100) == 0 or step == cfg["max_steps"] - 1:
            save_checkpoint(step + 1, previous_seconds + time.perf_counter() - training_start)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    training_seconds = previous_seconds + time.perf_counter() - training_start
    ema.ema_model.eval()
    with torch.no_grad():
        for length, positions in group_draws_by_length(output_lengths, range(len(data))).items():
            for start in range(0, len(positions), cfg["batch_size"]):
                selected = positions[start:start + cfg["batch_size"]]
                selected = [position for position in selected if samples[position] is None]
                if not selected:
                    continue

                generated = ema.ema_model.p_sample_loop((len(selected), 1, length)).cpu().numpy()
                for position, sample in zip(selected, generated):
                    samples[position] = sample[0].astype(np.float64) * span + lower
                save_checkpoint(cfg["max_steps"], training_seconds)
                print(f"TimeDiff generation: {sum(s is not None for s in samples)}/{len(samples)} saved", flush=True)
    np.savez(path / "output.npz", values=np.concatenate(samples), lengths=output_lengths)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    metadata = dict(upstream_commit=commit, diffusion="gaussian", optimizer_steps=cfg["max_steps"],
                    torch_version=str(torch.__version__), accelerator=device.type,
                    output_lengths=output_lengths.tolist(), recorded_losses=step_losses)
    (path / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    _run_worker(sys.argv[1])
