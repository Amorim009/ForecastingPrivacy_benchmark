import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import MIA, forecast_benchmark
from .common import (
    DATASETS, LABELS, OUTPUT, SEED, add_privacy_ranks, digest, frame_hash, load_release,
    paper_split, read_json, save_csv, source_hash, validate_frame,
)
from .distance import compute, load_series_matrix


def distance_for_task(task, manifest_hash, real, forecasts):
    folder = forecast_benchmark.task_dir(forecasts, task)
    cfg = read_json(folder / "config.json")
    result = read_json(folder / "result.json")
    method = task["Method"]
    if (cfg["task"] != task or cfg["selection_sha256"] != manifest_hash or cfg["train_sha256"] != frame_hash(real)
            or cfg["source_sha256"] != source_hash()
            or result["task"] != task or result["status"] != "complete"):
        raise ValueError(f"Forecasting provenance differs for {task['Dataset']}/{method}")
    release, release_hash = real, None
    if method != "Original":
        release = load_release(folder / "release.csv.gz")
        validate_frame(release, real.unique_id.nunique())
        release_hash = frame_hash(release)
        if release_hash != result["release_sha256"]:
            raise ValueError(f"Release differs from the forecast input for {method}")
    return compute(real, release), release_hash


def distance_tables(tasks, manifest_hash, forecasts, output):
    rows = []
    environments = set()
    for dataset, group in DATASETS:
        real, _, _ = paper_split(dataset, group)
        label = LABELS[(dataset, group)]
        for task in tasks:
            if (task["Dataset"], task["Group"]) != (dataset, group):
                continue
            config = read_json(forecast_benchmark.task_dir(forecasts, task) / "config.json")
            environments.add(digest(config["environment"]))
            scores, release_hash = distance_for_task(task, manifest_hash, real, forecasts)
            rows.append({"Dataset": label, "Method": task["Method"], **scores,
                         "Release_SHA256": release_hash})
        matrix, length = load_series_matrix(real)
        center, scale = matrix.mean(axis=0), matrix.std(axis=0)
        noise = np.random.default_rng(SEED).normal(center, np.where(scale == 0, 1, scale), matrix.shape)
        control = real.groupby("unique_id", sort=True).tail(length).copy()
        control["y"] = noise.ravel()
        rows.append({"Dataset": label, "Method": "Random Noise", **compute(real, control),
                     "Release_SHA256": frame_hash(control)})
    if len(environments) != 1:
        raise ValueError("Mixed release runtime environments")
    frame = pd.DataFrame(rows)
    for metric in ("DCR", "NNDR"):
        add_privacy_ranks(frame, f"{metric}_Mean", ("Original", "Random Noise"))
    save_csv(output / "distance_results.csv", frame)


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--plan", action="store_true")
    action.add_argument("--distance", action="store_true")
    action.add_argument("--mia-run", type=int, metavar="TASK")
    action.add_argument("--summarize-mia", action="store_true")
    parser.add_argument("--forecasts", type=Path, default=forecast_benchmark.DEFAULT_OUTPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT / "privacy")
    parser.add_argument("--accelerator", choices=["cpu", "gpu"], default="gpu")
    parser.add_argument("--forecaster-selection", type=Path, default=forecast_benchmark.DEFAULT_FORECASTER_SELECTION)
    parser.add_argument("--generator-selection", type=Path, default=forecast_benchmark.DEFAULT_GENERATOR_SELECTION)
    args = parser.parse_args()
    manifest = forecast_benchmark.settings()
    if not args.plan:
        if not (args.forecaster_selection.is_file() and args.generator_selection.is_file()):
            parser.error("completed forecaster and generator validation selections required")
        manifest = forecast_benchmark.selected_settings(manifest, args.forecaster_selection, args.generator_selection)
    tasks = forecast_benchmark.plan(manifest)
    shadow = {task["index"]: task for task in tasks if task["Method"] != "Original"}
    if args.plan:
        print(json.dumps({"distance_tasks": len(tasks), "mia_tasks": list(shadow.values()),
                          "pool": MIA.POOL_SIZE, "shadow_size": MIA.SHADOW_SIZE, "targets": MIA.TARGET_COUNT,
                          "train_releases": MIA.TRAIN_RELEASES, "eval_releases": MIA.EVAL_RELEASES}, indent=2))
    elif args.distance:
        distance_tables(tasks, manifest["selection_sha256"], args.forecasts, args.output)
    elif args.mia_run is None:
        if not args.summarize_mia:
            distance_tables(tasks, manifest["selection_sha256"], args.forecasts, args.output)
            for task in shadow.values():
                MIA.mia_run(task, manifest, args.output, args.accelerator)
        MIA.mia_summarize(list(shadow.values()), args.output, manifest["selection_sha256"])
    else:
        if args.mia_run not in shadow:
            parser.error("Choose a non-Original task from --plan")
        MIA.mia_run(shadow[args.mia_run], manifest, args.output, args.accelerator)


if __name__ == "__main__":
    main()
