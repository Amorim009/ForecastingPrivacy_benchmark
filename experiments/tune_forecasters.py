import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from .common import (
    CANDIDATES, COHORTS, DATASETS, OUTPUT, STEPS, digest, file_hash, frame_hash, freeze,
    read_json, runtime_environment, save_csv, save_json, source_hash, task_lock, validation_split,
)
from .forecaster_space import build_manifest, settings_for, task
from .fit_forecaster import fit_mase


def run_trial(index, candidates, output, accelerator):
    model, entry, (dataset, group) = task(index, candidates)
    train, context, validation, dims = validation_split(dataset, group)
    settings = settings_for(model, entry, dims["input_size"], dims["seasonality"], dims["horizon"])
    folder = output / model / f"{dataset}_{group}" / entry["name"]
    config = {"index": index, "model": model, "candidate": entry["name"],
              "dataset": f"{dataset}_{group}", "settings": settings, "environment": runtime_environment(accelerator),
              "candidate_sha256": file_hash(CANDIDATES), "source_sha256": source_hash(),
              "context_sha256": frame_hash(context), "validation_sha256": frame_hash(validation)}
    with task_lock(folder):
        freeze(folder / "config.json", config)
        result = folder / "result.json"
        if not result.exists():
            score = fit_mase(model, train, context, validation, dims, settings, accelerator, folder)
            save_json(result, {**score, **config})
        print(json.dumps(read_json(result)))


def select_candidates(trials):
    selected = {model: {} for model in STEPS}
    winners = trials.sort_values(["MASE", "index"]).drop_duplicates(["model", "dataset"])
    for row in winners.itertuples(index=False):
        selected[row.model][row.dataset] = row.candidate
    return selected


def summarize(candidates, output):
    import pandas as pd

    rows, missing, environments = [], [], set()
    partitions = {}
    candidates_hash, code_hash = file_hash(CANDIDATES), source_hash()
    for index in range(560):
        model, entry, (dataset, group) = task(index, candidates)
        key = f"{dataset}_{group}"
        path = output / model / key / entry["name"] / "result.json"
        if not path.exists():
            missing.append(index)
            continue
        result = read_json(path)
        if (result["index"] != index or result["candidate_sha256"] != candidates_hash
                or result["source_sha256"] != code_hash or result["actual_optimizer_steps"] != STEPS[model]
                or result["model"] != model or result["dataset"] != key
                or result["candidate"] != entry["name"] or not 0 <= result["MASE"] < float("inf")):
            raise ValueError(f"Mixed validation results for task {index}")
        if key not in partitions:
            _, context, targets, dims = validation_split(dataset, group)
            partitions[key] = frame_hash(context), frame_hash(targets), dims
        context_hash, validation_hash, dims = partitions[key]
        expected = settings_for(model, entry, dims["input_size"], dims["seasonality"], dims["horizon"])
        if ((result["context_sha256"], result["validation_sha256"]) != (context_hash, validation_hash)
                or result["settings"] != expected):
            raise ValueError("Invalid forecaster split fingerprints")
        environments.add(digest(result["environment"]))
        rows.append({**result, "accelerator": result["environment"]["accelerator"]})
    if rows:
        frame = pd.DataFrame(rows)
        if len(environments) != 1:
            raise ValueError("Mixed forecaster runtime environments")
        results = output / "validation_results.csv"
        save_csv(results, frame.drop(columns=["settings", "environment"]))
        if not missing:
            freeze(output / "selection_per_dataset.json", {"selected": select_candidates(frame),
                   "phase": "original_validation", "completed": 560,
                   "manifest_sha256": candidates_hash, "cohort_sha256": file_hash(COHORTS),
                   "source_sha256": code_hash, "trials_sha256": file_hash(results)})
    print(json.dumps({"completed": len(rows), "planned": 560, "missing": missing}))


def load_validation_selection(path):
    import pandas as pd

    record = read_json(path)
    candidates = read_json(CANDIDATES)
    results = (path.parent / "validation_results.csv").read_bytes()
    if (record.get("phase") != "original_validation" or record["completed"] != 560
            or record["manifest_sha256"] != file_hash(CANDIDATES)
            or record["cohort_sha256"] != file_hash(COHORTS) or record["source_sha256"] != source_hash()
            or record["trials_sha256"] != sha256(results).hexdigest()):
        raise ValueError("Invalid forecaster validation selection")

    trials = pd.read_csv(BytesIO(results), dtype={"MASE": float}, float_precision="round_trip")
    columns = ["index", "model", "dataset", "candidate"]
    observed = list(trials.sort_values("index")[columns].itertuples(index=False, name=None))
    expected = []
    for index in range(560):
        model, entry, (dataset, group) = task(index, candidates)
        expected.append((index, model, f"{dataset}_{group}", entry["name"]))
    if observed != expected or not trials.MASE.between(0, float("inf"), inclusive="left").all():
        raise ValueError("Invalid forecaster validation trials")
    if record["selected"] != select_candidates(trials):
        raise ValueError("Forecaster selection differs from the validation minimum")
    return record


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--plan", action="store_true")
    action.add_argument("--run", type=int, metavar="TASK")
    action.add_argument("--summarize", action="store_true")
    parser.add_argument("--accelerator", choices=["cpu", "gpu"], default="gpu")
    parser.add_argument("--output", type=Path, default=OUTPUT / "forecaster_tuning")
    args = parser.parse_args()
    candidates = read_json(CANDIDATES)
    generated = build_manifest()
    generated["datasets"] = [list(pair) for pair in DATASETS]
    if generated != candidates:
        raise ValueError("Source and frozen Appendix B search space differ")
    if args.plan:
        print(json.dumps([task(i, candidates) for i in range(560)], indent=2))
    elif args.run is None:
        if not args.summarize:
            for index in range(560):
                run_trial(index, candidates, args.output, args.accelerator)
        summarize(candidates, args.output)
    else:
        if not 0 <= args.run < 560:
            parser.error("Task must be between 0 and 559")
        run_trial(args.run, candidates, args.output, args.accelerator)


if __name__ == "__main__":
    main()
