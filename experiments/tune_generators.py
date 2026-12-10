import argparse
import json
from pathlib import Path

from . import forecast_benchmark
from .common import (
    DATASETS, GENERATORS, OUTPUT, PAPER_SETTINGS, digest, file_hash, frame_hash, freeze, load_release,
    paper_split, read_json, runtime_environment, save_csv, save_json, source_hash, task_lock, validation_split,
)
from .distance import compute
from .fit_forecaster import fit_mase, require_accelerator
from .generator_space import comparison_plan, tradeoff_plan, validation_plan
from .generate_series import generate


def run_trial(task, phase, output, accelerator, forecasters, forecaster_hash):
    require_accelerator(accelerator)
    dataset, group, method = (task[k] for k in ("Dataset", "Group", "Method"))
    if phase == "validation":
        _, train, test, dims = validation_split(dataset, group)
    else:
        train, test, dims = paper_split(dataset, group)
    nhits = forecasters[f"{dataset}_{group}"]["NHITS"]["settings"]
    folder = output / task["Config_ID"]
    config = {"task": task, "phase": phase, "source_sha256": source_hash(),
              "settings_sha256": file_hash(PAPER_SETTINGS), "environment": runtime_environment(accelerator),
              "train_sha256": frame_hash(train), "targets_sha256": frame_hash(test),
              "forecaster_selection_sha256": forecaster_hash, "forecaster_settings": nhits}
    with task_lock(folder):
        freeze(folder / "config.json", config)
        record = folder / "result.json"
        if record.exists():
            print(json.dumps(read_json(record)))
            return
        path = folder / "release.csv.gz"
        if not path.exists():
            effective = {}
            release = generate(train, method, task["Parameters"], dims, task["Seed"], accelerator,
                               checkpoint=str(folder / "timediff_checkpoint") if method == "TimeDiff" else None,
                               effective=effective)
            freeze(folder / "generator_parameters.json", effective)
            save_csv(path, release, compressed=True)
        read_json(folder / "generator_parameters.json")
        release = load_release(path)
        release_hash = frame_hash(release)
        freeze(folder / "release_hash.json", {"sha256": release_hash})
        score = fit_mase("NHITS", release, train, test, dims, nhits, accelerator, folder)
        if phase == "tradeoff":
            score.update(compute(train, release))
        save_json(record, {**task, **score, "config": config, "Release_SHA256": release_hash})
        print(json.dumps(read_json(record)))


def rank_tradeoff(frame):
    import numpy as np
    from scipy.stats import spearmanr

    frame = frame.copy()
    groups = ["Dataset", "Group"]
    if len(frame) != 2870 or not frame.groupby(groups).size().eq(410).all():
        raise ValueError("Trade-off aggregation requires 410 configurations per dataset")
    for metric, ascending in (("MASE", True), ("DCR_Mean", False), ("NNDR_Mean", False)):
        if not np.isfinite(frame[metric]).all():
            raise ValueError(f"Nonfinite {metric} in the trade-off analysis")
        frame[metric + "_rank"] = frame.groupby(groups)[metric].rank(ascending=ascending, method="average")
    frame["Forecast_Score"] = 411 - frame["MASE_rank"]
    frame["Privacy_Score"] = 411 - (frame["DCR_Mean_rank"] + frame["NNDR_Mean_rank"]) / 2
    metrics = ["Forecast_Score", "Privacy_Score"]
    methods = frame.groupby(groups + ["Method"])[metrics].mean().groupby("Method").mean().loc[list(GENERATORS)]
    scores = methods.to_numpy()
    dominates = (scores[:, None] >= scores[None, :]).all(axis=2) & (scores[:, None] > scores[None, :]).any(axis=2)
    methods["Pareto"] = ~dominates.any(axis=0)
    rho, p_value = spearmanr(methods["Forecast_Score"], methods["Privacy_Score"])
    return frame, methods.reset_index(), {"spearman_rho": float(rho), "p_value": float(p_value)}


def load_validation_selection(path, forecaster_hash):
    import pandas as pd

    record = read_json(path)
    tasks = list(validation_plan())
    results = path.parent / "trials.csv"
    if (record.get("phase") != "validation" or record["source_sha256"] != source_hash()
            or record["settings_sha256"] != file_hash(PAPER_SETTINGS)
            or record["plan_sha256"] != digest(tasks) or record["completed"] != len(tasks)
            or record["forecaster_selection_sha256"] != forecaster_hash
            or record["trials_sha256"] != file_hash(results)):
        raise ValueError("Invalid generator validation selection")
    candidates = {task["Config_ID"]: task for task in tasks}
    trials = pd.read_csv(results, dtype={"Config_ID": str}, float_precision="round_trip")
    if len(trials) != len(tasks) or set(trials.Config_ID) != set(candidates):
        raise ValueError("Incomplete generator validation results")
    minima = (trials.sort_values(["MASE", "Config_ID"])
              .drop_duplicates(["Dataset", "Group", "Method"]).set_index(["Dataset", "Group", "Method"]))
    chosen = record["selection"]
    if set(chosen) != {f"{d}_{g}" for d, g in DATASETS}:
        raise ValueError("Incomplete generator validation datasets")
    for dataset, group in DATASETS:
        methods = chosen[f"{dataset}_{group}"]
        if set(methods) != set(GENERATORS):
            raise ValueError("Incomplete generator validation methods")
        for method, winner in methods.items():
            candidate = candidates.get(winner["Config_ID"])
            if candidate is None or any(candidate[k] != winner[k] for k in candidate):
                raise ValueError("Invalid generator validation candidate")
            if (candidate["Dataset"], candidate["Group"], candidate["Method"]) != (dataset, group, method):
                raise ValueError("Invalid generator validation group")
            minimum = minima.loc[dataset, group, method]
            if any(winner[k] != minimum[k] for k in ("Config_ID", "MASE", "scored_series", "undefined_series")):
                raise ValueError("Generator selection differs from the validation minimum")
    return record


def summarize(tasks, phase, output, forecasters, forecaster_hash):
    import pandas as pd

    rows, missing, environments, partition_hashes = [], [], set(), {}
    sources = source_hash()
    manifest = file_hash(PAPER_SETTINGS)
    for index, task in enumerate(tasks):
        path = output / task["Config_ID"] / "result.json"
        if not path.exists():
            missing.append(index)
            continue
        result = read_json(path)
        config = result.pop("config")
        dataset, group = pair = task["Dataset"], task["Group"]
        nhits = forecasters[f"{dataset}_{group}"]["NHITS"]["settings"]
        if (config["task"] != task or config["source_sha256"] != sources or config["phase"] != phase
                or config["settings_sha256"] != manifest or result["actual_optimizer_steps"] != nhits["max_steps"]
                or config["forecaster_selection_sha256"] != forecaster_hash or config["forecaster_settings"] != nhits
                or any(result[k] != value for k, value in task.items())):
            raise ValueError("Mixed generator experiment results")
        if pair not in partition_hashes:
            if phase == "validation":
                _, train, targets, _ = validation_split(*pair)
            else:
                train, targets, _ = paper_split(*pair)
            partition_hashes[pair] = frame_hash(train), frame_hash(targets)
        if (config["train_sha256"], config["targets_sha256"]) != partition_hashes[pair]:
            raise ValueError("Invalid generator split fingerprints")
        if not pd.notna(result["MASE"]) or not 0 <= result["MASE"] < float("inf"):
            raise ValueError("Invalid generator MASE")
        environments.add(digest(config["environment"]))
        rows.append({**result, "Accelerator": config["environment"]["accelerator"]})
    if rows:
        frame = pd.DataFrame(rows)
        if len(environments) != 1:
            raise ValueError("Mixed generator runtime environments")
        results = output / "trials.csv"
        save_csv(results, frame.assign(Parameters=frame.Parameters.map(json.dumps)))
        if not missing:
            if phase == "validation":
                chosen = {}
                candidates = {task["Config_ID"]: task for task in tasks}
                for (dataset, group, method), trials in frame.groupby(["Dataset", "Group", "Method"]):
                    winner = trials.sort_values(["MASE", "Config_ID"]).iloc[0]
                    candidate = candidates[winner.Config_ID]
                    chosen.setdefault(f"{dataset}_{group}", {})[method] = {
                        **candidate, "MASE": float(winner.MASE),
                        "scored_series": int(winner.scored_series), "undefined_series": int(winner.undefined_series)}
                freeze(output / "validation_selection.json", {"selection": chosen, "phase": "validation",
                       "completed": len(tasks), "plan_sha256": digest(tasks),
                       "source_sha256": sources, "settings_sha256": manifest, "trials_sha256": file_hash(results),
                       "forecaster_selection_sha256": forecaster_hash})
            elif phase == "comparison":
                piv = frame.pivot(index=["Dataset", "Group", "Method"], columns="Arm", values="MASE")
                if not piv["default"].gt(0).all():
                    raise ValueError("A percentage reduction requires positive default MASE")
                piv["Improvement_Percent"] = 100 * (piv["default"] - piv["selected"]) / piv["default"]
                save_csv(output / "per_dataset_improvement.csv", piv.reset_index())
                means = piv.groupby("Method").Improvement_Percent.mean().sort_values(ascending=False)
                save_csv(output / "paper_tuning_improvement.csv", means.reset_index())
            else:
                ranks, methods, statistics = rank_tradeoff(frame)
                save_csv(output / "configuration_ranks.csv", ranks.assign(Parameters=ranks.Parameters.map(json.dumps)))
                save_csv(output / "paper_tradeoff.csv", methods)
                save_json(output / "tradeoff_statistics.json", statistics)
    print(json.dumps({"completed": len(rows), "planned": len(tasks), "missing": missing}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", nargs="?", default="validation", choices=["tradeoff", "validation", "comparison"])
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--plan", action="store_true")
    action.add_argument("--run", type=int, metavar="TASK")
    action.add_argument("--summarize", action="store_true")
    parser.add_argument("--validation-selection", type=Path)
    parser.add_argument("--forecaster-selection", type=Path, default=forecast_benchmark.DEFAULT_FORECASTER_SELECTION)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--accelerator", choices=["cpu", "gpu"], default="gpu")
    args = parser.parse_args()
    if args.validation_selection is not None and args.phase != "comparison":
        parser.error("--validation-selection is only for the comparison phase")
    if args.phase == "comparison":
        path = args.validation_selection or forecast_benchmark.DEFAULT_GENERATOR_SELECTION
        if not path.is_file():
            parser.error("comparison requires completed generator validation")
    if args.phase == "comparison" or not args.plan:
        if not args.forecaster_selection.is_file():
            parser.error("completed forecaster validation required")
        forecasters, forecaster_hash = forecast_benchmark.load_forecaster_settings(args.forecaster_selection)
    if args.phase == "tradeoff":
        tasks = tradeoff_plan()
    elif args.phase == "validation":
        tasks = list(validation_plan())
    else:
        tasks = list(comparison_plan(load_validation_selection(path, forecaster_hash)["selection"]))
    output = args.output or OUTPUT / f"generators_{args.phase}"
    if args.plan:
        print(json.dumps([{"index": i, **task} for i, task in enumerate(tasks)], indent=2))
    elif args.run is None:
        if not args.summarize:
            for task in tasks:
                run_trial(task, args.phase, output, args.accelerator, forecasters, forecaster_hash)
        summarize(tasks, args.phase, output, forecasters, forecaster_hash)
    else:
        if not 0 <= args.run < len(tasks):
            parser.error(f"Task must be between 0 and {len(tasks) - 1}")
        run_trial(tasks[args.run], args.phase, output, args.accelerator, forecasters, forecaster_hash)


if __name__ == "__main__":
    main()
