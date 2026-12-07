import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess

from src.timediff_wrapper import UPSTREAM_COMMIT
from .common import (
    CANDIDATES, COHORTS, DATASETS, GENERATORS, LABELS, METHODS, OUTPUT, PAPER_SETTINGS,
    CONFIG, GENERATOR_DEFAULTS, REPORT_ORDER, SEED, STEPS, digest, file_hash, frame_hash, freeze, load_release,
    paper_split, read_json, runtime_environment, save_csv, save_json, source_hash, task_lock, validate_frame,
)
from .forecaster_space import settings_for
from .fit_forecaster import fit_mase, require_accelerator
from .generate_series import generate, timediff_path


DEFAULT_OUTPUT = OUTPUT / "forecast"
DEFAULT_FORECASTER_SELECTION = OUTPUT / "forecaster_tuning" / "selection_per_dataset.json"
DEFAULT_GENERATOR_SELECTION = OUTPUT / "generators_validation" / "validation_selection.json"


def settings():
    manifest = read_json(PAPER_SETTINGS)
    if (manifest["cohort_sha256"] != file_hash(COHORTS)
            or manifest["search_manifest_sha256"] != file_hash(CANDIDATES)
            or manifest["generator_defaults_sha256"] != file_hash(GENERATOR_DEFAULTS)
            or manifest["dataset_files_sha256"] != file_hash(CONFIG / "dataset_files.json")
            or manifest["tradeoff_candidates_sha256"] != file_hash(CONFIG / "tradeoff_candidates.csv")
            or manifest["timediff"]["commit"] != UPSTREAM_COMMIT):
        raise ValueError("Invalid benchmark input fingerprints")
    return manifest


def load_forecaster_settings(path):
    from .tune_forecasters import load_validation_selection as load_forecasters

    cohort = read_json(COHORTS)["expected_datasets"]
    candidates = read_json(CANDIDATES)["candidates"]
    forecasters = load_forecasters(path)["selected"]
    settings = {}
    for dataset, group in DATASETS:
        key = f"{dataset}_{group}"
        settings[key] = {}
        dims = cohort[key]
        for model in STEPS:
            name = forecasters[model][key]
            entry, = (c for c in candidates[model] if c["name"] == name)
            parameters = settings_for(model, entry, dims["input_size"], dims["seasonality"], dims["horizon"])
            settings[key][model] = {"candidate": name, "settings": parameters}
    return settings, file_hash(path)


def selected_settings(manifest, forecaster_path, generator_path):
    from .tune_generators import load_validation_selection as load_generators

    forecasters, forecaster_hash = load_forecaster_settings(forecaster_path)
    generators = load_generators(generator_path, forecaster_hash)["selection"]
    selected = {**manifest, "datasets": {key: {"forecasters": settings} for key, settings in forecasters.items()},
                "generator_configurations": {key: {m: row[m]["Parameters"] for m in GENERATORS}
                                             for key, row in generators.items()}}
    selected["selection_sha256"] = digest({"forecasters": forecaster_hash,
                                            "generators": file_hash(generator_path),
                                            "settings": file_hash(PAPER_SETTINGS)})
    return selected


def plan(manifest):
    tasks = []

    pairs = [(d, g, m) for d, g in DATASETS for m in METHODS if m != "TimeDiff"]
    pairs.extend((d, g, "TimeDiff") for d, g in DATASETS)
    for index, (dataset, group, method) in enumerate(pairs):
        key = f"{dataset}_{group}"
        parameters = ({"epsilon": 1.0} if method in {"LPA", "FPA"}
                      else manifest.get("generator_configurations", {}).get(key, {}).get(method, {}))
        tasks.append({"index": index, "Dataset": dataset, "Group": group,
                      "Method": method, "Parameters": parameters, "Seed": SEED})
    return tasks


def task_dir(output, task):
    return output / f"{task['Dataset']}_{task['Group']}" / task["Method"]


def check_timediff(manifest):
    path = timediff_path()
    if not (path / "models/ETDiff/gaussian_diffusion.py").is_file():
        raise FileNotFoundError("Set GRASYNDA_TIMEDIFF_DIR or place pinned TimeDiff under external/TimeDiff")
    commit = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if commit != UPSTREAM_COMMIT:
        raise ValueError("TimeDiff checkout differs from the published commit")
    pinned = {path / name: expected for name, expected in manifest["timediff"]["source_sha256"].items()}
    for file, expected in pinned.items():
        actual = hashlib.sha256(file.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if actual != expected:
            raise ValueError(f"Invalid TimeDiff source fingerprint: {file.name}")


def run_task(task, manifest, output, accelerator):
    require_accelerator(accelerator)
    dataset, group, method = (task[k] for k in ("Dataset", "Group", "Method"))
    key = f"{dataset}_{group}"
    train, test, dims = paper_split(dataset, group)
    chosen = manifest["datasets"][key]["forecasters"]
    folder = task_dir(output, task)
    with task_lock(folder):
        config = {"task": task, **dims, "source_sha256": source_hash(),
                  "selection_sha256": manifest["selection_sha256"], "environment": runtime_environment(accelerator),
                  "forecasters": chosen}
        freeze(folder / "config.json", config)
        release, release_hash = train, None
        if method != "Original":
            path = folder / "release.csv.gz"
            if not path.exists():
                if method == "TimeDiff":
                    check_timediff(manifest)
                print(f"Generating {key}/{method}", flush=True)
                effective = {}
                release = generate(train, method, task["Parameters"], dims, task["Seed"], accelerator,
                                   checkpoint=str(folder / "timediff_checkpoint") if method == "TimeDiff" else None,
                                   effective=effective)
                freeze(folder / "generator_parameters.json", effective)
                save_csv(path, release, compressed=True)
            read_json(folder / "generator_parameters.json")
            release = load_release(path)
            validate_frame(release, train.unique_id.nunique())
            release_hash = frame_hash(release)
            freeze(folder / "release_hash.json", {"sha256": release_hash})
        identity = digest({"config": config, "release_sha256": release_hash})
        records = {}
        for model, selection in chosen.items():
            path = folder / f"{model.lower()}_result.json"
            if path.exists():
                record = read_json(path)
                if record["identity"] != identity or record["actual_optimizer_steps"] != STEPS[model]:
                    raise ValueError("Saved model result is inconsistent with this release")
            else:
                print(f"Fitting {model} for {key}/{method}", flush=True)
                record = fit_mase(model, release, train, test, dims, deepcopy(selection["settings"]),
                                  accelerator, folder / model.lower(), predict_from_fit=method == "Original")
                record["identity"] = identity
                save_json(path, record)
            records[model] = record
        freeze(folder / "result.json", {"status": "complete", "task": task,
                                        "release_sha256": release_hash, "forecasts": records})


def summarize(tasks, output, selection_hash):
    import pandas as pd

    rows, missing, environments = [], [], set()
    for task in tasks:
        folder = task_dir(output, task)
        result_path = folder / "result.json"
        if not result_path.exists():
            missing.append(task["index"])
            continue
        result = read_json(result_path)
        config = read_json(folder / "config.json")
        identity = digest({"config": config, "release_sha256": result["release_sha256"]})
        if (result["task"] != task or config["task"] != task or result["status"] != "complete"
                or config["selection_sha256"] != selection_hash
                or config["source_sha256"] != source_hash() or set(result["forecasts"]) != set(STEPS)):
            raise ValueError("Mixed benchmark settings or source")
        environments.add(digest(config["environment"]))
        for model, record in result["forecasts"].items():
            if (record["identity"] != identity or record["actual_optimizer_steps"] != STEPS[model]
                    or not 0 <= record["MASE"] < float("inf")):
                raise ValueError("Forecast identity or optimizer steps differ")
            rows.append({"Dataset": LABELS[(task["Dataset"], task["Group"])],
                         "Method": task["Method"], "Model": model, "MASE": record["MASE"]})
    if len(environments) > 1:
        raise ValueError("Mixed forecast runtime environments")
    if rows:
        frame = pd.DataFrame(rows)
        save_csv(output / "results.csv", frame)
        if not missing:
            for model in STEPS:
                table = (frame[frame.Model.eq(model)].pivot(index="Method", columns="Dataset", values="MASE")
                         .loc[:, list(REPORT_ORDER)])
                table["Mean_MASE"] = table.mean(axis=1)
                table["Average_Rank"] = table.loc[:, list(REPORT_ORDER)].rank().mean(axis=1)
                save_csv(output / f"{model.lower()}_paper_table.csv",
                         table.sort_values("Average_Rank").reset_index())
    print(json.dumps({"completed": len(tasks) - len(missing), "planned": len(tasks), "missing": missing}))


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan", action="store_true")
    action.add_argument("--check-inputs", action="store_true")
    action.add_argument("--run", type=int, metavar="TASK")
    action.add_argument("--summarize", action="store_true")
    parser.add_argument("--accelerator", choices=["cpu", "gpu"], default="gpu")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--forecaster-selection", type=Path, default=DEFAULT_FORECASTER_SELECTION)
    parser.add_argument("--generator-selection", type=Path, default=DEFAULT_GENERATOR_SELECTION)
    args = parser.parse_args()
    manifest = settings()
    if args.plan:
        print(json.dumps(plan(manifest), indent=2))
    elif args.check_inputs:
        check_timediff(manifest)
        for dataset, group in DATASETS:
            train, _, _ = paper_split(dataset, group)
            print(f"{dataset}/{group}: {train.unique_id.nunique()} original training series verified")
    else:
        if not (args.forecaster_selection.is_file() and args.generator_selection.is_file()):
            parser.error("completed forecaster and generator validation selections required")
        manifest = selected_settings(manifest, args.forecaster_selection, args.generator_selection)
        tasks = plan(manifest)
        if args.summarize:
            summarize(tasks, args.output, manifest["selection_sha256"])
            return
        if not 0 <= args.run < len(tasks):
            parser.error(f"Task must be between 0 and {len(tasks) - 1}")
        run_task(tasks[args.run], manifest, args.output, args.accelerator)


if __name__ == "__main__":
    main()
