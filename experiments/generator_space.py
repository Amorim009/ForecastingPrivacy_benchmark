import csv
import json
from collections import Counter

from utils.random_search_utils import LogUniformFloatDistribution, build_unique_param_sets, stable_target_seed
from .common import CONFIG, DATASETS, GENERATORS, GENERATOR_DEFAULTS, SEED, digest, read_json, stable_int


def graph_settings(params):
    return {**params, "ensemble_transitions": True, "sampling_type": "kde",
            "component_params": {"trend": {"apply_differentiation": True}}}


def defaults():
    methods = read_json(GENERATOR_DEFAULTS)["methods"]
    methods["Grasynda"] = graph_settings(
        {"n_quantiles": 25, "ensemble_size": 5, "components_to_model": ["trend", "remainder"]}
    )
    return methods


def appendix_space(method):
    log = LogUniformFloatDistribution
    return {
        "Jittering": {"sigma": log(0.003, 0.18, decimals=4)},
        "Scaling": {"sigma": log(0.01, 0.3, decimals=4)},
        "MagnitudeWarping": {"sigma": log(0.01, 0.18, decimals=4), "knot": [2, 3, 4, 5, 6]},
        "TimeWarping": {"sigma": log(0.01, 0.25, decimals=4), "knot": [2, 3, 4, 5, 6]},
        "SeasonalMBB": {"log": [True, False], "max_samples_in_stl": [None, 64, 128, 256, 512]},
        "DBA": {"max_n_uids": [2, 3, 4, 5, 6], "dirichlet_alpha": log(0.35, 5, decimals=4),
                "dba_iter": [5, 8, 10, 12, 15, 20, 25, 30, 40]},
        "TSMixup": {"max_n_uids": [2, 3, 4, 5, 6, 7, 8],
                    "dirichlet_alpha": log(0.2, 8, decimals=4)},
        "TimeVAE": {"latent_dim": [4, 8, 12, 16, 24, 32], "max_epochs": [40, 50, 60, 80, 100, 150, 200],
                    "reconstruction_wt": [1, 2, 3, 5, 7.5]},
        "TSDiff": {"learning_rate": [1e-4, 3e-4, 5e-4, 1e-3, 2e-3],
                   "max_epochs": [8, 10, 15, 20, 30, 40], "num_batches_per_epoch": [32, 48, 64, 96, 128]},
        "TimeDiff": {"learning_rate": [2e-5, 4e-5, 8e-5, 2e-4, 5e-4],
                     "hidden": [64, 128, 256], "num_layers": [1, 2, 3]},
        "Grasynda": {"n_quantiles": [3, 5, 8, 10, 12, 15, 20, 30, 50, 75, 100],
                     "ensemble_size": [2, 3, 5, 8, 10, 15, 20],
                     "components_to_model": [("trend", "remainder"), ("trend", "remainder", "seasonal")]},
    }[method]


def validation_plan():
    for dataset, group in DATASETS:
        for method in GENERATORS:
            seed = stable_target_seed(dataset, group, SEED) + sum(map(ord, method))
            space = appendix_space(method)
            candidates = build_unique_param_sets(space, sorted(space), 40, seed)
            if method == "Grasynda":
                candidates = [graph_settings({**p, "components_to_model": list(p["components_to_model"])})
                              for p in candidates]
            for index, parameters in enumerate(candidates):
                yield {"Dataset": dataset, "Group": group, "Method": method, "Parameters": parameters,
                       "Seed": seed + index, "Config_ID": digest([dataset, group, method, parameters])[:16]}


def tradeoff_plan():
    with (CONFIG / "tradeoff_candidates.csv").open(newline="", encoding="utf-8") as handle:
        tasks = [{**row, "Parameters": json.loads(row["Parameters"]), "Seed": int(row["Seed"])}
                 for row in csv.DictReader(handle)]
    counts = Counter((t["Dataset"], t["Group"], t["Method"]) for t in tasks)
    expected = {(dataset, group, method): 8 if method == "SeasonalMBB" else 1 if method in {"LPA", "FPA"} else 40
                for dataset, group in DATASETS for method in (*GENERATORS, "LPA", "FPA")}
    if counts != expected or len({t["Config_ID"] for t in tasks}) != 2870:
        raise ValueError("Archived trade-off plan must have 410 configurations per dataset")
    return tasks


def comparison_plan(validation_selection):
    reference = defaults()
    selection_hash = digest(validation_selection)
    for dataset, group in DATASETS:
        for method in GENERATORS:
            key = f"{dataset}_{group}"
            selected = validation_selection[key][method]["Parameters"]
            seed = stable_int(SEED, key, method, "test")
            for arm, params in (("default", reference[method]), ("selected", selected)):
                yield {"Dataset": dataset, "Group": group, "Method": method, "Parameters": params,
                       "Seed": seed, "Arm": arm, "Selection_SHA256": selection_hash,
                       "Config_ID": digest([dataset, group, method, arm, params, selection_hash])[:16]}
