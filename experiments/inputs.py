import argparse
from io import BytesIO
import os
from pathlib import Path
import urllib.request
from zipfile import ZipFile

from .common import CONFIG, DATASETS, ROOT, atomic_file, paper_split, read_json


DATASET_SOURCES = {
    "M3": "https://robjhyndman.com/tsdldata/M3C.xls",
    "NN3": "http://www.neural-forecasting-competition.com/downloads/NN3/datasets/NN3_COMPLETE.xls",
    "Tourism": "https://robjhyndman.com/data/27-3-Athanasopoulos1.zip",
}


def data_root():
    return Path(os.environ.get("GRASYNDA_DATA_DIR", ROOT / "data")).expanduser().resolve()


def save_nn3_csv(payload, path):
    import numpy as np
    import pandas as pd

    frame = pd.read_excel(BytesIO(payload), sheet_name="NN3 COMPLETE Data", header=None)
    observations = frame.iloc[17:, 1:].apply(pd.to_numeric, errors="coerce")
    frame.iloc[17:, 1:] = np.sign(observations) * np.floor(observations.abs() + 0.5)
    frame.to_csv(path, header=False, index=False)


def download_files(dataset, paths):
    request = urllib.request.Request(DATASET_SOURCES[dataset],
                                     headers={"User-Agent": "ForecastingPrivacy-benchmark"})
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = response.read()

    if dataset == "Tourism":
        with ZipFile(BytesIO(payload)) as archive:
            for path in paths:
                with atomic_file(path) as temporary:
                    temporary.write_bytes(archive.read(path.name))
        return

    path, = paths
    with atomic_file(path) as temporary:
        if dataset == "NN3":
            save_nn3_csv(payload, temporary)
        else:
            temporary.write_bytes(payload)


def check_files(download=False, dataset=None):
    files = read_json(CONFIG / "dataset_files.json")
    root = data_root()
    for dataset_name, names in files.items():
        if dataset is not None and dataset != dataset_name:
            continue
        missing = [root / name for name in names if not (root / name).is_file()]
        if not missing:
            continue
        if not download:
            name = missing[0].relative_to(root).as_posix()
            raise FileNotFoundError(f"Missing dataset {name}. Run python -m experiments.inputs --download.")
        download_files(dataset_name, missing)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="Download missing public input files")
    args = parser.parse_args()
    check_files(args.download)
    if args.download:
        for dataset, group in DATASETS:
            paper_split(dataset, group)


if __name__ == "__main__":
    main()
