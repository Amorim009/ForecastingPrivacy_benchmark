import argparse
import os
from pathlib import Path
import urllib.parse
import urllib.request

from .common import CONFIG, ROOT, atomic_file, read_json


DATASET_SOURCE = "https://raw.githubusercontent.com/Amorim009/Grasynda/5914ab1b452dedbcc29119f04963e559974bed36/assets/datasets"


def data_root():
    return Path(os.environ.get("GRASYNDA_DATA_DIR", ROOT / "data")).expanduser().resolve()


def check_files(download=False, dataset=None):
    files = read_json(CONFIG / "dataset_files.json")
    names = files.get(dataset, ()) if dataset is not None else [name for group in files.values() for name in group]
    root = data_root()
    for name in names:
        path = root / name
        if path.is_file():
            continue
        if not download:
            raise FileNotFoundError(f"Missing dataset {name}. Run python -m experiments.inputs --download.")
        url = f"{DATASET_SOURCE}/{urllib.parse.quote(name, safe='/')}"
        with atomic_file(path) as temporary:
            urllib.request.urlretrieve(url, temporary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="Download missing public input files")
    args = parser.parse_args()
    check_files(args.download)
    if args.download:
        from .common import paper_split

        for group in ("m1_monthly", "m1_quarterly"):
            paper_split("Gluonts", group)


if __name__ == "__main__":
    main()
