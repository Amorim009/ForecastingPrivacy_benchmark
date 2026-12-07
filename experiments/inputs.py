import argparse
import os
from pathlib import Path
import urllib.parse
import urllib.request

from .common import CONFIG, ROOT, atomic_file, file_hash, read_json


DATASET_SOURCE = "https://raw.githubusercontent.com/Amorim009/Grasynda/5914ab1b452dedbcc29119f04963e559974bed36/assets/datasets"


def data_root():
    return Path(os.environ.get("GRASYNDA_DATA_DIR", ROOT / "data")).expanduser().resolve()


def check_files(download=False, dataset=None):
    for name, digest in read_json(CONFIG / "dataset_files.json").items():
        family = "M3" if name.startswith("m3/") else "Tourism" if name.startswith("tourism/") else "NN3"
        if dataset is not None and family != dataset:
            continue
        path = data_root() / name
        if not path.exists():
            if not download:
                raise FileNotFoundError(f"Missing dataset {name}. Run python -m experiments.inputs --download.")
            url = f"{DATASET_SOURCE}/{urllib.parse.quote(name, safe='/')}"
            with atomic_file(path) as temporary:
                urllib.request.urlretrieve(url, temporary)
                if file_hash(temporary) != digest:
                    raise ValueError(f"Downloaded dataset checksum differs for {name}")
        if file_hash(path) != digest:
            raise ValueError(f"Dataset checksum differs for {name}")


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
