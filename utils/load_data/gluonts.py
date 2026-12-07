import os
from pathlib import Path

from gluonts.dataset.repository.datasets import get_dataset
import pandas as pd

from experiments.inputs import data_root


class GluontsDataset:
    frequency_pd = {"m1_monthly": "M", "m1_quarterly": "Q"}

    @staticmethod
    def load_data(group):
        cache = Path(os.environ.get("GRASYNDA_M1_DIR", data_root() / "m1")).expanduser()
        dataset = get_dataset(group, path=cache, regenerate=False)
        return pd.concat([
            pd.DataFrame({"unique_id": f"ID{i}",
                          "ds": pd.date_range(item["start"].to_timestamp(), periods=len(item["target"]),
                                              freq=item["start"].freq),
                          "y": item["target"]})
            for i, item in enumerate(dataset.train)
        ], ignore_index=True)
