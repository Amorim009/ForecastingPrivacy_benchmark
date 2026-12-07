from experiments.inputs import data_root


import pandas as pd
import numpy as np


class TourismDataset:
    frequency_pd = {"Monthly": "MS", "Quarterly": "QE"}

    @classmethod
    def load_data(cls, group):
        if group not in cls.frequency_pd:
            raise ValueError(group)

        ds = {}
        train = pd.read_csv(data_root() / 'tourism' / f'{group.lower()}_in.csv',
                            header=0, delimiter=",")
        test = pd.read_csv(data_root() / 'tourism' / f'{group.lower()}_oos.csv',
                           header=0, delimiter=",")

        if not train.columns.equals(test.columns):
            raise ValueError("Tourism series mismatch")
        meta_length = train.iloc[0].astype(int)
        test = test.iloc[3:].reset_index(drop=True).T
        train = train.iloc[3:].reset_index(drop=True).T

        train_set = [ts[:ts_length] for ts, ts_length in zip(train.values, meta_length)]
        test_set = [ts[:ts_length] for ts, ts_length in zip(test.values, meta_length)]

        for i, idx in enumerate(train.index):
            ds[idx] = np.concatenate([train_set[i], test_set[i]])

        max_len = np.max([len(x) for k, x in ds.items()])
        idx = pd.date_range(end=pd.Timestamp('2023-11-01'),
                            periods=max_len,
                            freq=cls.frequency_pd[group])

        ds = {k: pd.Series(series, index=idx[-len(series):]) for k, series in ds.items()}
        df = pd.concat(ds, axis=1)
        df = df.reset_index().melt('index').dropna().reset_index(drop=True)
        df.columns = ['ds', 'unique_id', 'y']

        return df
