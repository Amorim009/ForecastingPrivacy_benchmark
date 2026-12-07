import pandas as pd


class LoadDataset:
    @staticmethod
    def train_test_split(frame, horizon):
        train, test = [], []
        for _, series in frame.groupby("unique_id", sort=True):
            ordered = series.sort_values("ds")
            train.append(ordered.iloc[:-horizon])
            test.append(ordered.iloc[-horizon:])
        return pd.concat(train, ignore_index=True), pd.concat(test, ignore_index=True)
