from experiments.inputs import data_root

import pandas as pd


class NN3Dataset:
    frequency_pd = {"Monthly": "MS"}

    _HEADER_ROW = 12
    _START_YEAR_ROW = 13
    _START_MONTH_ROW = 14
    _DATA_START_ROW = 17

    @classmethod
    def load_data(cls, group):
        if group != "Monthly":
            raise ValueError(group)

        raw = pd.read_csv(data_root() / 'NN3_COMPLETE(NN3 COMPLETE Data).csv', header=None)

        ids = raw.iloc[cls._HEADER_ROW, 1:].astype(str).str.strip()
        start_years = pd.to_numeric(
            raw.iloc[cls._START_YEAR_ROW, 1:], errors='coerce'
        ).astype('Int64')
        start_months = pd.to_numeric(
            raw.iloc[cls._START_MONTH_ROW, 1:], errors='coerce'
        ).astype('Int64')


        values = raw.iloc[cls._DATA_START_ROW:, 1:].apply(
            pd.to_numeric, errors='coerce'
        )

        series_frames = []
        for col_idx, unique_id in enumerate(ids):
            column = values.iloc[:, col_idx]
            observed = column.dropna()
            if not observed.empty and column.loc[observed.index[0]:observed.index[-1]].isna().any():
                raise ValueError("Missing NN3 observation")
            series = observed.reset_index(drop=True)
            if series.empty:
                continue

            start = pd.Timestamp(
                year=int(start_years.iloc[col_idx]),
                month=int(start_months.iloc[col_idx]),
                day=1,
            )
            ds = pd.date_range(
                start=start,
                periods=len(series),
                freq=cls.frequency_pd[group],
            )

            series_frames.append(
                pd.DataFrame(
                    {
                        'unique_id': unique_id,
                        'ds': ds,
                        'y': series.to_numpy(),
                    }
                )
            )

        df = pd.concat(series_frames, ignore_index=True)

        return df
