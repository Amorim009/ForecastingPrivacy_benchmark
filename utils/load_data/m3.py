from datasetsforecast.m3 import M3

from experiments.inputs import data_root


class M3Dataset:
    frequency_pd = {"Monthly": "ME", "Quarterly": "QE"}

    @staticmethod
    def load_data(group):
        frame, _, _ = M3.load(str(data_root()), group=group)
        return frame
