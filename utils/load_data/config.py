from .gluonts import GluontsDataset
from .m3 import M3Dataset
from .nn3 import NN3Dataset
from .tourism import TourismDataset


DATASETS = {"Gluonts": GluontsDataset, "M3": M3Dataset, "NN3": NN3Dataset, "Tourism": TourismDataset}
