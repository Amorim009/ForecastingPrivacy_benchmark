# Synthetic Time Series Generation: A Benchmark for Privacy-Aware Forecasting

Code for *Synthetic Time Series Generation: A Benchmark for Privacy-Aware Forecasting*. The benchmark covers seven monthly and quarterly datasets from M1, M3, Tourism, and NN3.

## Benchmark

- **Generators.** Grasynda, SeasonalMBB, Jittering, Scaling, Magnitude Warping, Time Warping, DBA, TSMixup, TimeVAE, TSDiff, and TimeDiff.
- **Baselines.** Original-data training and two noise-based anonymization methods, LPA and FPA.
- **Forecasting.** NHITS and PatchTST train on released series and forecast held-out observations from the original series. Accuracy is measured by mean absolute scaled error (MASE).
- **Privacy.** Distance to Closest Record (DCR), Nearest Neighbour Distance Ratio (NNDR), and a time series membership-inference attack scored by ROC AUC.
- **Tuning.** Random search selects settings on validation data. The generator comparison evaluates defaults and selected settings on the held-out test horizon.

## Main files

- [inputs.py](experiments/inputs.py) downloads the benchmark datasets from their public archives and verifies the data splits.
- [common.py](experiments/common.py) defines the benchmark datasets, verifies the data splits, and handles result files.
- [generate_series.py](experiments/generate_series.py) runs the generators, including seven from [MetaForecast](https://github.com/vcerqueira/metaforecast), and implements LPA and FPA.
- [forecast_benchmark.py](experiments/forecast_benchmark.py) evaluates NHITS and PatchTST and saves their results in `output/forecast/results.csv`.
- [fit_forecaster.py](experiments/fit_forecaster.py) fits the forecasters and calculates MASE.
- [privacy.py](experiments/privacy.py) provides the command-line entry point for DCR, NNDR, and membership inference.
- [distance.py](experiments/distance.py) computes DCR and NNDR for a release.
- [MIA.py](experiments/MIA.py) implements the membership-inference attack using paired shadow releases and value-based features, then scores the random forest with ROC AUC.
- [tune_forecasters.py](experiments/tune_forecasters.py) selects NHITS and PatchTST settings on original validation data.
- [tune_generators.py](experiments/tune_generators.py) runs generator tuning, the privacy–forecasting trade-off, and the comparison with defaults.
- [forecaster_space.py](experiments/forecaster_space.py) defines the forecaster search space.
- [generator_space.py](experiments/generator_space.py) defines the generator search space and comparison tasks.
- [grasynda_unified.py](src/grasynda_unified.py) implements Grasynda.
- [timevae.py](src/timevae/timevae.py) implements the TimeVAE encoder and decoder.
- [timevae_wrapper_gpu.py](src/timevae_wrapper_gpu.py) runs TimeVAE on the benchmark datasets.
- [tsdiff_wrapper_gpu.py](src/tsdiff_wrapper_gpu.py) runs TSDiff on the benchmark datasets. [Original TSDiff implementation](https://github.com/amazon-science/unconditional-time-series-diffusion)
- [timediff_wrapper.py](src/timediff_wrapper.py) runs TimeDiff on the benchmark datasets. [Original TimeDiff implementation](https://github.com/MuhangTian/TimeDiff/tree/811e22d06ff521008b43fa80374506921d764c6c)
- [requirements.txt](requirements.txt) lists the Python dependencies.
- [experiments/config/](experiments/config/) stores the dataset file list, benchmark settings, and tuning candidates.
- [utils/load_data/](utils/load_data/) loads the M1, M3, NN3, and Tourism datasets.

## Run the benchmark

Use Python 3.12 with the dependencies in `requirements.txt` and place the pinned TimeDiff checkout in `external/TimeDiff`. Select the CPU option on machines without a GPU.

Run the scripts as Python modules from the repository root. For tuning, forecasting, and membership inference, use the plan option to list the tasks, then summarize after completing them.

1. **Data.** Use the `--download` option in [inputs.py](experiments/inputs.py) to save the datasets in `data/`. M1 comes from GluonTS. [M3](https://robjhyndman.com/tsdldata/), [Tourism](https://robjhyndman.com/hyndsight/tourism-time-series/), and [NN3](http://www.neural-forecasting-competition.com/NN3/) come from public archives.
2. **Forecaster tuning.** [tune_forecasters.py](experiments/tune_forecasters.py) selects NHITS and PatchTST settings. See `validation_results.csv` and `selection_per_dataset.json` in `output/forecaster_tuning/`.
3. **Generator tuning.** The validation phase of [tune_generators.py](experiments/tune_generators.py) uses the NHITS settings from step 2 to select the generator settings with the lowest validation MASE. See `trials.csv` and `validation_selection.json` in `output/generators_validation/`.
4. **Forecasting.** [forecast_benchmark.py](experiments/forecast_benchmark.py) generates releases and evaluates both forecasters. See MASE and ranks in `output/forecast/results.csv`.
5. **Privacy.** [privacy.py](experiments/privacy.py) scores the forecasting releases (`distance_results.csv`) and runs membership inference (`mia_results.csv` and `mia_targets.csv`). See `output/privacy/`.
