import random

from .common import SEED, save_csv


def set_seed(seed):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def require_accelerator(accelerator):
    import torch

    if accelerator == "gpu" and not torch.cuda.is_available():
        raise RuntimeError("The GPU runner requires a CUDA-enabled PyTorch build and a visible CUDA device.")


def score_mase(joined, context, seasonality):
    import numpy as np
    import pandas as pd

    lagged = context.groupby("unique_id", sort=False).y.shift(seasonality)
    scales = (context.y - lagged).abs().groupby(context.unique_id).mean()
    errors = (joined.y - joined.forecast).abs().groupby(joined.unique_id).mean()
    scores = pd.DataFrame({"MAE": errors, "seasonal_scale": scales.reindex(errors.index)})
    scored = np.isfinite(scores.seasonal_scale) & scores.seasonal_scale.gt(0)
    scores["MASE"] = scores.MAE.div(scores.seasonal_scale.where(scored))
    if not scored.any() or not np.isfinite(scores.loc[scored, "MASE"]).all():
        raise ValueError("Invalid seasonal MASE")
    return scores.reset_index(), int(scored.sum())


def fit_mase(model, fit, context, targets, dimensions, settings, accelerator, output=None,
             *, predict_from_fit=False):
    import numpy as np
    from neuralforecast import NeuralForecast
    from neuralforecast.models import NHITS, PatchTST
    from pytorch_lightning.callbacks import Callback

    horizon = dimensions["horizon"]
    actual_steps = []

    class StepCounter(Callback):
        def on_train_end(self, trainer, pl_module):
            actual_steps.append(int(trainer.global_step))

    require_accelerator(accelerator)
    set_seed(SEED)
    cls = {"NHITS": NHITS, "PatchTST": PatchTST}[model]
    instance = cls(h=horizon, alias="forecast", accelerator=accelerator, devices=1,
                   enable_checkpointing=False, enable_progress_bar=False, logger=False,
                   callbacks=[StepCounter()], **settings)
    nf = NeuralForecast(models=[instance], freq=dimensions["frequency"])
    nf.fit(df=fit, val_size=horizon)
    if actual_steps != [settings["max_steps"]]:
        raise ValueError(f"Unexpected optimizer step count: {actual_steps}")
    predictions = nf.predict() if predict_from_fit else nf.predict(df=context)
    joined = targets.merge(predictions.reset_index(), on=["unique_id", "ds"],
                           how="left", validate="one_to_one")
    if not np.isfinite(joined["forecast"]).all():
        raise ValueError("Missing or nonfinite predictions on the held-out horizon")
    scores, scored = score_mase(joined, context, dimensions["seasonality"])
    if output is not None:
        save_csv(output / "forecasts.csv", joined)
        save_csv(output / "mase.csv", scores)
    return {"MASE": float(scores.MASE.mean()), "actual_optimizer_steps": actual_steps[0],
            "scored_series": scored, "undefined_series": len(scores) - scored}
