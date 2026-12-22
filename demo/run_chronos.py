"""Generate genuine Chronos-2 temperature forecasts and prepared hybrid tables.

The model sees only temperatures at or before t0+48h. The target-window
observations are joined only AFTER prediction for forecast-error evaluation.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COHORTS = ("development", "temporal_holdout", "external")
HORIZON = (56, 64, 72)
COLS = ["encounter_id", "recorded_time", "value"]


def load_context(raw_dir: Path, table: pd.DataFrame):
    """Return strictly pre-cutoff context and a separate evaluation table."""
    idx = pd.read_csv(raw_dir / "index_events.csv", usecols=["encounter_id", "index_event"])
    idx["index_event"] = pd.to_datetime(idx.index_event, utc=True)
    series = pd.read_csv(raw_dir / "chronos_input.csv", usecols=COLS)
    series["recorded_time"] = pd.to_datetime(series.recorded_time, utc=True)
    series["value"] = pd.to_numeric(series.value, errors="raise")
    if idx.encounter_id.duplicated().any() or series.duplicated(["encounter_id", "recorded_time"]).any():
        raise ValueError("Duplicate encounter index or temperature timestamp")
    if set(idx.encounter_id) != set(table.encounter_id) or set(series.encounter_id) != set(table.encounter_id):
        raise ValueError("Temperature, index and feature table encounter IDs must match")
    series = series.merge(idx, on="encounter_id", validate="many_to_one")
    series["hour"] = (series.recorded_time - series.index_event).dt.total_seconds() / 3600
    series = series.sort_values(["encounter_id", "recorded_time"])
    if not np.isfinite(series.value).all():
        raise ValueError("Regular temperature series must contain finite values")
    if not (series.groupby("encounter_id").recorded_time.diff().dropna() == pd.Timedelta(hours=8)).all():
        raise ValueError("Chronos input requires a continuous 8-hour grid")
    context = series.loc[series.hour <= 48, COLS].copy()
    history_end = context.groupby("encounter_id").recorded_time.max()
    expected_end = idx.set_index("encounter_id").index_event + pd.Timedelta(hours=48)
    if not history_end.reindex(expected_end.index).eq(expected_end).all():
        raise ValueError("Every history must end at exactly t0+48h")
    if (context.groupby("encounter_id").size() < 2).any():
        raise ValueError("Each history needs at least two observations")
    future = series.loc[series.hour.isin(HORIZON), ["encounter_id", "recorded_time", "value", "hour"]].copy()
    if not future.groupby("encounter_id").hour.apply(lambda x: tuple(x) == HORIZON).all() or len(future) != 3 * len(table):
        raise ValueError("Expected exactly +56,+64,+72h evaluation observations")
    # Chronos timestamps are UTC-naive to avoid pandas timezone inference issues.
    context["recorded_time"] = context.recorded_time.dt.tz_convert(None)
    return context, future


def forecast_one(pipeline, context, actual, table, batch_size):
    # Only historic context is passed to the actual Chronos-2 model.
    forecast = pipeline.predict_df(
        context, id_column="encounter_id", timestamp_column="recorded_time",
        target="value", prediction_length=3, quantile_levels=[0.1, 0.5, 0.9],
        batch_size=batch_size,
    )
    required = {"encounter_id", "recorded_time", "predictions", "0.1", "0.5", "0.9"}
    if not required <= set(forecast):
        raise RuntimeError(f"Unexpected Chronos output schema: {list(forecast)}")
    forecast = forecast[list(["encounter_id", "recorded_time", "predictions", "0.1", "0.5", "0.9"])].copy()
    forecast["recorded_time"] = pd.to_datetime(forecast.recorded_time, utc=True)
    if not np.isfinite(forecast[["predictions", "0.1", "0.5", "0.9"]].to_numpy()).all():
        raise RuntimeError("Chronos generated nonfinite predictions")
    # Chronos-2's point prediction equals its median, and matches the
    # published notebook's 'predictions_max' aggregation.
    joined = forecast.merge(actual, on=["encounter_id", "recorded_time"],
                            how="outer", validate="one_to_one", indicator=True)
    if len(joined) != 3 * len(table) or not joined._merge.eq("both").all():
        raise RuntimeError("Predicted timestamps do not match the three future steps")
    joined = joined.drop(columns="_merge").rename(columns={"value": "observed_temperature"})
    joined["absolute_error"] = (joined.predictions - joined.observed_temperature).abs()
    maximum = forecast.groupby("encounter_id", as_index=False).predictions.max().rename(
        columns={"predictions": "predictions_max"})
    augmented = table.merge(maximum, on="encounter_id", validate="one_to_one")
    if len(augmented) != len(table):
        raise ValueError("Forecast merge lost encounters")
    # Reorder deterministically and retain original feature table intact.
    augmented = augmented.set_index("encounter_id").loc[table.encounter_id].reset_index()
    return joined, augmented


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "demo/data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "demo/forecast_output")
    parser.add_argument("--chronos-model", default="amazon/chronos-2", help="HF model identifier or local model directory")
    parser.add_argument("--device", default="cpu", help="cpu, cuda, mps or auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--dataloader-workers", type=int, default=0, help="Single-process loading by default for portable CPU execution")
    args = parser.parse_args()
    if min(args.batch_size, args.threads) < 1:
        parser.error("batch size and threads must be positive")
    import torch
    from chronos import Chronos2Pipeline
    from chronos.chronos2 import pipeline as chronos_module
    if args.dataloader_workers < 0:
        parser.error("dataloader workers must be nonnegative")
    # Chronos-forecasting 2.0.0 hardcodes one worker in inference. Configure
    # only its loader to run in-process by default (no model computation changes).
    original_loader = chronos_module.DataLoader
    def configured_loader(*positional, **kwargs):
        kwargs["num_workers"] = args.dataloader_workers
        return original_loader(*positional, **kwargs)
    chronos_module.DataLoader = configured_loader
    torch.set_num_threads(args.threads)
    print(f"Loading Chronos-2: {args.chronos_model} ({args.device})", flush=True)
    pipeline = Chronos2Pipeline.from_pretrained(args.chronos_model, device_map=args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    features = json.loads((args.data_dir / "feature_columns.json").read_text())
    if "predictions_max" in features:
        raise ValueError("Provide the original structured-only feature list")
    summary = []
    for cohort in COHORTS:
        table = pd.read_csv(args.data_dir / f"{cohort}.csv")
        context, actual = load_context(args.data_dir / "raw" / cohort, table)
        forecasts, augmented = forecast_one(pipeline, context, actual, table, args.batch_size)
        forecasts.to_csv(args.output_dir / f"{cohort}_forecasts.csv", index=False)
        augmented.to_csv(args.output_dir / f"{cohort}.csv", index=False)
        summary.append({"cohort": cohort, "encounters": len(table), "forecast_steps": len(forecasts),
                        "mae_celsius": forecasts.absolute_error.mean()})
        print(f"{cohort}: {len(augmented)} forecasts merged; MAE={summary[-1]['mae_celsius']:.3f} °C", flush=True)
    pd.DataFrame(summary).to_csv(args.output_dir / "forecast_metrics.csv", index=False)
    (args.output_dir / "feature_columns.json").write_text(json.dumps(features + ["predictions_max"], indent=2))
    (args.output_dir / "forecast_config.json").write_text(json.dumps({
        "model": args.chronos_model, "chronos_forecasting_version": importlib.metadata.version("chronos-forecasting"),
        "torch_version": torch.__version__, "device": args.device,
        "dataloader_workers": args.dataloader_workers, "forecast_cutoff_hours": 48, "forecast_horizon_hours": HORIZON,
        "forecast_feature": "max of three point/median forecasts",
    }, indent=2))


if __name__ == "__main__":
    main()
