"""Run actual Chronos-2 and TabPFN: structured-only vs forecast-augmented.

All outputs are for computational reproducibility on independently invented
synthetic data. No model is silently substituted when weights are unavailable.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, brier_score_loss, balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"
COHORTS = ["development", "temporal_holdout", "external"]


def run(cmd):
    print("Running:", " ".join(map(str, cmd)), flush=True)
    subprocess.run([sys.executable, *map(str, cmd)], check=True, cwd=ROOT)


def compare(structured_path, hybrid_path, destination, n_boot, seed):
    """Align the same encounter and fold across configurations; paired cluster CI."""
    keys = ["encounter_id", "subject_reference", "cohort", "repeat", "fold", "fever"]
    a = pd.read_csv(structured_path / "case_predictions.csv")
    b = pd.read_csv(hybrid_path / "case_predictions.csv")
    paired = a.merge(b, on=keys, suffixes=("_structured", "_hybrid"), how="outer",
                     validate="one_to_one", indicator=True)
    if len(paired) != len(a) or len(paired) != len(b) or not paired._merge.eq("both").all():
        raise ValueError("Configurations differ in encounters, labels or CV folds")
    paired = paired.drop(columns="_merge")
    paired.to_csv(destination / "paired_case_predictions.csv", index=False)
    rng = np.random.default_rng(seed)
    rows = []
    for (cohort, repeat), d in paired.groupby(["cohort", "repeat"]):
        d = d.reset_index(drop=True)
        y = d.fever.to_numpy()
        ps, ph = d.probability_structured.to_numpy(), d.probability_hybrid.to_numpy()
        ys, yh = d["Youden_structured"].to_numpy(), d["Youden_hybrid"].to_numpy()
        clusters = list(d.groupby("subject_reference").indices.values())

        def estimates(ix):
            yy = y[ix]
            if len(np.unique(yy)) < 2:
                return None
            def values(p, binary):
                precision, recall, _ = precision_recall_curve(yy, p[ix])
                return np.array([roc_auc_score(yy, p[ix]), auc(recall, precision),
                    brier_score_loss(yy, p[ix]), balanced_accuracy_score(yy, binary[ix])])
            return values(ps, ys), values(ph, yh)

        point_s, point_h = estimates(np.arange(len(d)))
        draws = []
        for _ in range(n_boot):
            ix = np.concatenate([clusters[j] for j in rng.integers(len(clusters), size=len(clusters))])
            result = estimates(ix)
            if result is not None:
                draws.append(result[1] - result[0])
        if not draws:
            raise RuntimeError("No valid paired bootstrap samples")
        lo, hi = np.quantile(np.vstack(draws), [.025, .975], axis=0)
        for j, metric in enumerate(["AUROC", "AUPRC", "Brier", "balanced_accuracy_Youden"]):
            rows.append(dict(cohort=cohort, repeat=repeat, metric=metric,
                structured=point_s[j], hybrid=point_h[j], difference_hybrid_minus_structured=point_h[j]-point_s[j],
                paired_ci_low=lo[j], paired_ci_high=hi[j], valid_bootstraps=len(draws)))
    result = pd.DataFrame(rows)
    result.to_csv(destination / "paired_comparison.csv", index=False)
    print(result.to_string(index=False), flush=True)


def validate_forecasts(data, forecasts):
    """Ensure cached forecast table corresponds to the original structured input."""
    features = json.loads((data / "feature_columns.json").read_text())
    if json.loads((forecasts / "feature_columns.json").read_text()) != features + ["predictions_max"]:
        raise ValueError("Forecast feature list does not extend the structured list")
    config = json.loads((forecasts / "forecast_config.json").read_text())
    if config["forecast_cutoff_hours"] != 48 or config["forecast_horizon_hours"] != [56, 64, 72]:
        raise ValueError("Unexpected cached forecast context/horizon")
    for cohort in COHORTS:
        left = pd.read_csv(data/f"{cohort}.csv").sort_values("encounter_id").reset_index(drop=True)
        right = pd.read_csv(forecasts/f"{cohort}.csv").sort_values("encounter_id").reset_index(drop=True)
        pd.testing.assert_frame_equal(left, right[left.columns], check_dtype=False, rtol=1e-8, atol=1e-9)
        if not np.isfinite(right.predictions_max).all():
            raise ValueError("Missing or invalid forecast feature")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEMO/"data")
    parser.add_argument("--output-dir", type=Path, default=DEMO/"full_demo_output")
    parser.add_argument("--chronos-model", default="amazon/chronos-2")
    parser.add_argument("--chronos-device", default="cpu")
    parser.add_argument("--tabpfn-device", default="cpu")
    parser.add_argument("--tabpfn-model-path", default="auto")
    parser.add_argument("--tabpfn-estimators", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--outer-splits", type=int, default=3)
    parser.add_argument("--inner-splits", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--bootstraps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reuse-forecasts", type=Path, help="Reuse genuine Chronos output directory, skipping model download")
    parser.add_argument("--include-lr", action="store_true", help="Also run the lightweight baseline")
    args = parser.parse_args()
    args.data_dir = args.data_dir.resolve()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    forecast_dir = args.reuse_forecasts.resolve() if args.reuse_forecasts else out/"chronos"
    if not args.reuse_forecasts:
        run([DEMO/"run_chronos.py", "--data-dir", args.data_dir, "--output-dir", forecast_dir,
             "--chronos-model", args.chronos_model, "--device", args.chronos_device,
             "--batch-size", args.batch_size, "--threads", args.threads])
    validate_forecasts(args.data_dir, forecast_dir)

    common = ["--outer-splits", args.outer_splits, "--inner-splits", args.inner_splits,
              "--repeats", args.repeats, "--bootstraps", args.bootstraps, "--seed", args.seed,
              "--threads", args.threads]
    def run_model(location, name, model):
        paths = ["--development", location/"development.csv", "--holdout", location/"temporal_holdout.csv",
                 "--external", location/"external.csv", "--features", location/"feature_columns.json"]
        model_args = ["--model", model]
        if model == "tabpfn":
            model_args += ["--device", args.tabpfn_device, "--tabpfn-model-path", args.tabpfn_model_path,
                           "--tabpfn-estimators", args.tabpfn_estimators]
        run([DEMO/"run_demo.py", *common, *paths, *model_args, "--output-dir", out/name])

    run_model(args.data_dir, "tabpfn_structured", "tabpfn")
    run_model(forecast_dir, "tabpfn_chronos", "tabpfn")
    if args.include_lr:
        run_model(args.data_dir, "logistic_regression", "lr")
    compare(out/"tabpfn_structured", out/"tabpfn_chronos", out, args.bootstraps, args.seed)
    (out/"full_demo_config.json").write_text(json.dumps({**vars(args), "forecast_directory": str(forecast_dir)}, default=str, indent=2))
    print("Full demonstration completed. All results are synthetic, not clinical evidence.")


if __name__ == "__main__":
    main()
