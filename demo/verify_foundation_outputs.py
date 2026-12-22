"""Validate generated forecast and paired comparison files without model downloads."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from run_chronos import ROOT, COHORTS, HORIZON, load_context
from run_full_demo import validate_forecasts

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT/"demo/data")
    parser.add_argument("--forecast-dir", type=Path, default=ROOT/"demo/precomputed_chronos")
    parser.add_argument("--results-dir", type=Path, default=ROOT/"demo/reference_foundation_output")
    args = parser.parse_args()
    validate_forecasts(args.data_dir, args.forecast_dir)
    for cohort in COHORTS:
        tab = pd.read_csv(args.data_dir/f"{cohort}.csv")
        ctx, truth = load_context(args.data_dir/"raw"/cohort, tab)
        pred = pd.read_csv(args.forecast_dir/f"{cohort}_forecasts.csv", parse_dates=["recorded_time"])
        assert len(pred) == 3*len(tab)
        assert pred.groupby("encounter_id").hour.apply(lambda x: tuple(sorted(x)) == HORIZON).all()
        assert np.isfinite(pred[["predictions","0.1","0.5","0.9"]]).all().all()
        assert np.allclose(pred.predictions, pred["0.5"], rtol=1e-5, atol=1e-5)
        merge = pred.merge(truth, on=["encounter_id","recorded_time"], validate="one_to_one")
        assert len(merge)==len(pred) and np.allclose(merge.observed_temperature,merge.value)
        expected = pred.groupby("encounter_id").predictions.max().sort_index()
        actual = pd.read_csv(args.forecast_dir/f"{cohort}.csv").set_index("encounter_id").predictions_max.sort_index()
        pd.testing.assert_series_equal(expected, actual, check_names=False, rtol=1e-9, atol=1e-9)
    for config in ("tabpfn_structured","tabpfn_chronos"):
        diag = pd.read_csv(args.results_dir/config/"grouped_cv_fold_diagnostics.csv")
        assert diag.overlapping_patients.eq(0).all()
        cases = pd.read_csv(args.results_dir/config/"case_predictions.csv")
        assert cases.probability.between(0,1).all()
        cv = cases[cases.cohort=="development_cv"]
        assert (cv.groupby(["repeat","subject_reference"]).fold.nunique()==1).all()
    paired = pd.read_csv(args.results_dir/"paired_case_predictions.csv")
    assert set(paired.cohort)=={"development_cv","temporal_holdout","external"}
    for (_,rep), group in paired.groupby(["cohort","repeat"]):
        assert not group.encounter_id.duplicated().any()
    comparison = pd.read_csv(args.results_dir/"paired_comparison.csv")
    np.testing.assert_allclose(comparison.hybrid-comparison.structured, comparison.difference_hybrid_minus_structured)
    print("PASS: genuine forecast outputs, timestamps, maximum aggregation, patient-grouped split invariants, and paired comparison.")

if __name__=="__main__":
    main()
