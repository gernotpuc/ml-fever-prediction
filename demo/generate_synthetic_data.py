"""Generate fictional EHR streams and use the released feature engineering.

No clinical data, aggregate-derived parameters or pretrained weights are read.
All quantities are arbitrary simulation parameters, not clinical estimates.
"""
from __future__ import annotations
import argparse
import ast
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data-processing"))
import preprocessing as pp

MEASURES = ("body_temperature", "heart_rate", "mean_arterial_pressure", "so2",
            "crp", "bili", "leua", "krea", "hb")
COHORTS = {"development": (240, "2030-01-01", 0.0),
           "temporal_holdout": (100, "2032-01-01", -0.15),
           "external": (160, "2031-01-01", -0.30)}
IDS = ["encounter_id", "subject_reference"]

def feature_space():
    """Read the explicit published feature list, never infer from all columns."""
    nb = json.loads((ROOT / "data-processing/run_preprocessing.ipynb").read_text())
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            for node in ast.parse("".join(cell["source"])).body:
                if isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "feature_space" for t in node.targets
                ):
                    return ast.literal_eval(node.value)
    raise RuntimeError("Published feature_space not found")

def generate_raw(path, n, start, shift, rng, cohort):
    path.mkdir(parents=True, exist_ok=True)
    records = {k: [] for k in (*MEASURES, "conditions_stay", "conditions_past",
                                 "patient_info", "ab_groups", "index_events")}
    # Repeat admissions deliberately exercise grouped CV. Cohorts have disjoint IDs.
    n_patients = int(n * .80)
    members = np.r_[np.arange(n_patients), rng.choice(n_patients, n-n_patients)]
    rng.shuffle(members)
    subjects = {}
    diagnoses = ["C92.0", "C83.3", "C34.9"]
    past_codes = ["I10", "E11.9", "N18.3", "J44.9"]
    for p in range(n_patients):
        pid = f"Patient/SYN-{cohort}-{p:04d}"
        age = int(rng.integers(25, 85))
        sex = rng.choice(["male", "female"])
        birth = pd.Timestamp(f"{2030-age}-01-01", tz="UTC")
        dx = rng.choice(diagnoses, p=[.30,.48,.22])
        z = rng.normal()
        subjects[p] = (pid, dx, z)
        records["patient_info"].append(dict(subject_reference=pid, birth_date=birth, sex=sex))
        records["conditions_stay"].append(dict(subject_reference=pid, conditions=dx))
        for code in past_codes:
            if rng.random() < .18 + .003*(age-25):
                records["conditions_past"].append(dict(subject_reference=pid, conditions=code))
    # For demonstration only; NOT the official HCUP reference.
    ref = pd.DataFrame({
        "ICD-10-CM Diagnosis": past_codes,
        **{f"demo_condition_{i+1}": [int(j==i) for j in range(4)] for i in range(4)}
    })
    ref.to_excel(path / "DEMO_ONLY_elixhauser_reference.xlsx", index=False)
    last_index = {}
    for i, p in enumerate(members):
        pid, dx, frailty = subjects[p]
        eid = f"SYN-{cohort}-{i:04d}"
        t0 = pd.Timestamp(start, tz="UTC") + pd.Timedelta(days=2*i, hours=int(rng.integers(0,24)))
        if p in last_index:
            t0 = max(t0, last_index[p] + pd.Timedelta(days=14))
        last_index[p] = t0
        # Admission precedes treatment; each admission has its own independent course.
        before = int(rng.choice([8,16,24,32,40,48,56,64,72]))
        admit = t0 - pd.Timedelta(hours=before)
        records["index_events"].append(dict(encounter_id=eid, subject_reference=pid,
                                            index_event=t0, admission_time=admit))
        for h in range(0,73,8):
            records["ab_groups"].append(dict(encounter_id=eid, subject_reference=pid,
                                              recorded_time=t0+pd.Timedelta(hours=h),
                                              value="SYNTHETIC_IV_ANTIBIOTIC"))
        h = np.arange(-before,73,4)
        severity = .5*frailty + rng.normal(0,.8) + shift
        course = rng.normal(0,.25)
        day1 = 37.85 + .25*severity + rng.normal(0,.15)
        day2 = 37.65 + .35*severity + course
        day3 = 37.55 + .35*severity + .55*course + rng.normal(0,.48)
        mean = np.select([h<=24,h<=48],[day1,day2], default=day3)
        bt = np.clip(mean+.13*np.sin(2*np.pi*(h+t0.hour-12)/24)+rng.normal(0,.24,len(h)),35.5,40.8)
        bt = np.round(bt,2)
        lag1 = np.flatnonzero((h>24)&(h<=48))
        # Explicit eligibility: at least one febrile observation during lag_1.
        if bt[lag1].max()<38:
            bt[rng.choice(lag1)] = round(float(rng.uniform(38.01,38.30)),2)
        lab_base = {
            "crp": np.exp(4.0+.45*severity+rng.normal(0,.4)),
            "bili": np.exp(-.4+.12*severity+rng.normal(0,.35)),
            "leua": np.exp(1.0+.3*severity+(.3 if dx=="C34.9" else -.3)+rng.normal(0,.8)),
            "krea": np.exp(-.12+.14*frailty+rng.normal(0,.25)),
            "hb": 10.1-.35*severity+rng.normal(0,.8),
        }
        def add(key, hour, value):
            records[key].append(dict(encounter_id=eid, subject_reference=pid,
                recorded_time=t0+pd.Timedelta(hours=int(hour)), value=round(float(value),3)))
        for j, hour in enumerate(h):
            add("body_temperature", hour, bt[j])
            add("heart_rate",hour,np.clip(84+5*severity+8*(bt[j]-37)+rng.normal(0,8),45,160))
            add("mean_arterial_pressure",hour,np.clip(87-3*severity+rng.normal(0,8),50,125))
            add("so2",hour,np.clip(97-.4*severity+rng.normal(0,1.3),85,100))
            if hour % 12 == 0 or hour==h[0]:
                for key, base in lab_base.items():
                    # Omit occasional follow-up lab draws, not the initial measurement.
                    if hour!=h[0] and rng.random()<.12:
                        continue
                    add(key,hour,max(.05,base*(1+rng.normal(0,.10))))
    for name, rows in records.items():
        pd.DataFrame(rows).to_csv(path/f"{name}.csv",index=False)

def prepare(path, out):
    """Call released preprocessing functions in the notebook's order."""
    read = lambda k: pd.read_csv(path / f"{k}.csv")
    temp = read("body_temperature")
    ab = read("ab_groups")
    pre = pp.preprocess_from_dataframes(temp, read("heart_rate"), read("so2"),
        read("mean_arterial_pressure"), read("crp"), read("bili"), read("leua"),
        read("krea"), read("hb"), ab)
    d = pp.create_time_lags_and_merge_features(pre.temp, pre.heart_rates, pre.so2,
        pre.bp, pre.bili, pre.crp, pre.hb, pre.krea, pre.leua, pre.ab_groups)
    fourier = d.groupby("encounter_id", group_keys=False).apply(pp.create_fourier_features_for_group)
    d = d.merge(fourier, left_on="encounter_id", right_index=True)
    d = pp.ffill_impute_within_encounter(d)
    d = pp.add_statistical_lag_features(d)
    d = pp.create_features(d)
    d = pp.calculate_elixhauser_score(d, read("conditions_past"),
        reference_xlsx_path=str(path/"DEMO_ONLY_elixhauser_reference.xlsx"))
    features = feature_space()
    table, _ = pp.add_static_covariates(d, feature_space=features,
        df_conditions=read("conditions_stay"),df_bd=read("patient_info"))
    assert not table.encounter_id.duplicated().any()
    # Published helper uses first TARGET measurement for length_stay; use known
    # admission-to-antibiotic interval instead to avoid target-window information.
    index = read("index_events").set_index("encounter_id")
    index["index_event"] = pd.to_datetime(index.index_event,utc=True)
    index["admission_time"] = pd.to_datetime(index.admission_time,utc=True)
    los = (index.index_event-index.admission_time).dt.total_seconds()/86400
    table["length_stay"] = table.encounter_id.map(los)
    table["fever"] = table.fever.astype(int)
    for c in features:
        table[c]=pd.to_numeric(table[c]).astype(float)
    assert np.isfinite(table[features].to_numpy()).all()
    # Independent reference checks against raw timestamps.
    ts = temp.merge(index[["index_event"]],left_on="encounter_id",right_index=True)
    ts["recorded_time"] = pd.to_datetime(ts.recorded_time,utc=True)
    ts["hour"] = (ts.recorded_time-ts.index_event).dt.total_seconds()/3600
    true = ts.loc[ts.hour.between(48,72,inclusive="right")].groupby("encounter_id").value.max().ge(38)
    assert (table.fever == table.encounter_id.map(true).astype(int)).all()
    assert (table.time_lag_1_bt_max >= 38).all()
    assert len(table)==len(index)
    # Regular 8-hour series compatible with the released Chronos notebook.
    # Last three observations are +56,+64,+72h; no rows after +72h.
    regular = ts.loc[ts.hour.mod(8)==0, ["encounter_id","recorded_time","value"]]
    regular = regular.sort_values(["encounter_id","recorded_time"])
    regular.to_csv(path/"chronos_input.csv",index=False)
    table = table[IDS+features+["fever"]].sort_values("encounter_id")
    table.to_csv(out,index=False,float_format="%.10g")
    return table

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=ROOT/"demo/data")
    parser.add_argument("--seed",type=int,default=2026)
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(args.seed)
    summaries=[]
    for name,(n,start,shift) in COHORTS.items():
        path=args.output_dir/"raw"/name
        generate_raw(path,n,start,shift,rng,name)
        table=prepare(path,args.output_dir/f"{name}.csv")
        summaries.append(dict(cohort=name,encounters=len(table),patients=table.subject_reference.nunique(),
                             fever_positive=int(table.fever.sum()),fever_prevalence=table.fever.mean()))
    (args.output_dir/"feature_columns.json").write_text(json.dumps(feature_space(),indent=2)+"\n")
    pd.DataFrame(summaries).to_csv(args.output_dir/"cohort_summary.csv",index=False)
    print(pd.DataFrame(summaries).to_string(index=False))
    print("Synthetic data generated; no clinical performance inference is possible.")

if __name__=="__main__":
    main()
