"""Verify synthetic dataset invariants and test for target-window feature leakage."""
from pathlib import Path
import tempfile
import shutil
import numpy as np
import pandas as pd
from generate_synthetic_data import ROOT, prepare, feature_space, COHORTS, MEASURES

def main():
    data=ROOT/"demo/data"
    subjects=set(); encounters=set(); dates={}
    for name,(n,_,_) in COHORTS.items():
        raw=data/"raw"/name
        d=pd.read_csv(data/f"{name}.csv")
        idx=pd.read_csv(raw/"index_events.csv",parse_dates=["index_event","admission_time"])
        assert len(d)==n==len(idx)
        assert not d.encounter_id.duplicated().any()
        assert not set(d.subject_reference)&subjects
        assert not set(d.encounter_id)&encounters
        subjects.update(d.subject_reference); encounters.update(d.encounter_id)
        assert set(d.fever)=={0,1}
        assert (d.time_lag_1_bt_max>=38).all()
        assert np.isfinite(d[feature_space()].to_numpy()).all()
        dates[name]=(idx.index_event.min(),idx.index_event.max())
        reg=pd.read_csv(raw/"chronos_input.csv",parse_dates=["recorded_time"]).merge(idx[["encounter_id","index_event"]],on="encounter_id")
        assert (reg.groupby("encounter_id").recorded_time.diff().dropna()==pd.Timedelta(hours=8)).all()
        reg["offset"]=(reg.recorded_time-reg.index_event).dt.total_seconds()/3600
        assert reg.groupby("encounter_id").tail(3).groupby("encounter_id").offset.apply(list).apply(lambda x:x==[56,64,72]).all()
        assert (reg.groupby("encounter_id").nth(-4).offset==48).all()
        temp=pd.read_csv(raw/"body_temperature.csv",parse_dates=["recorded_time"]).merge(idx[["encounter_id","index_event"]],on="encounter_id")
        delta=(temp.recorded_time-temp.index_event).dt.total_seconds()/3600
        labels=temp.loc[(delta>48)&(delta<=72)].groupby("encounter_id").value.max().ge(38).astype(int)
        assert (d.fever==d.encounter_id.map(labels)).all()
    assert dates["development"][1]<dates["temporal_holdout"][0]
    # Perturb every target-window measurement in one full cohort; features must
    # remain unchanged even though future fever labels change.
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/"raw"; shutil.copytree(data/"raw/external",path)
        index=pd.read_csv(path/"index_events.csv",parse_dates=["index_event"]).set_index("encounter_id")
        for key in MEASURES:
            f=path/f"{key}.csv"; a=pd.read_csv(f,parse_dates=["recorded_time"])
            future=a.recorded_time>a.encounter_id.map(index.index_event)+pd.Timedelta(hours=48)
            a.loc[future,"value"]=40.5 if key=="body_temperature" else a.loc[future,"value"]*2
            a.to_csv(f,index=False)
        new=prepare(path,Path(td)/"perturbed.csv").set_index("encounter_id")
        old=pd.read_csv(data/"external.csv").set_index("encounter_id")
        np.testing.assert_allclose(new.loc[old.index,feature_space()],old[feature_space()],rtol=1e-8,atol=1e-9)
        assert (new.fever==1).all() and (old.fever!=new.fever).any()
    print("PASS: cohort separation, temporal ordering, eligibility, labels, regular forecast context, and target-window perturbation invariance.")

if __name__=="__main__":
    main()
