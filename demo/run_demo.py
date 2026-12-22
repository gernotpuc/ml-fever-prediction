"""CPU smoke test using the released LR notebook's actual model/tuning helpers.

Optional TabPFN execution requires model installation and access. The demo
evaluates a fictitious cohort only; it is not evidence of clinical performance.
"""
from __future__ import annotations
import argparse
import ast
import json
from pathlib import Path
from typing import Dict, List, Tuple
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import optuna
from optuna.samplers import TPESampler
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (confusion_matrix, roc_auc_score, precision_recall_curve,
    auc, accuracy_score, precision_score, recall_score, f1_score, matthews_corrcoef,
    brier_score_loss, RocCurveDisplay, PrecisionRecallDisplay)
from sklearn.calibration import CalibrationDisplay

ROOT=Path(__file__).resolve().parents[1]
META=["encounter_id","subject_reference","fever"]
FUNCTIONS=["as_numpy","safe_confusion","stable_auprc","point_metrics",
    "thresholds_from_predictions","_prepare_cluster_indices","cluster_bootstrap_indices",
    "bootstrap_metric_distribution","summarize_bootstrap","build_lr_pipeline",
    "make_objective_lr","oof_predict_proba_fixed_params"]

def load_study_helpers():
    """Load only named function definitions, not paths, global config or notebook runs."""
    path=ROOT/"training-validation/lr_internal.ipynb"
    nb=json.loads(path.read_text())
    nodes={}
    for c in nb["cells"]:
        if c["cell_type"]=="code":
            for node in ast.parse("".join(c["source"])).body:
                if isinstance(node,ast.FunctionDef) and node.name in FUNCTIONS:
                    nodes[node.name]=node
    if set(nodes)!=set(FUNCTIONS):
        raise RuntimeError(f"Missing released helper(s): {set(FUNCTIONS)-set(nodes)}")
    env=dict(globals())
    exec(compile(ast.Module(body=list(nodes.values()),type_ignores=[]),str(path),"exec"),env)
    return env

def validate(path, features):
    df=pd.read_csv(path)
    if not set(META+features)<=set(df):
        raise ValueError(f"{path}: missing columns {set(META+features)-set(df)}")
    if df[META].isna().any().any() or df.encounter_id.duplicated().any():
        raise ValueError(f"{path}: missing IDs/outcome or duplicate encounters")
    if set(df.fever.unique())!={0,1}:
        raise ValueError(f"{path}: both binary classes required")
    df[features]=df[features].apply(pd.to_numeric)
    if not np.isfinite(df[features].to_numpy(dtype=float)).all():
        raise ValueError(f"{path}: nonfinite features; map/impute real data first")
    return df.reset_index(drop=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    data=ROOT/"demo/data"
    parser.add_argument("--development",type=Path,default=data/"development.csv")
    parser.add_argument("--holdout",type=Path,default=data/"temporal_holdout.csv")
    parser.add_argument("--external",type=Path,default=data/"external.csv")
    parser.add_argument("--features",type=Path,default=data/"feature_columns.json")
    parser.add_argument("--output-dir",type=Path,default=ROOT/"demo/demo_output")
    parser.add_argument("--outer-splits",type=int,default=3)
    parser.add_argument("--inner-splits",type=int,default=3)
    parser.add_argument("--repeats",type=int,default=1)
    parser.add_argument("--trials",type=int,default=4)
    parser.add_argument("--bootstraps",type=int,default=100)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--model",choices=["lr","tabpfn"],default="lr")
    parser.add_argument("--device",default="auto")
    parser.add_argument("--tabpfn-model-path",default="auto",help="Optional authorized local TabPFN v2 checkpoint")
    parser.add_argument("--tabpfn-estimators",type=int,default=4,help="TabPFN ensemble size (v2 default: 4)")
    parser.add_argument("--threads",type=int,default=4)
    args=parser.parse_args()
    if min(args.outer_splits,args.inner_splits)<2 or min(args.trials,args.repeats,args.bootstraps,args.tabpfn_estimators,args.threads)<1:
        parser.error("at least two splits and positive trials, repeats and bootstraps required")
    features=json.loads(args.features.read_text())
    allowed=set(json.loads((data/"feature_columns.json").read_text()))|{"predictions_max"}
    if not isinstance(features,list) or not features or len(set(features))!=len(features) or not set(features)<=allowed:
        raise ValueError("Use the explicit study feature list (optionally predictions_max after genuine forecasting).")
    cohorts={k:validate(v,features) for k,v in [("development",args.development),
              ("temporal_holdout",args.holdout),("external",args.external)]}
    for i,(name,df) in enumerate(cohorts.items()):
        for other in list(cohorts.values())[i+1:]:
            if set(df.subject_reference)&set(other.subject_reference) or set(df.encounter_id)&set(other.encounter_id):
                raise ValueError(f"Overlapping IDs between {name} and another cohort")
    H=load_study_helpers()
    if args.model=="tabpfn":
        import torch
        from tabpfn import TabPFNClassifier
        torch.set_num_threads(args.threads)
        def new_tabpfn(seed):
            return TabPFNClassifier(device=args.device, model_path=args.tabpfn_model_path,
                                    n_estimators=args.tabpfn_estimators, random_state=seed,
                                    n_jobs=args.threads)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    warnings.filterwarnings("ignore",category=FutureWarning)
    out=args.output_dir
    out.mkdir(parents=True,exist_ok=True)
    dev=cohorts["development"]
    X,y,g=dev[features],dev.fever.to_numpy(),dev.subject_reference.to_numpy()
    predictions=[]; thresholds=[]; diagnostics=[]; metrics=[]
    def fit_and_threshold(X,y,g,seed):
        if args.model=="lr":
            study=optuna.create_study(direction="maximize",sampler=TPESampler(seed=seed))
            study.optimize(H["make_objective_lr"](X,pd.Series(y,index=X.index),g,args.inner_splits,seed),
                           n_trials=args.trials,show_progress_bar=False)
            params=study.best_params
            oof=H["oof_predict_proba_fixed_params"](X,y,g,params,args.inner_splits,seed)
            model=H["build_lr_pipeline"](params,seed)
            model.fit(X,y)
        else:
            params={"device":args.device,"n_estimators":args.tabpfn_estimators,
                    "model_path":args.tabpfn_model_path,"random_state":seed}
            oof=np.full(len(y),np.nan)
            cv=StratifiedGroupKFold(n_splits=args.inner_splits,shuffle=True,random_state=seed)
            for tr,va in cv.split(X,y,g):
                assert not set(g[tr])&set(g[va])
                if len(np.unique(y[tr]))<2 or len(np.unique(y[va]))<2:
                    raise ValueError("TabPFN inner fold has only one class; reduce splits.")
                m=new_tabpfn(seed)
                m.fit(X.iloc[tr].to_numpy(),y[tr])
                oof[va]=m.predict_proba(X.iloc[va].to_numpy())[:,1]
            model=new_tabpfn(seed)
            model.fit(X.to_numpy(),y)
        assert np.isfinite(oof).all()
        return model,H["thresholds_from_predictions"](y,oof),params
    def prediction(model,df,indices,cohort,repeat,fold,thr,params):
        rows=df.iloc[indices][META].copy()
        xx=df.iloc[indices][features]
        p=model.predict_proba(xx if args.model=="lr" else xx.to_numpy())[:,1]
        rows["probability"]=p; rows["cohort"]=cohort; rows["repeat"]=repeat; rows["fold"]=fold
        for rule,t in thr.items():
            rows[rule]=(p>=t).astype(int)
            thresholds.append(dict(cohort=cohort,repeat=repeat,fold=fold,rule=rule,
                                   threshold=t,params=json.dumps(params)))
        predictions.append(rows)
    for rep in range(args.repeats):
        seed=args.seed+rep
        cv=StratifiedGroupKFold(n_splits=args.outer_splits,shuffle=True,random_state=seed)
        for fold,(tr,te) in enumerate(cv.split(X,y,g),1):
            overlap=len(set(g[tr])&set(g[te]))
            assert overlap==0
            if len(np.unique(y[tr]))<2 or len(np.unique(y[te]))<2:
                raise ValueError("Outer fold has only one outcome class; reduce splits.")
            diagnostics.append(dict(repeat=rep,fold=fold,train_encounters=len(tr),
                    validation_encounters=len(te),overlapping_patients=overlap))
            model,thr,params=fit_and_threshold(X.iloc[tr],y[tr],g[tr],seed)
            prediction(model,dev,te,"development_cv",rep,fold,thr,params)
        print(f"Finished grouped nested CV repeat {rep+1}/{args.repeats}",flush=True)
    model,thr,params=fit_and_threshold(X,y,g,args.seed)
    for name in ("temporal_holdout","external"):
        df=cohorts[name]
        prediction(model,df,np.arange(len(df)),name,0,0,thr,params)
    pred=pd.concat(predictions,ignore_index=True)
    for (cohort,repeat),df in pred.groupby(["cohort","repeat"]):
        assert not df.encounter_id.duplicated().any()
        expected=len(dev) if cohort=="development_cv" else len(cohorts[cohort])
        assert len(df)==expected
        yy,pp,gg=df.fever.to_numpy(),df.probability.to_numpy(),df.subject_reference.to_numpy()
        for rule in ("Default-0.5","MCC-optimal","Youden"):
            yp=df[rule].to_numpy()
            point=H["point_metrics"](yy,pp,yp)
            keys=["auc","auprc","accuracy","sensitivity","specificity","mcc","brier"]
            boot=H["bootstrap_metric_distribution"](yy,pp,yp,gg,keys,args.bootstraps,args.seed)
            ci=boot.groupby("metric").boot_value.quantile([.025,.975]).unstack()
            for k in keys:
                metrics.append(dict(cohort=cohort,repeat=repeat,rule=rule,metric=k,
                                    point=point[k],ci_low=ci.loc[k,.025],ci_high=ci.loc[k,.975]))
    pred.to_csv(out/"case_predictions.csv",index=False)
    pd.DataFrame(thresholds).to_csv(out/"thresholds.csv",index=False)
    pd.DataFrame(diagnostics).to_csv(out/"grouped_cv_fold_diagnostics.csv",index=False)
    summary=pd.DataFrame(metrics)
    summary.to_csv(out/"metrics_patient_cluster_bootstrap.csv",index=False)
    fig,ax=plt.subplots(1,3,figsize=(14,4.5))
    for name,df in pred.loc[pred.repeat==0].groupby("cohort"):
        RocCurveDisplay.from_predictions(df.fever,df.probability,name=name,ax=ax[0])
        PrecisionRecallDisplay.from_predictions(df.fever,df.probability,name=name,ax=ax[1])
        CalibrationDisplay.from_predictions(df.fever,df.probability,n_bins=5,name=name,ax=ax[2])
    fig.suptitle("Synthetic data — methodology demonstration only")
    fig.tight_layout(); fig.savefig(out/"roc_pr_calibration.png",dpi=150); plt.close(fig)
    import importlib.metadata as md
    versions={p:md.version(p) for p in ["numpy","pandas","scikit-learn","optuna"]}
    if args.model=="tabpfn":
        versions.update({p:md.version(p) for p in ["tabpfn","torch"]})
    (out/"run_config.json").write_text(json.dumps({**vars(args),"features_used":features,"versions":versions},default=str,indent=2))
    print(summary.query("rule == 'Default-0.5' and metric == 'auc'").to_string(index=False))
    print(f"Demo completed: {len(pred)} predictions; outputs in {out}")
    print("All metrics describe fictional data only.")

if __name__=="__main__":
    main()
