# Predicting Persistent Fever in Patients with Cancer  
*A Machine Learning Approach Using Electronic Health Records*

## Overview
This repository contains the code used for the study **“Predicting Persistent Fever in Patients with Cancer Receiving Antibiotics: A Machine Learning Approach.”**  
The project develops and externally validates machine-learning models to predict whether hospitalized patients with cancer will experience **persistent fever 48–72 hours after initiation of intravenous antibiotic therapy**, a clinically important reassessment time point that frequently determines antimicrobial escalation and diagnostic imaging.

The overarching aim is to evaluate whether routinely collected electronic health record (EHR) data can support **more targeted reassessment decisions**, with potential implications for antimicrobial stewardship and reduction of unnecessary diagnostic procedures in immunocompromised patients.

---

## Study Summary
- **Population:** Adult hospitalized patients with hematologic and solid malignancies receiving IV antibiotics  
- **Outcome:** Persistent fever at 48–72 hours after antibiotic initiation  
- **Data sources:**  
  - University Hospital Essen (Germany): model development and internal validation  
  - Brigham and Women’s Hospital (USA): external validation  
- **Methods:**  
  - Feature engineering from demographics, comorbidities, laboratory values, vital signs, and temperature trajectories  
  - Machine-learning models including gradient boosting, random forest, regularized logistic regression, and tabular foundation models  
  - Hybrid modeling incorporating short-term temperature forecasting  
  - Nested cross-validation, external validation, calibration assessment, and decision curve analysis  

---

## Repository Structure
```text
├── data-processing/          # Feature extraction and preprocessing pipelines
├── training-validation/      # Model training and evaluation
├── demo/                     # Fully synthetic raw + encounter-level data and runnable demo
├── requirements-demo-full.txt # TabPFN + Chronos-2 dependencies
├── requirements-demo.txt     # Lightweight CPU demo dependencies
└── requirements.txt          # Full study Python dependencies
```


> **Note:** Real patient-level data are not included in this repository. The public demo uses entirely fictional data.

---

## Computational reproducibility demo

To facilitate independent implementation of the analytical workflow without disclosing patient-level clinical data, we provide an independently simulated dataset comprising 500 hospital encounters and a runnable demo of the main foundation-model methodology. The dataset includes raw longitudinal measurements, 51 structured encounter-level predictors, and genuine Chronos-2-generated forecasts.

| Synthetic cohort | Encounters | Fictional patients |
|---|---:|---:|
| Development | 240 | 192 |
| Temporal holdout | 100 | 80 |
| External validation | 160 | 128 |
| Total | 500 | 400 |

All records are entirely fictional. The simulated cohorts do not represent the named study hospitals, and their estimates are not intended to reproduce the manuscript's numerical findings.

### Quick start: Chronos-2 and TabPFN

The primary demo runs actual pretrained Chronos-2 and TabPFN v2 models:

1. Forecast body temperature at 56, 64 and 72 hours after antibiotic initiation using only observations available through 48 hours.
2. Aggregate the maximum forecasted temperature into the encounter-level feature table.
3. Compare structured-only TabPFN (51 predictors) with hybrid TabPFN (52 predictors) on identical patient-grouped cross-validation folds, temporal holdout and external validation cohorts.
4. Save out-of-sample predictions, model evaluation metrics, calibration and discrimination plots, and paired patient-clustered bootstrap intervals.

Use Python 3.12 (the tested demo environment). From the repository root, create a separate environment. The following commands are for Linux CPU; on macOS and GPU systems, first install the appropriate PyTorch wheel for the platform.

```bash
python -m venv .venv-full
source .venv-full/bin/activate  # Windows: .venv-full\Scripts\activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-demo-full.txt
```

Run the complete foundation-model demo:

```bash
python demo/run_full_demo.py
```

For a compatible GPU, add `--chronos-device cuda --tabpfn-device cuda`. On first use, the models download pretrained weights from their upstream repositories; internet access or authorized locally cached weights are required. No model weights or credentials are included.

For a faster CPU smoke test, the following configuration was successfully executed on all 500 encounters:

```bash
python demo/run_full_demo.py --outer-splits 2 --inner-splits 2 \
  --tabpfn-estimators 1 --threads 4 --bootstraps 30 --include-lr
```

The smoke test generated 1,500 actual temperature forecasts and 500 out-of-sample predictions per classifier configuration. Reference outputs and model-checkpoint provenance are included in [demo/reference_foundation_output/](demo/reference_foundation_output/).

### Reuse precomputed Chronos-2 forecasts

The repository includes genuine Chronos-2 outputs and the corresponding augmented encounter tables, enabling users to evaluate TabPFN without rerunning Chronos-2.

```bash
python demo/run_full_demo.py --reuse-forecasts demo/precomputed_chronos
```

### Regenerate the synthetic data

```bash
python demo/generate_synthetic_data.py
python demo/verify_data.py
```

The generator calls the released preprocessing functions and creates both raw longitudinal data and the structured analysis tables. Synthetic records are independent of real patient-level datasets. The demo documents its assumptions, including the use of an illustrative comorbidity mapping and the adjustment of length of stay to avoid dependence on target-window observations.

### Lightweight alternative: logistic regression

For a CPU-only installation without foundation-model weights, create a separate environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-demo.txt
python demo/run_demo.py
```

### Demo files and results

- [demo/README.md](demo/README.md): complete usage instructions, dependencies, methodological assumptions and reproducibility notes.
- [demo/data_dictionary.md](demo/data_dictionary.md): expected input and feature definitions.
- [demo/data/](demo/data/): synthetic raw and encounter-level datasets.
- [demo/precomputed_chronos/](demo/precomputed_chronos/): genuine forecast outputs and augmented tables.
- [demo/reference_foundation_output/](demo/reference_foundation_output/): verified reference results.
- New results are saved under `demo/full_demo_output/` by default.

The demo provides computational reproducibility of the main workflow, not empirical replication of the reported clinical findings. The original notebook analyses remain available; the demo uses a separate compatible software environment and reduced validation settings. See [the demo documentation](demo/README.md) for all differences from the original study implementation.

---

## Data Availability
Due to legal and ethical restrictions, **raw patient-level data cannot be shared publicly**.  
A **pseudonymized dataset** may be made available for validation purposes upon reasonable request and subject to institutional approvals.

For data access inquiries, please contact the corresponding author.

---

## Reproducibility
This repository reflects the complete analytical pipeline used in the manuscript, including:
- Feature engineering  
- Model training and hyperparameter optimization  
- Internal and external validation  
- Decision curve analysis  

All analyses were performed in **Python 3.11**. Core dependencies include:
- `scikit-learn`
- `xgboost`
- `catboost`
- `chronos-forecasting`
- `tabpfn-extensions`
- `torch`
- `shap`
- `optuna`

The released study requirements are listed in `requirements.txt`. The separately tested demo environments are specified in `requirements-demo-full.txt` and `requirements-demo.txt`; see the demo documentation for software differences.

---

## Intended Use
This code is provided **for research and reproducibility purposes only**.  
The models are **not intended for direct clinical deployment** without prospective validation, local recalibration, and appropriate clinical governance.

---

## Citation
If you use this code, please cite the corresponding manuscript:

> Pucher G, et al. *Predicting Persistent Fever in Patients with Cancer Receiving Antibiotics: A Machine Learning Approach.* npj Digital Medicine.


---

## Contact
For questions regarding the code or the study:

**Christopher M. Sauer, MD, PhD**  
Laboratory for Clinical Research and Real-World Evidence  
Department of Hematology & Stem Cell Transplantation  
University Hospital Essen, Germany  
📧 christopher.sauer@uk-essen.de

**Gernot Pucher**  
Laboratory for Clinical Research and Real-World Evidence  
Department of Hematology & Stem Cell Transplantation  
University Hospital Essen, Germany  
📧 gernot.pucher@uk-essen.de
