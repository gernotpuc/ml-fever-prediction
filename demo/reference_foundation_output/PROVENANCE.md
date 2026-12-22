# Reference foundation-model smoke test

Executed on CPU with Python 3.12.16 and the versions specified in requirements-demo-full.txt (PyTorch 2.7.1+cpu).

Command:
```bash
python demo/run_full_demo.py --outer-splits 2 --inner-splits 2 \
  --tabpfn-estimators 1 --threads 4 --bootstraps 30 --include-lr
```

All models ran on the 500 synthetic encounters. Chronos-2 generated 1,500 three-step predictions (one point and three quantiles per future step). Both variants of TabPFN and the logistic regression produced 500 out-of-sample encounter predictions each. The model weights were cached from upstream repositories, not supplied by the study and not bundled in this package:

- Chronos-2: amazon/chronos-2, cached revision 29ec3766d36d6f73f0696f85560a422f50e8498c; model.safetensors cache content SHA256 ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42.
- TabPFN v2 classifier: tabpfn-v2-classifier.ckpt; SHA256 f65a35685aeef42e31b796d9bfa34e68d6fc780bc98e7bff7763802964cf435f.

Genuine Chronos forecasts and augmented feature tables are in ../precomputed_chronos/. Configuration paths are made relative to the repository for portability. All outputs are synthetic and not estimates of clinical or manuscript performance. No tuning was performed to force a predictive improvement from adding forecasting.
