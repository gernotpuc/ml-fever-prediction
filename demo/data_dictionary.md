# Data dictionary — fictional data
`demo/data/feature_columns.json` is the authoritative ordered feature list, taken directly from the released preprocessing notebook. All predictors are numeric; IDs are strings. Values are synthetic and units below are illustrative conventions, not a verified mapping of the manuscript's hospital data.

## Encounter table
| Column or family | Definition |
|---|---|
| encounter_id | Fictional unique hospital encounter identifier |
| subject_reference | Fictional patient ID; repeats across stays, used for grouping only |
| fever | 1 if any measured body temperature >=38 °C during (48,72] h after t0; 0 otherwise |
| cond_hemat, cond_leuk, cond_solid | One-hot non-leukemic hematologic, leukemic, solid malignancy categories |
| age | Age in years |
| sex_male | Binary indicator |
| elixhauser_score | Count of matched indicators in artificial demo-only lookup |
| length_stay | Days from synthetic admission to antibiotic start (demo override; see README) |
| time_lag_{1,2}_bt_max / bt_mean | Maximum / mean measured body temperature (°C) |
| time_lag_{1,2}_{krea,bili,leua,crp,hb,heart_rate,mean_arterial_pressure,so2}_max | Maximum backward-as-of-aligned measurement in the respective window |
| fever_variability_lag_{1,2} | Sample standard deviation of measured temperature (°C) |
| last_bt_fever_lag_1 | Last observed temperature in lag_1, not a binary flag |
| fever_diff_lag_{1,2} | Last minus first temperature (°C) |
| fever_percent_lag_{1,2} | Percentage of measurements >=38 °C (0 to 100) |
| fever_lag_{1,2}_{morning,afternoon,evening,night} | Maximum temperature in the UTC time-of-day bucket; missing bucket encoded as 0 by released code |
| fever_points_lag_{1,2} | Number of febrile temperature measurements |
| fever_change_lag_1 | Percent temperature change between first and last lag_1 measurements |
| fever_change_lag_all | Percent change as defined in the released code: (first lag_1 − last lag_2)/first lag_1 × 100 |
| fever_range_lag_{1,2} | Max minus min temperature (°C) |
| trend | Linear slope of temperature vs seconds within both predictor windows |
| skewness_lag_all | Skewness of temperature in both predictor windows |
| fourier_max_magnitude | Largest magnitude of FFT of temperature in both predictor windows |
| predictions_max (optional, not bundled) | Maximum point/median Chronos-2 forecast during the three future 8-hour steps |

Lag_2 = 0–24 h inclusive, lag_1 = >24–48 h inclusive. Target = >48–72 h inclusive. The original implementation's time-of-day buckets are night 00–04 and 23 h; morning 05–10; afternoon 11–16; evening 17–22. UTC timestamps throughout.

## Raw tables (each cohort)
| File | Columns | Example units / role |
|---|---|---|
| body_temperature.csv | encounter_id, subject_reference, recorded_time, value | °C |
| heart_rate.csv | same | beats/min |
| mean_arterial_pressure.csv | same | mmHg |
| so2.csv | same | % |
| crp.csv | same | mg/L |
| bili.csv | same | mg/dL |
| leua.csv | same | 10^9/L |
| krea.csv | same | mg/dL |
| hb.csv | same | g/dL |
| ab_groups.csv | same | fictitious IV antibiotic marker; first time defines t0 |
| patient_info.csv | subject_reference, birth_date, sex | fictional date, male/female |
| conditions_stay.csv | subject_reference, conditions | illustrative ICD-10 cancer code |
| conditions_past.csv | subject_reference, conditions | illustrative ICD-10 comorbidity codes |
| index_events.csv | encounter_id, subject_reference, index_event, admission_time | synthetic UTC timestamps |
| chronos_input.csv | encounter_id, recorded_time, value | temperature in °C, every 8 h; ends at t0+72 h |
| DEMO_ONLY_elixhauser_reference.xlsx | ICD-10-CM Diagnosis, demo_condition_1…4 | miniature artificial test fixture (not official HCUP) |

Demographics and diagnoses are consistent within each fictional patient. Measurements are generated from arbitrary latent severity and random fluctuations; they are not intended to represent real biological distributions or medical norms.
