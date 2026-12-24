# NHANES MASLD model benchmark

Run date: 2026-12-23T11:28:05+11:00

## Task and data

- Target: Operationalized MASLD (CAP ≥274 dB/m, at least one cardiometabolic risk criterion, and alcohol below the sex-specific MASLD threshold). This is a cross-sectional operational phenotype, not a future clinical diagnosis.
- Eligible rows with a valid target and survey weight: 3,479.
- Development rows: 2,357; locked PSU-group test rows: 1,122.
- Survey weight used: `WTSAFPRP`. Evaluation uses weighted metrics; folds and test split keep masked PSU groups intact.
- CV: 2 repeats of 3-fold stratified group CV on development data.
- Weighting supports population-weighted point metrics, but these results do not include design-based confidence intervals.
- No model input includes outcome-derived fields.

## Changes implemented

- The cohort represents examined adults; optional component data are left-joined and survey design variables are retained.
- Predictors exclude CAP, metabolic-risk criteria, alcohol variables, and other outcome-derived fields to avoid target leakage.
- MASLD analysis requires a complete LUX exam and the fasting subsample; it uses `WTSAFPRP`.
- Train/test and CV folds keep each masked PSU together; model fitting and reported evaluation metrics use MEC sample weights.
- Numeric features use training-fold median imputation, scaling, and missingness indicators; categorical features are explicitly encoded/handled.
- Benchmarks compare regularized logistic regression, a random forest baseline, CatBoost, and the autoencoder-plus-logistic model.
- Binary tasks, including MASLD, are selected by out-of-fold average precision; the operating threshold is selected from development OOF predictions. Subtype tasks use macro F1.
- Reports include prevalence-sensitive and calibration metrics, and binary subgroup sensitivity/specificity by sex and race/ethnicity.
- Run MASLD with `python train_autoencoder.py --target masld`; legacy outcomes remain available with `--target binary` or `--target diagnosis`.

## Model comparison

| Model | CV selection metric | CV balanced accuracy | Test accuracy | Test balanced accuracy | Test macro F1 | Test average precision | Test ROC AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| logistic | average_precision=0.502 | 0.648 | 0.641 | 0.662 | 0.631 | 0.557 | 0.723 |
| random_forest | average_precision=0.521 | 0.682 | 0.631 | 0.638 | 0.615 | 0.523 | 0.701 |
| catboost | average_precision=0.542 | 0.692 | 0.621 | 0.666 | 0.618 | 0.542 | 0.719 |
| autoencoder | average_precision=0.408 | 0.623 | 0.590 | 0.639 | 0.588 | 0.466 | 0.695 |

### MASLD outcome details

- Test positive prevalence (survey-weighted): 32.8%.
- Majority-class test accuracy: 67.2%; this is a prevalence baseline, not a useful detector.
- Selected model: **catboost**, chosen using development-set cross-validated average_precision (not test results).
- Its validation-selected threshold was 0.240; test sensitivity/recall was 79.7%, precision 45.6%.
- The selected model is chosen by development CV average precision. Model rankings differ across CV, test metrics, and operating points, so there is no robust winner yet; do not select a model from the locked-test results.
- CAP threshold: 274 dB/m; complete elastography exams only.
- Cardiometabolic risk is present for BMI ≥25 (≥23 for non-Hispanic Asian adults), waist ≥94 cm for men (≥90 cm for Asian men) or ≥80 cm for women, HbA1c ≥5.7% or diabetes/borderline diabetes, measured BP ≥130/85 mmHg or treatment, or triglycerides ≥150 mg/dL, HDL <40 mg/dL for men/<50 mg/dL for women, or lipid treatment.
- Alcohol is below the MASLD threshold at <140 g/week for women or <210 g/week for men. Weekly intake is estimated from ALQ frequency midpoints × average drinks per drinking day × 14 g per standard drink; ALQ values of 15+ drinks/day are indeterminate.
- The MASLD cohort is the classifiable fasting/LUX intersection, not all examined MEC adults. It is an operational survey phenotype, not a clinically adjudicated diagnosis.
- Fasting-subsample outcome-status audit: no_steatosis=2279, masld=1089, invalid_elastography=524, indeterminate_alcohol=429, above_masld_alcohol_range=102, no_cardiometabolic_risk=9, indeterminate_cardiometabolic_risk=6.

### Subgroup check

| Group variable | Group | N | Weighted prevalence | Sensitivity | Specificity |
|---|---|---:|---:|---:|---:|
| RIAGENDR | 1.0 | 560 | 39.5% | 87.1% | 43.1% |
| RIAGENDR | 2.0 | 562 | 26.1% | 68.4% | 62.1% |
| RIDRETH3 | 1.0 | 143 | 33.7% | 98.9% | 34.5% |
| RIDRETH3 | 2.0 | 92 | 32.5% | 95.2% | 38.9% |
| RIDRETH3 | 3.0 | 403 | 35.9% | 76.2% | 59.0% |
| RIDRETH3 | 4.0 | 287 | 22.3% | 73.2% | 49.8% |
| RIDRETH3 | 6.0 | 133 | 26.2% | 75.8% | 54.6% |
| RIDRETH3 | 7.0 | 64 | 25.0% | 88.4% | 49.7% |

## Interpretation and limitations

- Compare models using cross-validation only; the locked test set is for final reporting.
- The target is derived from transient elastography, cardiometabolic measures, and self-reported alcohol intake; it is not clinically adjudicated.
- NHANES weights/design variables improve population relevance, but this benchmark is not a full survey-sampling variance analysis.
- Results are exploratory and are not for clinical use. External validation and clinical outcome adjudication are needed.
- These model settings were benchmarked with fixed modest configurations; they were not exhaustively tuned.

## Models not run

- `tabpfn`: Not run: TabPFN model-weight license acceptance is required.

## Literature and data documentation

- Grinsztajn et al. (2022), [Why do tree-based models still outperform deep learning on tabular data?](https://arxiv.org/abs/2207.08815).
- McElfresh et al. (NeurIPS Datasets and Benchmarks 2023), [When Do Neural Nets Outperform Boosted Trees on Tabular Data?](https://arxiv.org/abs/2305.02997).
- Rinella et al. (2023), [A multisociety Delphi consensus statement on new fatty liver disease nomenclature](https://pubmed.ncbi.nlm.nih.gov/37363821/).
- CDC NHANES 2017–March 2020 codebooks: [LUX](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_LUX.htm), [TRIGLY and fasting weight](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_TRIGLY.htm), [alcohol](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_ALQ.htm), [blood pressure and cholesterol](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_BPQ.htm), [blood pressure measurement](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_BPXO.htm), [diabetes](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_DIQ.htm), [glycohemoglobin](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_GHB.htm), [HDL](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_HDL.htm), and [demographics/weights](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_DEMO.htm).
