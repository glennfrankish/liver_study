# NHANES liver-outcome model benchmark

Run date: 2026-12-23T10:25:58+11:00

## Task and data

- Target: Subtype among participants reporting a liver condition (MCQ160L=1). This is cross-sectional self/proxy report, not a future clinical diagnosis.
- Eligible rows with a valid target and MEC weight: 439.
- Development rows: 291; locked PSU-group test rows: 148.
- Survey weight used: `WTMECPRP`. Evaluation uses weighted metrics; folds and test split keep masked PSU groups intact.
- CV: 2 repeats of 3-fold stratified group CV on development data.
- Weighting supports population-weighted point metrics, but these results do not include design-based confidence intervals.
- No model input includes `MCQ160L`, `diagnosis_type`, or any `MCQ510*` target-derived field.

## Changes implemented

- The cohort represents examined adults; optional component data are left-joined, triglycerides are excluded, and MEC weight/design variables are retained.
- The model uses `WTMECPRP` for the combined 2017–March 2020 MEC sample rather than a fasting-subsample weight.
- Train/test and CV folds keep each masked PSU together; model fitting and reported evaluation metrics use MEC sample weights.
- Numeric features use training-fold median imputation, scaling, and missingness indicators; categorical features are explicitly encoded/handled.
- Benchmarks compare regularized logistic regression, CatBoost, and the autoencoder-plus-logistic model.
- Model selection uses out-of-fold average precision (binary) or macro F1 (subtype); the binary operating threshold is selected from development OOF predictions.
- Reports include prevalence-sensitive and calibration metrics, and binary subgroup sensitivity/specificity by sex and race/ethnicity.
- Run the benchmark with `python train_autoencoder.py --target binary`; use `--target diagnosis` for the positive-only subtype analysis.

## Model comparison

| Model | CV selection metric | CV balanced accuracy | Test accuracy | Test balanced accuracy | Test macro F1 | Test average precision | Test ROC AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| logistic | macro_f1=0.607 | 0.609 | 0.586 | 0.586 | 0.586 | n/a | n/a |
| catboost | macro_f1=0.679 | 0.681 | 0.633 | 0.627 | 0.624 | n/a | n/a |
| autoencoder | macro_f1=0.537 | 0.537 | 0.622 | 0.626 | 0.622 | n/a | n/a |

### Subtype outcome details

- Only participants with `MCQ160L=1` and an observed subtype label are included (439 total; 148 locked-test rows).
- Observed labels: MCQ510A=193, unspecified_liver_condition=246.
- This is a small self-reported subtype cohort; test metrics have high sampling uncertainty and should be treated as exploratory.

## Interpretation and limitations

- Compare models using cross-validation only; the locked test set is for final reporting.
- The reported target is questionnaire response, not verified liver disease or incident disease.
- NHANES weights/design variables improve population relevance, but this benchmark is not a full survey-sampling variance analysis.
- Results are exploratory and are not for clinical use. External validation and clinical outcome adjudication are needed.
- These model settings were benchmarked with fixed modest configurations; they were not exhaustively tuned.

## Models not run

- `tabpfn`: Not run: TabPFN model-weight license acceptance is required.

## Literature and data documentation

- Grinsztajn et al. (2022), [Why do tree-based models still outperform deep learning on tabular data?](https://arxiv.org/abs/2207.08815).
- McElfresh et al. (NeurIPS Datasets and Benchmarks 2023), [When Do Neural Nets Outperform Boosted Trees on Tabular Data?](https://arxiv.org/abs/2305.02997).
- CDC, [2017–March 2020 NHANES Medical Conditions codebook](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_MCQ.htm) and [Demographic Variables and Sample Weights codebook](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_DEMO.htm).
