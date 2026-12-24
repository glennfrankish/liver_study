# MASLD feature-block optimization with reinforcement learning

Run date: 2026-12-23T11:58:07+11:00

## Study question

Can an RL agent select additional NHANES feature blocks that improve MASLD classification over the current CatBoost baseline?

## Cohort and evaluation

- Target: the existing operational MASLD definition (CAP threshold 274 dB/m, cardiometabolic risk, and sex-specific alcohol threshold).
- Classifiable fasting/LUX participants: 3,479; development: 2,357; locked test: 1,122.
- Survey weight: `WTSAFPRP`. All evaluation metrics are weighted; PSU groups remain intact in the development/test split and cross-validation.
- RL reward is the change in weighted out-of-fold average precision (AP) on development-only, 3-fold PSU-grouped cross-validation. The locked test set is never used to train the policy or select feature blocks.
- Baseline and RL-selected models use the same CatBoost configuration, data split, validation folds, and threshold-selection procedure.

## RL setup

- State: a bitmask indicating which candidate feature blocks have been added to the baseline.
- Actions: add one not-yet-selected block, or stop.
- Reward: the change in development cross-validated AP after adding a block. Epsilon-greedy Q-learning explores feature subsets; the reported subset is the highest-AP state visited, with ties favoring fewer blocks.
- Training episodes: 100; distinct feature states evaluated: 42 of 64.
- RL-selected blocks: additional_biochemistry, additional_blood_count, demographic_context, liver_stiffness.
- Improvement curve: [rl_learning_curve.svg](benchmark_masld_rl_artifacts/rl_learning_curve.svg); episode data: [q_learning_episode_history.csv](benchmark_masld_rl_artifacts/q_learning_episode_history.csv).

## Candidate blocks

| Block | CV AP with block added to baseline | Added fields |
|---|---:|---|
| additional_biochemistry | 0.611 | LBXSAL, LBXSGL, LBXSCR, LBXSCH, LBXSUA |
| additional_blood_count | 0.600 | LBXWBCSI, LBXLYPCT, LBXMOPCT, LBXNEPCT, LBXEOPCT, LBXBAPCT, LBDLYMNO, LBDMONO, LBDNENO, LBDEONO, LBDBANO, LBXRBCSI, LBXHGB, LBXHCT, LBXMCVSI, LBXMC, LBXMCHSI, LBXRDW, LBXMPSI, LBXNRBC |
| demographic_context | 0.538 | DMDMARTZ, DMDBORN4, DMDYRUSZ |
| liver_stiffness | 0.570 | LUXSMED |
| lifestyle | 0.533 | SMQ020, SMQ040, SMD030, SMD641, PAQ605, PAQ620, PAQ635, PAQ650, PAQ665, PAD680, SLD012, SLD013, SLQ030, SLQ040, SLQ050 |
| dietary_recall | 0.510 | DIET_KCAL, DIET_PROT, DIET_CARB, DIET_SUGR, DIET_FIBE, DIET_TFAT, DIET_SFAT, DIET_CHOL, DIET_SODI, DIET_POTA, DIET_CAFF |

The baseline contains age, sex, race/ethnicity, education, income-to-poverty ratio, ALT, AST, GGT, alkaline phosphatase, total bilirubin, and platelets.

### Leakage and scope controls

- BMI, waist, blood pressure, diabetes/HbA1c, triglycerides, HDL, alcohol variables, and CAP are excluded from predictors because they directly define the target.
- Liver stiffness (`LUXSMED`) is an optional candidate but is measured in the same elastography exam; if selected, the model is only suitable for same-visit classification, not pre-exam screening.
- Prescription records are not included in this run because treatment status contributes to the target definition and raw drug records need a defensible drug-class mapping.
- Dietary recall features are means of available day-1/day-2 nutrient recalls; alcohol intake is excluded. Metrics use the target's fasting-subsample weight, not a separately calibrated combined fasting/dietary weight.

## Results

| Model | CV average precision | Test average precision | Test ROC AUC | Test balanced accuracy | Test accuracy | Test precision | Test recall | Test threshold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Current CatBoost baseline | 0.530 | 0.536 | 0.719 | 0.668 | 0.658 | 0.485 | 0.699 | 0.297 |
| RL-selected CatBoost | 0.666 | 0.672 | 0.825 | 0.736 | 0.756 | 0.617 | 0.678 | 0.320 |
| RL-selected without stiffness (sensitivity) | 0.652 | 0.658 | 0.817 | 0.730 | 0.710 | 0.540 | 0.788 | 0.240 |

- CV AP change versus baseline: +0.135.
- Locked-test AP change versus baseline: +0.136.
- Test MASLD prevalence (weighted): 32.8%.
- Majority-class test accuracy: 67.2% by always predicting not-MASLD.
- Sensitivity check without same-exam liver stiffness: CV AP 0.652; test AP 0.658. This is reported as an ablation, not used to select the final model.
- Candidate blocks not selected: lifestyle, dietary recall. Their single-block CV scores do not rule out interactions with other blocks.

## Interpretation and limitations

- Use the locked-test comparison as the final check; a development-CV gain alone is not evidence of generalizable improvement.
- Q-learning adaptively searches feature subsets using the same development data, so its selected CV score can be optimistic. The single locked test comparison is essential, and further external validation is needed.
- This is a cross-sectional operational phenotype, not a clinical diagnosis or a future-risk prediction.
- The cohort is restricted to people with classifiable LUX and fasting-subsample data; it is not a general MEC-adult classifier.
- The model uses `WTSAFPRP`; this run does not calculate design-based confidence intervals or a combined dietary/fasting weight.
- Diet and lifestyle measures are self-reported and may be noisy; medication use and additional NHANES modules remain possible future extensions.

## Reproducibility

- Run with `.venv/bin/python optimize_masld_rl.py`.
- Random seed: 42; Q-learning episodes: 100.
- Models and metadata are saved under `benchmark_masld_rl_artifacts/`.
