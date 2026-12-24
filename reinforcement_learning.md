# Reinforcement-learning feature-selection study for MASLD

Run date: 2026-12-23T11:58:07+11:00

## Purpose

This experiment tests whether sequentially adding blocks of NHANES information improves the existing MASLD CatBoost classifier. Reinforcement learning (RL) is used for feature-block selection; CatBoost remains the predictive model. The agent does not learn a medical treatment policy or replace the supervised classifier.

## Study design

- Outcome: the current operational MASLD label (CAP ≥274 dB/m, at least one cardiometabolic risk criterion, and alcohol below the sex-specific boundary).
- Eligible classifiable fasting/LUX participants: 3,479; development: 2,357; locked test: 1,122.
- Survey weight: `WTSAFPRP`. Metrics are survey-weighted point estimates; PSU groups are kept together in the outer split and cross-validation.
- The outer test partition is separated before feature search. Q-learning receives only development-set cross-validation rewards; test results are evaluated after selection.
- Each feature state is scored using 3-fold StratifiedGroupKFold on development data, with masked NHANES PSU groups kept intact. Reward metric: weighted out-of-fold average precision (AP).
- A baseline and each single candidate block are evaluated first (warm start). The Q-learning episodes then explore combinations.

## RL formulation

- **State:** a bitmask representing which of six feature blocks have been added to the baseline.
- **Actions:** add one unselected block, or stop.
- **Reward:** AP(new state) − AP(current state), where both scores come from development OOF predictions.
- **Agent:** tabular, epsilon-greedy Q-learning; learning rate 0.20, discount 1.0, epsilon `max(0.05, 0.8 × 0.97^episode)`, 100 episodes, seed 42.
- **Returned subset:** the highest-AP state visited during the search; ties prefer fewer added blocks. The agent evaluated 42 of 64 possible states.
- **Learning curve:** best observed development CV AP and number of unique states evaluated by episode. Episode 0 is the warm-start result, before the Q-learning episodes.
- Warm-start AP was 0.611; the best observed AP was 0.666, first reached at episode 13.

![Development CV learning curve](benchmark_masld_rl_artifacts/rl_learning_curve.svg)

Episode history is available as [q_learning_episode_history.csv](benchmark_masld_rl_artifacts/q_learning_episode_history.csv).

## Feature blocks and leakage controls

Baseline features: age, sex, race/ethnicity, education, income-to-poverty ratio, ALT, AST, GGT, alkaline phosphatase, total bilirubin, and platelet count.

| Candidate block | CV AP when added alone to baseline | Added fields |
|---|---:|---|
| additional_biochemistry | 0.611 | LBXSAL, LBXSGL, LBXSCR, LBXSCH, LBXSUA |
| additional_blood_count | 0.600 | LBXWBCSI, LBXLYPCT, LBXMOPCT, LBXNEPCT, LBXEOPCT, LBXBAPCT, LBDLYMNO, LBDMONO, LBDNENO, LBDEONO, LBDBANO, LBXRBCSI, LBXHGB, LBXHCT, LBXMCVSI, LBXMC, LBXMCHSI, LBXRDW, LBXMPSI, LBXNRBC |
| demographic_context | 0.538 | DMDMARTZ, DMDBORN4, DMDYRUSZ |
| liver_stiffness | 0.570 | LUXSMED |
| lifestyle | 0.533 | SMQ020, SMQ040, SMD030, SMD641, PAQ605, PAQ620, PAQ635, PAQ650, PAQ665, PAD680, SLD012, SLD013, SLQ030, SLQ040, SLQ050 |
| dietary_recall | 0.510 | DIET_KCAL, DIET_PROT, DIET_CARB, DIET_SUGR, DIET_FIBE, DIET_TFAT, DIET_SFAT, DIET_CHOL, DIET_SODI, DIET_POTA, DIET_CAFF |

Selected blocks: **additional_biochemistry, additional_blood_count, demographic_context, liver_stiffness**.

- BMI, waist, measured blood pressure, diabetes/HbA1c, triglycerides, HDL, alcohol variables, and CAP are excluded because they directly define the operational outcome; including them would make the model reproduce its label.
- `LUXSMED` (liver stiffness) is allowed as a separately reported candidate, but it is measured in the same elastography exam. It is not appropriate for pre-elastography screening.
- Prescription records are omitted because treatment status contributes to the outcome definition and raw medication codes need a validated drug-class mapping.
- The dietary block uses the mean of available day-1/day-2 nutrient recalls; alcohol intake is excluded. Metrics still use the fasting-subsample weight, not a separately calibrated combined fasting/dietary weight.

## Results

| Model | CV AP | Test AP | Test ROC AUC | Test balanced accuracy | Test accuracy | Test precision | Test recall | Threshold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline CatBoost | 0.530 | 0.536 | 0.719 | 0.668 | 0.658 | 0.485 | 0.699 | 0.297 |
| RL-selected CatBoost | 0.666 | 0.672 | 0.825 | 0.736 | 0.756 | 0.617 | 0.678 | 0.320 |
| RL-selected without LUXSMED | 0.652 | 0.658 | 0.817 | 0.730 | 0.710 | 0.540 | 0.788 | 0.240 |

- RL-selected CV AP change vs baseline: +0.135.
- RL-selected test AP change vs baseline: +0.136.
- Weighted test prevalence: 32.8%; majority-class accuracy: 67.2%.
- Without same-exam stiffness, test AP is 0.658, precision 54.0%, and recall 78.8%. This is a sensitivity model, not the RL-selected primary model.
- The search did not select the lifestyle, dietary recall blocks. Single-block scores do not rule out interactions with other blocks.

## Interpretation and limitations

- The improvement curve tracks the best score observed on the same development CV data used to guide search. It is a search trace, not an independent estimate of generalization; it will be optimistic as the agent evaluates more states.
- The locked test set was not used for reward or feature selection. Its one-time comparison is the final internal evaluation, not proof of statistical significance or external validity.
- This is a cross-sectional operational phenotype, not a clinically adjudicated diagnosis or future-risk prediction. The cohort is restricted to the classifiable fasting/LUX intersection, not all MEC adults.
- No design-based confidence intervals were calculated. Dietary recall and lifestyle measures are self-reported; combining their response patterns with fasting-subsample weights is not fully calibrated here.
- Demographic context may encode structural inequities. Subgroup performance and external validation are needed before any operational use.
- Results are exploratory and not for clinical use.

## Reproducibility

- Run: `.venv/bin/python optimize_masld_rl.py`.
- Seed: 42; Q-learning episodes: 100; target weight: `WTSAFPRP`.
- Model bundles, metadata, Q-values, learning-curve CSV, and plot are stored in `benchmark_masld_rl_artifacts/`.
