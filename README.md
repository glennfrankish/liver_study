# NHANES MASLD classifier: a step-by-step learning example

This repository is a worked example of building and evaluating a survey-aware classifier from public NHANES data. It starts with a transparent, operational MASLD label, benchmarks several supervised models, and then uses tabular Q-learning to explore groups of additional predictors.

The code is intended for learning and reproducible experimentation. It does **not** produce a clinically validated diagnostic tool, and its results should not be used for patient care.

## What this example builds

1. A loader that downloads and joins NHANES 2017-March 2020 Pre-Pandemic data files.
2. An auditable MASLD label using transient elastography, cardiometabolic risk, and self-reported alcohol information.
3. A baseline model comparison using survey weights and PSU-grouped development/test splits.
4. A reinforcement-learning feature-selection experiment that tests whether additional NHANES feature groups improve the baseline.
5. Reports, model artifacts, tests, and an episode-by-episode learning curve.

The study population is the classifiable intersection of the fasting subsample and complete liver elastography data. It is not the full NHANES adult population.

## Follow the process in order

### 1. Create the Python environment

Run these commands from the repository root. The tested environment used Python 3.11.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, create the environment with `py -3.11 -m venv .venv` and activate it with `.venv\Scripts\activate`.

The pinned packages in [requirements.txt](./requirements.txt) include pandas, NumPy, scikit-learn, CatBoost, PyTorch, and the packages used to read NHANES files and save models.

### 2. Understand where the source data come from

The project uses the CDC/NCHS **2017-March 2020 Pre-Pandemic NHANES** public-use data release. Files are downloaded as NHANES XPT files from the CDC website and cached locally in `nhanes_cache/`. A first run therefore needs internet access; later runs use the cached files unless they are removed or refreshed.

NHANES is a complex, multistage probability sample. The loader retains the survey strata and masked primary sampling unit (PSU) fields. MASLD analyses use `WTSAFPRP`, the fasting-subsample weight, because triglyceride information is part of the target definition.

### 3. Load and join the participant records

The main loader is `load_nhanes_liver_cohort` in [liver_study.py](./liver_study.py). It:

1. Downloads the required component files if they are not already cached.
2. Joins records by NHANES participant identifier `SEQN`.
3. Keeps examined adults and retains survey design fields.
4. For the MASLD workflow, loads the extra components needed to define the target.
5. Optionally adds the derived outcome and its audit/status fields.

The data dictionary helper is [data_dictionary.py](./data_dictionary.py). Its default configuration generates variable descriptions for DEMO, LUX, BIOPRO, CBC, BMX, and TRIGLY; the current generated dictionary is [nhanes_2017_2020_dictionary.csv](./nhanes_2017_2020_dictionary.csv). The actual variables used in the classifier and the additional RL feature blocks are listed later in this README and in the reports.

### 4. Define the outcome before fitting a model

The project creates an **operational MASLD phenotype** in `add_masld_outcome`. It is not a diagnosis recorded by a clinician.

A record can be classified only when the participant has a complete LUX elastography exam and a usable CAP result. The study-selected steatosis threshold is **CAP >=274 dB/m**. For a participant above that threshold, the label then requires:

- **At least one cardiometabolic risk criterion**, using the project's implemented rules:
  - BMI >=25, or >=23 for non-Hispanic Asian adults;
  - waist circumference >=94 cm for men (>=90 cm for non-Hispanic Asian men) or >=80 cm for women;
  - HbA1c >=5.7% or reported diabetes/borderline diabetes;
  - measured blood pressure >=130/85 mmHg or hypertension treatment; or
  - triglycerides >=150 mg/dL, low HDL (<40 mg/dL for men or <50 mg/dL for women), or lipid treatment.
- **Alcohol below the sex-specific boundary**: <210 g/week for men or <140 g/week for women.

Alcohol intake is approximated from NHANES ALQ frequency categories, category midpoints, average drinks per drinking day, and 14 g of ethanol per standard drink. The top-coded response of 15 or more drinks per drinking day and insufficient alcohol information are not guessed; those records are marked indeterminate.

The label builder records `MASLD`, `MASLD_STATUS`, cardiometabolic-risk status, and estimated alcohol intake. People without steatosis are classified as not-MASLD even when some later criteria are missing; steatotic records with indeterminate alcohol or risk inputs remain unclassified. The CAP threshold and detailed rules are project choices and should not be mistaken for a universal clinical standard.

In the current run, 3,479 adults had a classifiable target and positive fasting-subsample weight: 1,089 MASLD and 2,390 not-MASLD. This is the population used for the reported modeling results.

### 5. Separate target ingredients from model inputs

The baseline model uses a deliberately small, leakage-controlled feature set:

- demographics and socioeconomic information: age, sex, race/ethnicity, education, and income-to-poverty ratio;
- existing liver-related measures: ALT, AST, GGT, alkaline phosphatase, total bilirubin, and platelet count.

The variables used directly to construct the MASLD label are excluded from predictors: CAP, BMI, waist, blood pressure, diabetes/HbA1c, triglycerides, HDL, and alcohol variables. If those fields were fed into a model for this target, the model could simply reproduce the label rule rather than demonstrate prediction from other information.

### 6. Establish the baseline benchmark

Run:

```bash
python train_autoencoder.py --target masld
```

This invokes the survey-aware benchmark implemented in [benchmark_models.py](./benchmark_models.py). It compares:

- regularized logistic regression;
- a random forest baseline;
- CatBoost;
- an autoencoder representation followed by logistic regression; and
- TabPFN when its model-weight licensing requirement is satisfied.

TabPFN was skipped in the recorded run because its model-weight license acceptance was not available.

The random-forest baseline uses 300 trees, square-root feature sampling, and a minimum leaf size of five. Scikit-learn models use training-fold median imputation, numeric missingness indicators, scaling for numeric fields, and one-hot encoding for categorical fields. CatBoost receives numeric values with missingness handled natively and categorical fields marked as categorical. Model fitting and reported metrics use NHANES weights. The outer development/test split and the cross-validation folds keep masked PSU groups together.

The primary binary model-selection metric is development out-of-fold average precision (AP). A binary classification threshold is chosen from development out-of-fold predictions by weighted balanced accuracy; the locked test set is not used to select the model or threshold. Accuracy, balanced accuracy, precision, recall, AP, ROC AUC, and calibration metrics are reported.

Recorded baseline comparison:

| Model | Development CV AP | Locked-test AP |
|---|---:|---:|
| Logistic regression | 0.502 | 0.557 |
| Random forest | 0.521 | 0.523 |
| CatBoost | 0.542 | 0.542 |
| Autoencoder + logistic regression | 0.408 | 0.466 |

CatBoost was selected by development CV AP, even though logistic regression had a slightly higher test AP. That is intentional: the locked test must not be used to select the model.

The output is written to [results.md](./results.md), and model bundles and metadata are saved in `benchmark_masld_artifacts/`. The report records the selected configuration and the limitations of this single-cycle analysis.

### 7. Extend the baseline with additional data blocks

The reinforcement-learning experiment starts from the same baseline feature set and tests six candidate blocks:

1. **Additional biochemistry:** albumin, serum glucose, creatinine, total cholesterol, and uric acid.
2. **Additional blood counts:** white-cell and red-cell measures and differential counts.
3. **Demographic context:** marital status, country of birth, and time in the United States.
4. **Liver stiffness:** LUX median stiffness (`LUXSMED`).
5. **Lifestyle:** smoking, physical activity, and sleep variables.
6. **Dietary recall:** averages of available day-1/day-2 nutrient measures; dietary alcohol is excluded.

These features are joined by `SEQN`. The candidate blocks do not include the variables that directly define the MASLD outcome. Prescription records are also omitted because medication treatment is part of the outcome logic and raw drug records need a validated drug-class mapping.

`LUXSMED` is measured in the same elastography exam as CAP. The report therefore includes a second comparison with this feature removed. The model using LUX stiffness is a same-visit classification experiment, not a pre-elastography screening model.

### 8. Let the Q-learning agent explore feature combinations

Run:

```bash
python optimize_masld_rl.py
```

In [optimize_masld_rl.py](./optimize_masld_rl.py), the supervised CatBoost model stays fixed; reinforcement learning selects feature blocks:

- A **state** is a bitmask describing which candidate blocks have been added to the baseline.
- An **action** adds one unselected block or stops.
- The **reward** is the change in weighted out-of-fold AP on development-only, three-fold PSU-grouped cross-validation.
- The tabular Q-learning agent uses epsilon-greedy exploration, a learning rate of 0.20, discount 1.0, epsilon `max(0.05, 0.8 * 0.97^episode)`, 100 episodes, and seed 42.
- Baseline and single-block states are evaluated as a warm start. The final reported subset is the highest-AP state visited; ties favor fewer blocks.

The outer test set is held out before the agent starts. It is used only after feature selection to compare the baseline, the selected model, and the no-stiffness sensitivity model. Because the agent explores multiple feature subsets using the same development data, its best development CV score is optimistic by design; the test result is the independent internal check.

### 9. Read the results and learning curve

The detailed RL report is [reinforcement_learning.md](./reinforcement_learning.md); [optimise.md](./optimise.md) provides a shorter experiment summary. The episode history is stored in `benchmark_masld_rl_artifacts/q_learning_episode_history.csv`, and the progress plot is `benchmark_masld_rl_artifacts/rl_learning_curve.svg`.

In the recorded run, the agent evaluated 42 of 64 possible feature states and selected additional biochemistry, additional blood counts, demographic context, and liver stiffness. Its best development CV AP was 0.666, first reached at episode 13, compared with a 0.611 warm-start best score.

On the RL study's locked test split:

| Model | Test AP | Test precision | Test recall |
|---|---:|---:|---:|
| Current CatBoost baseline | 0.536 | 48.5% | 69.9% |
| RL-selected CatBoost | 0.672 | 61.7% | 67.8% |
| RL-selected without same-exam LUX stiffness | 0.658 | 54.0% | 78.8% |

These test results are one held-out split, not statistical significance tests or external validation. The lifestyle and dietary blocks were not selected in this run; that does not establish that they are useless, especially in combination with other blocks. The RL report uses one 3-fold development CV repeat for its feature search, while the baseline benchmark report uses two repeats. Compare baseline and RL numbers within their respective reports rather than treating their CV estimates as identical protocols.

### 10. Run the tests

```bash
python -m unittest discover -s tests -v
```

The tests cover MASLD outcome edge cases, categorical preprocessing, random-forest fitting/inference, and Q-learning feature selection and curve output.

## Project map

| File or directory | Purpose |
|---|---|
| `liver_study.py` | Downloads/loads NHANES components and constructs the audited MASLD label. |
| `data_dictionary.py` | Parses CDC NHANES codebooks into a variable dictionary. |
| `train_autoencoder.py` | Autoencoder components, MASLD prediction wrapper, and benchmark CLI entry point. |
| `benchmark_models.py` | Feature preparation, supervised model training, validation, metrics, and baseline report generation. |
| `optimize_masld_rl.py` | Q-learning feature-block selection, additional data joins, ablation, and learning-curve generation. |
| `tests/` | Focused tests for labels, preprocessing, random forest, and the RL search. |
| `nhanes_cache/` | Locally cached NHANES XPT files and codebooks. |
| `benchmark_masld_artifacts/` | Baseline benchmark models and metadata. |
| `benchmark_masld_rl_artifacts/` | RL models, metadata, Q-values, episode CSV, and curve. |
| `results.md` | Baseline model comparison. |
| `reinforcement_learning.md` | RL methodology and results. |
| `optimise.md` | Short RL experiment summary. |

## Formal data-source acknowledgment

The data in this example are from the U.S. Centers for Disease Control and Prevention (CDC), National Center for Health Statistics (NCHS), **National Health and Nutrition Examination Survey, 2017-March 2020 Pre-Pandemic public-use release**. The project uses the following component files and their official CDC documentation:

| NHANES component | Use in this example | Official documentation |
|---|---|---|
| DEMO | Age, sex, race/ethnicity, education, income, survey weights, strata, PSUs, and added demographic context | [P_DEMO](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_DEMO.htm) |
| LUX | Transient elastography exam status, CAP outcome input, and optional liver stiffness predictor | [P_LUX](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_LUX.htm) |
| BIOPRO | Liver enzymes and additional biochemical predictors | [P_BIOPRO](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_BIOPRO.htm) |
| CBC | Platelets in the baseline and extended blood-count predictors | [P_CBC](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_CBC.htm) |
| BMX | BMI and waist measures used in the operational label (excluded from model predictors) | [P_BMX](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_BMX.htm) |
| MCQ | Legacy self-reported liver-condition and subtype targets; not the MASLD target | [P_MCQ](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_MCQ.htm) |
| ALQ | Self-reported alcohol frequency and drinks per drinking day | [P_ALQ](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_ALQ.htm) |
| DIQ | Diabetes history used in the cardiometabolic label criterion | [P_DIQ](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_DIQ.htm) |
| BPXO | Measured systolic and diastolic blood pressure | [P_BPXO](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_BPXO.htm) |
| BPQ | Hypertension/cholesterol history and treatment variables used in the label | [P_BPQ](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_BPQ.htm) |
| GHB | Glycohemoglobin (HbA1c) | [P_GHB](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_GHB.htm) |
| HDL | HDL cholesterol | [P_HDL](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_HDL.htm) |
| TRIGLY | Triglycerides and fasting-subsample weight `WTSAFPRP` | [P_TRIGLY](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_TRIGLY.htm) |
| SMQ | Smoking history and status (RL candidate block) | [P_SMQ](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_SMQ.htm) |
| PAQ | Physical activity (RL candidate block) | [P_PAQ](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_PAQ.htm) |
| SLQ | Sleep duration and sleep questions (RL candidate block) | [P_SLQ](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_SLQ.htm) |
| DR1TOT | Day-1 dietary recall (RL candidate block) | [P_DR1TOT](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_DR1TOT.htm) |
| DR2TOT | Day-2 dietary recall (RL candidate block) | [P_DR2TOT](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_DR2TOT.htm) |

Suggested dataset citation:

> Centers for Disease Control and Prevention, National Center for Health Statistics. *National Health and Nutrition Examination Survey, 2017-March 2020 Pre-Pandemic: Public-Use Data Files and Documentation*. Hyattsville, Maryland: NCHS. Available from the [NHANES continuous survey data portal](https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?BeginYear=2017). Accessed December 24, 2026.

Please cite the relevant NHANES component documentation when reusing individual measurements, and follow CDC/NCHS guidance for weights, strata, and PSUs. The `WTSAFPRP` weight supports weighted point estimates for this fasting-subsample analysis; this example does not calculate full design-based variance estimates.

## Method references

- Rinella ME, Neuschwander-Tetri BA, Siddiqui MS, et al. A multisociety Delphi consensus statement on new fatty liver disease nomenclature. *Hepatology*. 2023. [PubMed record](https://pubmed.ncbi.nlm.nih.gov/37363821/). The CAP threshold used in this repository is a project-specific operational choice, not a threshold established by that consensus statement.
- Grinsztajn L, Oyallon E, Varoquaux G. Why do tree-based models still outperform deep learning on tabular data? *NeurIPS 2022*. [arXiv:2207.08815](https://arxiv.org/abs/2207.08815).
- McElfresh D, et al. When Do Neural Nets Outperform Boosted Trees on Tabular Data? *NeurIPS 2023 Datasets and Benchmarks*. [arXiv:2305.02997](https://arxiv.org/abs/2305.02997).
- Watkins CJCH, Dayan P. Q-learning. *Machine Learning*. 1992;8:279-292. [doi:10.1007/BF00992698](https://doi.org/10.1007/BF00992698).

## Important limitations

- The MASLD outcome is a cross-sectional operational phenotype, not a clinically adjudicated diagnosis or a future outcome.
- The eligible sample is the fasting/LUX intersection; do not describe the classifier as a general MEC-adult classifier.
- CAP >=274 dB/m and the cardiometabolic/alcohol rules are explicit project choices. Different definitions may change the cohort and model performance.
- The model comparison is exploratory, uses one NHANES release, and has no external validation or design-based confidence intervals.
- The RL search adaptively examines development cross-validation scores. Its best development score is expected to be optimistic; retain the locked test set for final evaluation and obtain an external validation before making broader claims.
- The LUX-stiffness model uses information measured in the same exam as the target and is not a pre-exam screening model.
- The RL study uses demographic context; subgroup performance and equity review are needed before operational use.
- Results are for learning and research only, not for clinical use.
