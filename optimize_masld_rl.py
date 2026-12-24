import argparse
import json
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from benchmark_models import (
    build_target,
    calculate_metrics,
    choose_binary_threshold,
    fit_model,
    make_psu_groups,
    predict_probabilities,
)
from liver_study import (
    CYCLE_CONFIG,
    MASLD_CAP_THRESHOLD,
    download_nhanes_file,
    load_nhanes_liver_cohort,
)
from train_autoencoder import prepare_features


BASELINE_MODEL = "catboost"
FEATURE_BLOCKS = {
    "additional_biochemistry": [
        "LBXSAL",
        "LBXSGL",
        "LBXSCR",
        "LBXSCH",
        "LBXSUA",
    ],
    "additional_blood_count": [
        "LBXWBCSI",
        "LBXLYPCT",
        "LBXMOPCT",
        "LBXNEPCT",
        "LBXEOPCT",
        "LBXBAPCT",
        "LBDLYMNO",
        "LBDMONO",
        "LBDNENO",
        "LBDEONO",
        "LBDBANO",
        "LBXRBCSI",
        "LBXHGB",
        "LBXHCT",
        "LBXMCVSI",
        "LBXMC",
        "LBXMCHSI",
        "LBXRDW",
        "LBXMPSI",
        "LBXNRBC",
    ],
    "demographic_context": ["DMDMARTZ", "DMDBORN4", "DMDYRUSZ"],
    "liver_stiffness": ["LUXSMED"],
    "lifestyle": [
        "SMQ020",
        "SMQ040",
        "SMD030",
        "SMD641",
        "PAQ605",
        "PAQ620",
        "PAQ635",
        "PAQ650",
        "PAQ665",
        "PAD680",
        "SLD012",
        "SLD013",
        "SLQ030",
        "SLQ040",
        "SLQ050",
    ],
    "dietary_recall": [
        "DIET_KCAL",
        "DIET_PROT",
        "DIET_CARB",
        "DIET_SUGR",
        "DIET_FIBE",
        "DIET_TFAT",
        "DIET_SFAT",
        "DIET_CHOL",
        "DIET_SODI",
        "DIET_POTA",
        "DIET_CAFF",
    ],
}
DIET_NUTRIENTS = (
    "KCAL",
    "PROT",
    "CARB",
    "SUGR",
    "FIBE",
    "TFAT",
    "SFAT",
    "CHOL",
    "SODI",
    "POTA",
    "CAFF",
)
CATEGORICAL_FEATURES = {
    "DMDMARTZ",
    "DMDBORN4",
    "DMDYRUSZ",
    "SMQ020",
    "SMQ040",
    "PAQ605",
    "PAQ620",
    "PAQ635",
    "PAQ650",
    "PAQ665",
    "SLQ030",
    "SLQ040",
    "SLQ050",
}
DIETARY_SOURCE_FIELDS = {
    1: [f"DR1T{nutrient}" for nutrient in DIET_NUTRIENTS],
    2: [f"DR2T{nutrient}" for nutrient in DIET_NUTRIENTS],
}
MODULE_COLUMNS = {
    "DEMO": ["DMDMARTZ", "DMDBORN4", "DMDYRUSZ"],
    "BIOPRO": ["LBXSAL", "LBXSGL", "LBXSCR", "LBXSCH", "LBXSUA"],
    "CBC": FEATURE_BLOCKS["additional_blood_count"],
    "SMQ": ["SMQ020", "SMQ040", "SMD030", "SMD641"],
    "PAQ": ["PAQ605", "PAQ620", "PAQ635", "PAQ650", "PAQ665", "PAD680"],
    "SLQ": ["SLD012", "SLD013", "SLQ030", "SLQ040", "SLQ050"],
}


def _read_component(
    component: str,
    columns: list[str],
    cache_dir: str | Path,
) -> pd.DataFrame:
    config = CYCLE_CONFIG["2017-2020"]
    filename = f"{config['prefix']}{component}{config['suffix']}.xpt"
    path = download_nhanes_file(filename, config["base_url"], Path(cache_dir))
    table = pd.read_sas(path, encoding="infer")
    missing_columns = sorted(set(columns).difference(table.columns))
    if missing_columns:
        raise ValueError(f"{component} is missing expected fields: {missing_columns}")
    if table["SEQN"].duplicated().any():
        raise ValueError(f"{component} has duplicate SEQN rows; refusing ambiguous merge")
    return table[["SEQN", *columns]]


def _merge_component(
    base: pd.DataFrame,
    component: str,
    columns: list[str],
    cache_dir: str | Path,
) -> pd.DataFrame:
    table = _read_component(component, columns, cache_dir)
    merged = base[["SEQN"]].merge(
        table,
        on="SEQN",
        how="left",
        validate="one_to_one",
    )
    merged.index = base.index
    return merged[columns]


def build_additional_features(
    base: pd.DataFrame,
    cache_dir: str | Path = "nhanes_cache",
) -> pd.DataFrame:
    additions = pd.DataFrame(index=base.index)
    additions["LUXSMED"] = pd.to_numeric(base["LUXSMED"], errors="coerce")

    for component, columns in MODULE_COLUMNS.items():
        module = _merge_component(base, component, columns, cache_dir)
        additions = additions.join(module)

    for day, columns in DIETARY_SOURCE_FIELDS.items():
        component = f"DR{day}TOT"
        module = _merge_component(base, component, columns, cache_dir)
        additions = additions.join(module)

    for nutrient in DIET_NUTRIENTS:
        day_columns = [f"DR1T{nutrient}", f"DR2T{nutrient}"]
        additions[f"DIET_{nutrient}"] = additions[day_columns].apply(
            pd.to_numeric,
            errors="coerce",
        ).mean(axis=1)
    dietary_raw = [
        column
        for columns in DIETARY_SOURCE_FIELDS.values()
        for column in columns
    ]
    additions = additions.drop(columns=dietary_raw)

    for column in CATEGORICAL_FEATURES:
        additions[column] = additions[column].astype("string")

    expected = {
        column for columns in FEATURE_BLOCKS.values() for column in columns
    }
    if set(additions.columns) != expected:
        missing = sorted(expected.difference(additions.columns))
        extra = sorted(set(additions.columns).difference(expected))
        raise ValueError(f"Candidate feature mismatch; missing={missing}, extra={extra}")
    return additions


def _available_actions(state: int, n_blocks: int) -> list[int]:
    actions = [
        block_index
        for block_index in range(n_blocks)
        if not state & (1 << block_index)
    ]
    return [*actions, n_blocks]


def train_q_learning_agent(
    block_names: list[str],
    score_state: Callable[[int], float],
    *,
    episodes: int = 100,
    seed: int = 42,
    initial_states: list[int] | None = None,
) -> tuple[np.ndarray, dict[int, int], list[dict]]:
    n_blocks = len(block_names)
    stop_action = n_blocks
    q_values = np.zeros((1 << n_blocks, n_blocks + 1), dtype=np.float64)
    visits: dict[int, int] = {}
    evaluated_scores: dict[int, float] = {}
    generator = np.random.default_rng(seed)
    learning_rate = 0.2
    discount = 1.0

    def evaluate(state: int) -> float:
        if state not in evaluated_scores:
            evaluated_scores[state] = score_state(state)
        return evaluated_scores[state]

    initial_state_values: list[int] = [0]
    initial_state_values.extend(initial_states or [])
    for state in dict.fromkeys(initial_state_values):
        evaluate(state)

    def best_state() -> int:
        return max(
            evaluated_scores,
            key=lambda state: (evaluated_scores[state], -state.bit_count()),
        )

    history = [
        {
            "episode": 0,
            "phase": "warm_start",
            "epsilon": 1.0,
            "states_evaluated": len(evaluated_scores),
            "best_cv_average_precision": evaluate(best_state()),
            "best_state": best_state(),
        }
    ]
    for episode in range(episodes):
        state = 0
        epsilon = max(0.05, 0.8 * (0.97**episode))
        for _ in range(n_blocks + 1):
            actions = _available_actions(state, n_blocks)
            if generator.random() < epsilon:
                action = int(generator.choice(actions))
            else:
                best_value = max(q_values[state, candidate] for candidate in actions)
                best_actions = [
                    candidate
                    for candidate in actions
                    if np.isclose(q_values[state, candidate], best_value)
                ]
                action = int(generator.choice(best_actions))

            visits[state] = visits.get(state, 0) + 1
            if action == stop_action:
                q_values[state, action] += learning_rate * (
                    0.0 - q_values[state, action]
                )
                break

            next_state = state | (1 << action)
            reward = evaluate(next_state) - evaluate(state)
            next_actions = _available_actions(next_state, n_blocks)
            target = reward + discount * max(
                q_values[next_state, candidate] for candidate in next_actions
            )
            q_values[state, action] += learning_rate * (
                target - q_values[state, action]
            )
            state = next_state

        top_state = best_state()
        history.append(
            {
                "episode": episode + 1,
                "phase": "q_learning",
                "epsilon": epsilon,
                "states_evaluated": len(evaluated_scores),
                "best_cv_average_precision": evaluated_scores[top_state],
                "best_state": top_state,
            }
        )

    return q_values, visits, history


def _write_learning_curve_svg(
    history: list[dict],
    baseline_cv_ap: float,
    output_path: Path,
) -> None:
    curve = pd.DataFrame(history)
    width, height = 900, 480
    left, right, top, bottom = 82, 92, 48, 64
    plot_width = width - left - right
    plot_height = height - top - bottom
    episodes = curve["episode"].astype(float).to_numpy()
    scores = curve["best_cv_average_precision"].astype(float).to_numpy()
    state_counts = curve["states_evaluated"].astype(float).to_numpy()
    max_episode = max(float(episodes.max()), 1.0)
    score_min = max(0.0, min(float(scores.min()), baseline_cv_ap) - 0.02)
    score_max = min(1.0, max(float(scores.max()), baseline_cv_ap) + 0.02)
    if score_max <= score_min:
        score_max = min(1.0, score_min + 0.04)
    max_states = max(float(state_counts.max()), 1.0)

    def x_position(episode: float) -> float:
        return left + episode / max_episode * plot_width

    def score_y(value: float) -> float:
        return top + (score_max - value) / (score_max - score_min) * plot_height

    def state_y(value: float) -> float:
        return top + (1.0 - value / max_states) * plot_height

    score_points = " ".join(
        f"{x_position(float(episode)):.1f},{score_y(float(score)):.1f}"
        for episode, score in zip(episodes, scores)
    )
    state_points = " ".join(
        f"{x_position(float(episode)):.1f},{state_y(float(count)):.1f}"
        for episode, count in zip(episodes, state_counts)
    )
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title description">',
        "<title id=\"title\">MASLD feature-block search progress</title>",
        "<desc id=\"description\">Best development cross-validation average precision and the number of unique feature states evaluated over Q-learning episodes.</desc>",
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2:.1f}" y="25" text-anchor="middle" font-family="sans-serif" font-size="17">MASLD feature-block search progress</text>',
    ]
    for tick in range(5):
        ratio = tick / 4
        value = score_max - ratio * (score_max - score_min)
        y = top + ratio * plot_height
        svg.extend(
            [
                f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_width}" y2="{y:.1f}" stroke="#dddddd"/>',
                f'<text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" font-family="sans-serif" font-size="12">{value:.3f}</text>',
            ]
        )
    svg.extend(
        [
            f'<line x1="{left}" y1="{top + plot_height}" x2="{left + plot_width}" y2="{top + plot_height}" stroke="#555"/>',
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_height}" stroke="#555"/>',
            f'<line x1="{left + plot_width}" y1="{top}" x2="{left + plot_width}" y2="{top + plot_height}" stroke="#555"/>',
            f'<line x1="{left}" y1="{score_y(baseline_cv_ap):.1f}" x2="{left + plot_width}" y2="{score_y(baseline_cv_ap):.1f}" stroke="#c43c39" stroke-dasharray="7 5"/>',
            f'<polyline points="{score_points}" fill="none" stroke="#2468a2" stroke-width="2.5"/>',
            f'<polyline points="{state_points}" fill="none" stroke="#777777" stroke-width="1.5" stroke-dasharray="3 4"/>',
            f'<text x="{left + plot_width / 2:.1f}" y="{height - 16}" text-anchor="middle" font-family="sans-serif" font-size="13">Q-learning episode</text>',
            f'<text transform="translate(20 {top + plot_height / 2:.1f}) rotate(-90)" text-anchor="middle" font-family="sans-serif" font-size="13">Best weighted CV average precision</text>',
            f'<text transform="translate({width - 18} {top + plot_height / 2:.1f}) rotate(90)" text-anchor="middle" font-family="sans-serif" font-size="13">Unique feature states evaluated (max {max_states:.0f})</text>',
            f'<line x1="{left + 18}" y1="{top + 18}" x2="{left + 42}" y2="{top + 18}" stroke="#2468a2" stroke-width="2.5"/>',
            f'<text x="{left + 48}" y="{top + 22}" font-family="sans-serif" font-size="12">Best development CV AP</text>',
            f'<line x1="{left + 220}" y1="{top + 18}" x2="{left + 244}" y2="{top + 18}" stroke="#c43c39" stroke-dasharray="7 5"/>',
            f'<text x="{left + 250}" y="{top + 22}" font-family="sans-serif" font-size="12">Baseline CV AP</text>',
            f'<line x1="{left + 390}" y1="{top + 18}" x2="{left + 414}" y2="{top + 18}" stroke="#777777" stroke-dasharray="3 4"/>',
            f'<text x="{left + 420}" y="{top + 22}" font-family="sans-serif" font-size="12">States evaluated</text>',
            "</svg>",
        ]
    )
    output_path.write_text("\n".join(svg), encoding="utf-8")


def _build_report(metadata: dict) -> str:
    baseline = metadata["baseline"]
    optimized = metadata["rl_selected"]
    cv_delta = optimized["cv_average_precision"] - baseline["cv_average_precision"]
    test_delta = optimized["test"]["average_precision"] - baseline["test"]["average_precision"]
    lines = [
        "# MASLD feature-block optimization with reinforcement learning",
        "",
        f"Run date: {metadata['run_date']}",
        "",
        "## Study question",
        "",
        "Can an RL agent select additional NHANES feature blocks that improve MASLD classification over the current CatBoost baseline?",
        "",
        "## Cohort and evaluation",
        "",
        f"- Target: the existing operational MASLD definition (CAP threshold {metadata['cap_threshold']:.0f} dB/m, cardiometabolic risk, and sex-specific alcohol threshold).",
        f"- Classifiable fasting/LUX participants: {metadata['rows']:,}; development: {metadata['development_rows']:,}; locked test: {metadata['test_rows']:,}.",
        f"- Survey weight: `{metadata['survey_weight']}`. All evaluation metrics are weighted; PSU groups remain intact in the development/test split and cross-validation.",
        "- RL reward is the change in weighted out-of-fold average precision (AP) on development-only, 3-fold PSU-grouped cross-validation. The locked test set is never used to train the policy or select feature blocks.",
        "- Baseline and RL-selected models use the same CatBoost configuration, data split, validation folds, and threshold-selection procedure.",
        "",
        "## RL setup",
        "",
        "- State: a bitmask indicating which candidate feature blocks have been added to the baseline.",
        "- Actions: add one not-yet-selected block, or stop.",
        "- Reward: the change in development cross-validated AP after adding a block. Epsilon-greedy Q-learning explores feature subsets; the reported subset is the highest-AP state visited, with ties favoring fewer blocks.",
        f"- Training episodes: {metadata['rl']['episodes']}; distinct feature states evaluated: {metadata['rl']['states_evaluated']} of {metadata['rl']['possible_states']}.",
        f"- RL-selected blocks: {', '.join(metadata['rl']['selected_blocks']) if metadata['rl']['selected_blocks'] else 'none; baseline retained'}.",
        f"- Improvement curve: [{Path(metadata['learning_curve_svg']).name}]({metadata['learning_curve_svg']}); episode data: [{Path(metadata['learning_curve_csv']).name}]({metadata['learning_curve_csv']}).",
        "",
        "## Candidate blocks",
        "",
        "| Block | CV AP with block added to baseline | Added fields |",
        "|---|---:|---|",
    ]
    for name, columns in metadata["feature_blocks"].items():
        score = metadata["rl"]["single_block_cv_ap"].get(name)
        score_text = "n/a" if score is None else f"{score:.3f}"
        lines.append(f"| {name} | {score_text} | {', '.join(columns)} |")
    lines.extend(
        [
            "",
            "The baseline contains age, sex, race/ethnicity, education, income-to-poverty ratio, ALT, AST, GGT, alkaline phosphatase, total bilirubin, and platelets.",
            "",
            "### Leakage and scope controls",
            "",
            "- BMI, waist, blood pressure, diabetes/HbA1c, triglycerides, HDL, alcohol variables, and CAP are excluded from predictors because they directly define the target.",
            "- Liver stiffness (`LUXSMED`) is an optional candidate but is measured in the same elastography exam; if selected, the model is only suitable for same-visit classification, not pre-exam screening.",
            "- Prescription records are not included in this run because treatment status contributes to the target definition and raw drug records need a defensible drug-class mapping.",
            "- Dietary recall features are means of available day-1/day-2 nutrient recalls; alcohol intake is excluded. Metrics use the target's fasting-subsample weight, not a separately calibrated combined fasting/dietary weight.",
            "",
            "## Results",
            "",
            "| Model | CV average precision | Test average precision | Test ROC AUC | Test balanced accuracy | Test accuracy | Test precision | Test recall | Test threshold |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    report_models = [
        ("Current CatBoost baseline", baseline),
        ("RL-selected CatBoost", optimized),
    ]
    if "rl_without_liver_stiffness" in metadata:
        report_models.append(
            ("RL-selected without stiffness (sensitivity)", metadata["rl_without_liver_stiffness"])
        )
    for name, result in report_models:
        test = result["test"]
        lines.append(
            f"| {name} | {result['cv_average_precision']:.3f} | "
            f"{test['average_precision']:.3f} | {test['roc_auc']:.3f} | "
            f"{test['balanced_accuracy']:.3f} | {test['accuracy']:.3f} | "
            f"{test['positive_precision']:.3f} | {test['positive_recall']:.3f} | "
            f"{test['threshold']:.3f} |"
        )
    lines.extend(
        [
            "",
            f"- CV AP change versus baseline: {cv_delta:+.3f}.",
            f"- Locked-test AP change versus baseline: {test_delta:+.3f}.",
            f"- Test MASLD prevalence (weighted): {metadata['test_prevalence_weighted']:.1%}.",
            f"- Majority-class test accuracy: {metadata['majority_class_accuracy']:.1%} by always predicting not-MASLD.",
        ]
    )
    if "rl_without_liver_stiffness" in metadata:
        without_stiffness = metadata["rl_without_liver_stiffness"]
        lines.append(
            "- Sensitivity check without same-exam liver stiffness: "
            f"CV AP {without_stiffness['cv_average_precision']:.3f}; "
            f"test AP {without_stiffness['test']['average_precision']:.3f}. "
            "This is reported as an ablation, not used to select the final model."
        )
    block_labels = {"lifestyle": "lifestyle", "dietary_recall": "dietary recall"}
    not_selected = [
        block_labels[block]
        for block in block_labels
        if block not in metadata["rl"]["selected_blocks"]
    ]
    if not_selected:
        lines.append(
            f"- Candidate blocks not selected: {', '.join(not_selected)}. "
            "Their single-block CV scores do not rule out interactions with other blocks."
        )
    lines.extend(
        [
            "",
            "## Interpretation and limitations",
            "",
            "- Use the locked-test comparison as the final check; a development-CV gain alone is not evidence of generalizable improvement.",
            "- Q-learning adaptively searches feature subsets using the same development data, so its selected CV score can be optimistic. The single locked test comparison is essential, and further external validation is needed.",
            "- This is a cross-sectional operational phenotype, not a clinical diagnosis or a future-risk prediction.",
            "- The cohort is restricted to people with classifiable LUX and fasting-subsample data; it is not a general MEC-adult classifier.",
            "- The model uses `WTSAFPRP`; this run does not calculate design-based confidence intervals or a combined dietary/fasting weight.",
            "- Diet and lifestyle measures are self-reported and may be noisy; medication use and additional NHANES modules remain possible future extensions.",
            "",
            "## Reproducibility",
            "",
            "- Run with `.venv/bin/python optimize_masld_rl.py`.",
            f"- Random seed: {metadata['seed']}; Q-learning episodes: {metadata['rl']['episodes']}.",
            "- Models and metadata are saved under `benchmark_masld_rl_artifacts/`.",
            "",
        ]
    )
    return "\n".join(lines)


def _build_reinforcement_learning_markdown(metadata: dict) -> str:
    baseline = metadata["baseline"]
    optimized = metadata["rl_selected"]
    no_stiffness = metadata.get("rl_without_liver_stiffness")
    episode_history = metadata["rl"]["episode_history"]
    warm_start_ap = episode_history[0]["best_cv_average_precision"]
    best_cv_ap = max(
        row["best_cv_average_precision"] for row in episode_history
    )
    first_best_episode = next(
        row["episode"]
        for row in episode_history
        if row["best_cv_average_precision"] == best_cv_ap
    )
    feature_rows = [
        f"| {block} | {metadata['rl']['single_block_cv_ap'][block]:.3f} | "
        f"{', '.join(columns)} |"
        for block, columns in metadata["feature_blocks"].items()
    ]
    results = [
        ("Baseline CatBoost", baseline),
        ("RL-selected CatBoost", optimized),
    ]
    if no_stiffness is not None:
        results.append(("RL-selected without LUXSMED", no_stiffness))
    result_rows = []
    for label, result in results:
        test = result["test"]
        result_rows.append(
            f"| {label} | {result['cv_average_precision']:.3f} | "
            f"{test['average_precision']:.3f} | {test['roc_auc']:.3f} | "
            f"{test['balanced_accuracy']:.3f} | {test['accuracy']:.3f} | "
            f"{test['positive_precision']:.3f} | {test['positive_recall']:.3f} | "
            f"{test['threshold']:.3f} |"
        )
    selected_text = (
        ", ".join(metadata["rl"]["selected_blocks"])
        if metadata["rl"]["selected_blocks"]
        else "none; retain baseline"
    )
    lines = [
        "# Reinforcement-learning feature-selection study for MASLD",
        "",
        f"Run date: {metadata['run_date']}",
        "",
        "## Purpose",
        "",
        "This experiment tests whether sequentially adding blocks of NHANES information improves the existing MASLD CatBoost classifier. Reinforcement learning (RL) is used for feature-block selection; CatBoost remains the predictive model. The agent does not learn a medical treatment policy or replace the supervised classifier.",
        "",
        "## Study design",
        "",
        f"- Outcome: the current operational MASLD label (CAP ≥{metadata['cap_threshold']:.0f} dB/m, at least one cardiometabolic risk criterion, and alcohol below the sex-specific boundary).",
        f"- Eligible classifiable fasting/LUX participants: {metadata['rows']:,}; development: {metadata['development_rows']:,}; locked test: {metadata['test_rows']:,}.",
        f"- Survey weight: `{metadata['survey_weight']}`. Metrics are survey-weighted point estimates; PSU groups are kept together in the outer split and cross-validation.",
        "- The outer test partition is separated before feature search. Q-learning receives only development-set cross-validation rewards; test results are evaluated after selection.",
        "- Each feature state is scored using 3-fold StratifiedGroupKFold on development data, with masked NHANES PSU groups kept intact. Reward metric: weighted out-of-fold average precision (AP).",
        "- A baseline and each single candidate block are evaluated first (warm start). The Q-learning episodes then explore combinations.",
        "",
        "## RL formulation",
        "",
        "- **State:** a bitmask representing which of six feature blocks have been added to the baseline.",
        "- **Actions:** add one unselected block, or stop.",
        "- **Reward:** AP(new state) − AP(current state), where both scores come from development OOF predictions.",
        "- **Agent:** tabular, epsilon-greedy Q-learning; learning rate 0.20, discount 1.0, epsilon `max(0.05, 0.8 × 0.97^episode)`, 100 episodes, seed 42.",
        f"- **Returned subset:** the highest-AP state visited during the search; ties prefer fewer added blocks. The agent evaluated {metadata['rl']['states_evaluated']} of {metadata['rl']['possible_states']} possible states.",
        "- **Learning curve:** best observed development CV AP and number of unique states evaluated by episode. Episode 0 is the warm-start result, before the Q-learning episodes.",
        f"- Warm-start AP was {warm_start_ap:.3f}; the best observed AP was {best_cv_ap:.3f}, first reached at episode {first_best_episode}.",
        "",
        f"![Development CV learning curve]({metadata['learning_curve_svg']})",
        "",
        f"Episode history is available as [{Path(metadata['learning_curve_csv']).name}]({metadata['learning_curve_csv']}).",
        "",
        "## Feature blocks and leakage controls",
        "",
        "Baseline features: age, sex, race/ethnicity, education, income-to-poverty ratio, ALT, AST, GGT, alkaline phosphatase, total bilirubin, and platelet count.",
        "",
        "| Candidate block | CV AP when added alone to baseline | Added fields |",
        "|---|---:|---|",
        *feature_rows,
        "",
        f"Selected blocks: **{selected_text}**.",
        "",
        "- BMI, waist, measured blood pressure, diabetes/HbA1c, triglycerides, HDL, alcohol variables, and CAP are excluded because they directly define the operational outcome; including them would make the model reproduce its label.",
        "- `LUXSMED` (liver stiffness) is allowed as a separately reported candidate, but it is measured in the same elastography exam. It is not appropriate for pre-elastography screening.",
        "- Prescription records are omitted because treatment status contributes to the outcome definition and raw medication codes need a validated drug-class mapping.",
        "- The dietary block uses the mean of available day-1/day-2 nutrient recalls; alcohol intake is excluded. Metrics still use the fasting-subsample weight, not a separately calibrated combined fasting/dietary weight.",
        "",
        "## Results",
        "",
        "| Model | CV AP | Test AP | Test ROC AUC | Test balanced accuracy | Test accuracy | Test precision | Test recall | Threshold |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *result_rows,
        "",
        f"- RL-selected CV AP change vs baseline: {optimized['cv_average_precision'] - baseline['cv_average_precision']:+.3f}.",
        f"- RL-selected test AP change vs baseline: {optimized['test']['average_precision'] - baseline['test']['average_precision']:+.3f}.",
        f"- Weighted test prevalence: {metadata['test_prevalence_weighted']:.1%}; majority-class accuracy: {metadata['majority_class_accuracy']:.1%}.",
    ]
    if no_stiffness is not None:
        lines.append(
            f"- Without same-exam stiffness, test AP is {no_stiffness['test']['average_precision']:.3f}, "
            f"precision {no_stiffness['test']['positive_precision']:.1%}, and "
            f"recall {no_stiffness['test']['positive_recall']:.1%}. This is a sensitivity model, not the RL-selected primary model."
        )
    not_selected = [
        label
        for block, label in (("lifestyle", "lifestyle"), ("dietary_recall", "dietary recall"))
        if block not in metadata["rl"]["selected_blocks"]
    ]
    if not_selected:
        lines.append(
            f"- The search did not select the {', '.join(not_selected)} blocks. "
            "Single-block scores do not rule out interactions with other blocks."
        )
    lines.extend(
        [
            "",
            "## Interpretation and limitations",
            "",
            "- The improvement curve tracks the best score observed on the same development CV data used to guide search. It is a search trace, not an independent estimate of generalization; it will be optimistic as the agent evaluates more states.",
            "- The locked test set was not used for reward or feature selection. Its one-time comparison is the final internal evaluation, not proof of statistical significance or external validity.",
            "- This is a cross-sectional operational phenotype, not a clinically adjudicated diagnosis or future-risk prediction. The cohort is restricted to the classifiable fasting/LUX intersection, not all MEC adults.",
            "- No design-based confidence intervals were calculated. Dietary recall and lifestyle measures are self-reported; combining their response patterns with fasting-subsample weights is not fully calibrated here.",
            "- Demographic context may encode structural inequities. Subgroup performance and external validation are needed before any operational use.",
            "- Results are exploratory and not for clinical use.",
            "",
            "## Reproducibility",
            "",
            "- Run: `.venv/bin/python optimize_masld_rl.py`.",
            f"- Seed: {metadata['seed']}; Q-learning episodes: {metadata['rl']['episodes']}; target weight: `{metadata['survey_weight']}`.",
            f"- Model bundles, metadata, Q-values, learning-curve CSV, and plot are stored in `{Path(metadata['learning_curve_svg']).parent}/`.",
            "",
        ]
    )
    return "\n".join(lines)


def run_optimization(
    episodes: int = 100,
    seed: int = 42,
    cache_dir: str | Path = "nhanes_cache",
    artifact_dir: str | Path = "benchmark_masld_rl_artifacts",
    results_file: str | Path = "optimise.md",
    study_file: str | Path = "reinforcement_learning.md",
) -> dict:
    cohort = load_nhanes_liver_cohort(include_masld=True, cache_dir=cache_dir)
    cohort = cohort.reset_index(drop=True)
    baseline_features, baseline_columns = prepare_features(cohort)
    additional_features = build_additional_features(cohort, cache_dir)
    all_features = pd.concat([baseline_features, additional_features], axis=1)
    if all_features.columns.duplicated().any():
        raise ValueError("Duplicate predictor columns after feature assembly")

    target = build_target(cohort, "masld")
    weights = pd.to_numeric(cohort["WTSAFPRP"], errors="coerce")
    valid = target.notna() & weights.notna() & np.isfinite(weights) & weights.gt(0)
    cohort = cohort.loc[valid].reset_index(drop=True)
    all_features = all_features.loc[valid].reset_index(drop=True)
    target = target.loc[valid].astype(str)
    weights = weights.loc[valid].to_numpy(dtype=np.float64)
    groups = make_psu_groups(cohort)

    classes = sorted(target.unique().tolist())
    if classes != ["masld", "not_masld"]:
        raise ValueError(f"Unexpected MASLD target classes: {classes}")
    class_to_id = {label: index for index, label in enumerate(classes)}
    y = target.map(class_to_id).to_numpy(dtype=np.int64)
    positive_index = class_to_id["masld"]

    outer = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    development_indices, test_indices = next(
        outer.split(all_features, y, groups=groups)
    )
    x_development = all_features.iloc[development_indices].reset_index(drop=True)
    y_development = y[development_indices]
    weights_development = weights[development_indices]
    groups_development = groups[development_indices]
    x_test = all_features.iloc[test_indices].reset_index(drop=True)
    y_test = y[test_indices]
    weights_test = weights[test_indices]

    cv_splits = list(
        StratifiedGroupKFold(
            n_splits=3,
            shuffle=True,
            random_state=100,
        ).split(x_development, y_development, groups=groups_development)
    )
    block_names = list(FEATURE_BLOCKS)
    score_cache: dict[int, float] = {}
    probability_cache: dict[int, np.ndarray] = {}
    def selected_columns(mask: int) -> list[str]:
        columns = list(baseline_columns)
        for index, block_name in enumerate(block_names):
            if mask & (1 << index):
                columns.extend(FEATURE_BLOCKS[block_name])
        return list(dict.fromkeys(columns))

    def evaluate_state(mask: int) -> float:
        if mask in score_cache:
            return score_cache[mask]
        columns = selected_columns(mask)
        probabilities = np.zeros((len(y_development), len(classes)), dtype=np.float64)
        counts = np.zeros(len(y_development), dtype=np.int64)
        for fold, (train_indices, validation_indices) in enumerate(cv_splits):
            bundle = fit_model(
                BASELINE_MODEL,
                x_development.iloc[train_indices][columns],
                y_development[train_indices],
                weights_development[train_indices],
                seed=1000 + fold,
                latent_dim=16,
                epochs=35,
            )
            fold_probabilities = predict_probabilities(
                bundle,
                x_development.iloc[validation_indices][columns],
            )
            probabilities[validation_indices] += fold_probabilities
            counts[validation_indices] += 1
        if np.any(counts == 0):
            raise RuntimeError("Some development rows did not receive an OOF prediction")
        probabilities /= counts[:, None]
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        metrics = calculate_metrics(
            y_development,
            probabilities,
            weights_development,
            classes,
            positive_index,
        )
        score = metrics["average_precision"]
        if score is None or not np.isfinite(score):
            raise ValueError(f"Invalid average-precision score for feature state {mask}")
        score_cache[mask] = float(score)
        probability_cache[mask] = probabilities
        return float(score)

    q_values, visits, episode_history = train_q_learning_agent(
        block_names,
        evaluate_state,
        episodes=episodes,
        seed=seed,
        initial_states=[1 << block_index for block_index in range(len(block_names))],
    )
    search_states_evaluated = len(score_cache)
    best_mask = max(
        score_cache,
        key=lambda mask: (score_cache[mask], -mask.bit_count()),
    )
    if score_cache[best_mask] <= score_cache[0]:
        best_mask = 0

    results = {}
    bundles = {}
    model_masks = [
        ("baseline", 0),
        ("rl_selected", best_mask),
    ]
    stiffness_index = block_names.index("liver_stiffness")
    without_stiffness_mask = best_mask & ~(1 << stiffness_index)
    if without_stiffness_mask != best_mask:
        model_masks.append(("rl_without_liver_stiffness", without_stiffness_mask))

    for name, mask in model_masks:
        columns = selected_columns(mask)
        evaluate_state(mask)
        oof_probabilities = probability_cache[mask]
        threshold = choose_binary_threshold(
            y_development,
            oof_probabilities[:, positive_index],
            weights_development,
            positive_index,
        )
        cv_metrics = calculate_metrics(
            y_development,
            oof_probabilities,
            weights_development,
            classes,
            positive_index,
            threshold,
        )
        ensemble_members = []
        test_predictions = []
        for fold, (train_indices, _) in enumerate(cv_splits):
            bundle = fit_model(
                BASELINE_MODEL,
                x_development.iloc[train_indices][columns],
                y_development[train_indices],
                weights_development[train_indices],
                seed=1000 + fold,
                latent_dim=16,
                epochs=35,
            )
            ensemble_members.append(bundle)
            test_predictions.append(
                predict_probabilities(bundle, x_test[columns])
            )
        ensemble = {"kind": "ensemble", "members": ensemble_members}
        test_probabilities = np.mean(test_predictions, axis=0)
        test_metrics = calculate_metrics(
            y_test,
            test_probabilities,
            weights_test,
            classes,
            positive_index,
            threshold,
        )
        bundles[name] = ensemble
        results[name] = {
            "cv_average_precision": cv_metrics["average_precision"],
            "cv_balanced_accuracy": cv_metrics["balanced_accuracy"],
            "selected_threshold": threshold,
            "test": test_metrics,
            "feature_count": len(columns),
            "feature_columns": columns,
        }

    artifact_path = Path(artifact_dir)
    artifact_path.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundles["baseline"], artifact_path / "baseline_model.joblib")
    joblib.dump(bundles["rl_selected"], artifact_path / "rl_selected_model.joblib")
    if "rl_without_liver_stiffness" in bundles:
        joblib.dump(
            bundles["rl_without_liver_stiffness"],
            artifact_path / "rl_without_liver_stiffness_model.joblib",
        )
    np.save(artifact_path / "q_values.npy", q_values)

    metadata = {
        "run_date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "target_mode": "masld",
        "cap_threshold": MASLD_CAP_THRESHOLD,
        "survey_weight": "WTSAFPRP",
        "seed": seed,
        "rows": int(len(y)),
        "development_rows": int(len(y_development)),
        "test_rows": int(len(y_test)),
        "target_classes": classes,
        "positive_class": "masld",
        "test_prevalence_weighted": float(
            np.average(y_test == positive_index, weights=weights_test)
        ),
        "majority_class_accuracy": float(
            max(
                np.average(y_test == class_index, weights=weights_test)
                for class_index in range(len(classes))
            )
        ),
        "baseline": results["baseline"],
        "rl_selected": results["rl_selected"],
        **(
            {"rl_without_liver_stiffness": results["rl_without_liver_stiffness"]}
            if "rl_without_liver_stiffness" in results
            else {}
        ),
        "feature_blocks": FEATURE_BLOCKS,
        "rl": {
            "episodes": episodes,
            "states_evaluated": search_states_evaluated,
            "possible_states": 1 << len(block_names),
            "visited_states": len(visits),
            "selected_blocks": [
                block_name
                for index, block_name in enumerate(block_names)
                if best_mask & (1 << index)
            ],
            "selected_state": best_mask,
            "single_block_cv_ap": {
                block_name: score_cache[1 << index]
                for index, block_name in enumerate(block_names)
            },
            "state_cv_average_precision": {
                str(mask): score for mask, score in sorted(score_cache.items())
            },
            "episode_history": episode_history,
        },
    }
    learning_curve_csv = artifact_path / "q_learning_episode_history.csv"
    learning_curve_svg = artifact_path / "rl_learning_curve.svg"
    metadata["learning_curve_csv"] = str(learning_curve_csv)
    metadata["learning_curve_svg"] = str(learning_curve_svg)
    pd.DataFrame(episode_history).to_csv(learning_curve_csv, index=False)
    _write_learning_curve_svg(
        episode_history,
        results["baseline"]["cv_average_precision"],
        learning_curve_svg,
    )
    results_path = Path(results_file)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(_build_report(metadata), encoding="utf-8")
    study_path = Path(study_file)
    study_path.parent.mkdir(parents=True, exist_ok=True)
    study_path.write_text(_build_reinforcement_learning_markdown(metadata), encoding="utf-8")
    (artifact_path / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RL feature-block optimization for the NHANES MASLD classifier"
    )
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-dir", default="nhanes_cache")
    parser.add_argument("--artifact-dir", default="benchmark_masld_rl_artifacts")
    parser.add_argument("--results-file", default="optimise.md")
    parser.add_argument("--study-file", default="reinforcement_learning.md")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    result = run_optimization(
        episodes=arguments.episodes,
        seed=arguments.seed,
        cache_dir=arguments.cache_dir,
        artifact_dir=arguments.artifact_dir,
        results_file=arguments.results_file,
        study_file=arguments.study_file,
    )
    print(
        json.dumps(
            {
                "selected_blocks": result["rl"]["selected_blocks"],
                "baseline_cv_ap": result["baseline"]["cv_average_precision"],
                "rl_cv_ap": result["rl_selected"]["cv_average_precision"],
                "baseline_test": result["baseline"]["test"],
                "rl_test": result["rl_selected"]["test"],
                "states_evaluated": result["rl"]["states_evaluated"],
                "learning_curve": result["learning_curve_svg"],
                "study_file": arguments.study_file,
            },
            indent=2,
        )
    )
