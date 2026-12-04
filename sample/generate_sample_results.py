from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
DATA_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

ROUNDS = ["Round 1", "Round 2", "Round 3", "Round 4"]
STATES = ["OCR pending", "Evaluated", "Flagged", "Reviewed", "Released"]


def markdown_table(frame: pd.DataFrame, include_index: bool = False) -> str:
    table = frame.copy()
    if include_index:
        table.insert(0, "", table.index)
    headers = [str(column) for column in table.columns]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in table.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def make_round_data(round_index: int, sample_count: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(20260914 + round_index)
    actual = rng.integers(0, 2, size=sample_count)
    quality = np.clip(rng.normal(0.82 - 0.03 * round_index, 0.08, sample_count), 0.4, 0.99)
    confidence = np.clip(rng.normal(0.88 - 0.02 * round_index, 0.07, sample_count), 0.45, 0.99)
    peer_gap = np.clip(rng.normal(0.16 + 0.025 * round_index, 0.08, sample_count), 0.01, 0.5)
    anomaly_score = np.clip(0.35 * (1 - quality) + 0.35 * (1 - confidence) + 0.3 * peer_gap, 0, 1)
    error_rate = 0.25 - 0.035 * round_index
    predicted = actual.copy()
    flip = rng.random(sample_count) < error_rate
    predicted[flip] = 1 - predicted[flip]
    flagged = (anomaly_score >= np.quantile(anomaly_score, 0.8)).astype(int)
    actual_score = np.clip(rng.normal(68 + 2 * round_index, 12, sample_count), 0, 100)
    predicted_score = np.clip(actual_score + rng.normal(2 - 0.7 * round_index, 8 - round_index, sample_count), 0, 100)
    return pd.DataFrame(
        {
            "sample_id": [f"R{round_index + 1:02d}-{i + 1:03d}" for i in range(sample_count)],
            "round": ROUNDS[round_index],
            "actual_class": actual,
            "predicted_class": predicted,
            "actual_score": actual_score.round(2),
            "predicted_score": predicted_score.round(2),
            "ocr_quality": quality.round(4),
            "ocr_confidence": confidence.round(4),
            "peer_consistency_gap": peer_gap.round(4),
            "anomaly_score": anomaly_score.round(4),
            "flagged": flagged,
        }
    )


def calculate_metrics(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for round_name, group in data.groupby("round", sort=False):
        actual_class = group["actual_class"]
        predicted_class = group["predicted_class"]
        rows.append(
            {
                "round": round_name,
                "accuracy": accuracy_score(actual_class, predicted_class),
                "precision": precision_score(actual_class, predicted_class, zero_division=0),
                "recall": recall_score(actual_class, predicted_class, zero_division=0),
                "f1_score": f1_score(actual_class, predicted_class, zero_division=0),
                "cohen_kappa": cohen_kappa_score(actual_class, predicted_class),
                "mae": mean_absolute_error(group["actual_score"], group["predicted_score"]),
                "rmse": mean_squared_error(group["actual_score"], group["predicted_score"]) ** 0.5,
                "r2": r2_score(group["actual_score"], group["predicted_score"]),
                "flag_rate": group["flagged"].mean(),
                "mean_ocr_confidence": group["ocr_confidence"].mean(),
            }
        )
    return pd.DataFrame(rows)


def make_state_transitions() -> pd.DataFrame:
    transitions = pd.DataFrame(
        [
            [0, 160, 0, 0, 0],
            [0, 0, 32, 0, 128],
            [0, 0, 0, 32, 0],
            [0, 0, 0, 0, 32],
            [0, 0, 0, 0, 0],
        ],
        index=STATES,
        columns=STATES,
    )
    return transitions


def save_figures(data: pd.DataFrame, metrics: pd.DataFrame, transitions: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid", palette="colorblind")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    metric_columns = ["accuracy", "precision", "recall", "f1_score", "cohen_kappa"]
    metrics.set_index("round")[metric_columns].plot(marker="o", ax=axes[0], ylim=(0, 1.05))
    axes[0].set_title("Classification metrics by testing round")
    axes[0].set_ylabel("Metric value")
    axes[0].tick_params(axis="x", rotation=20)
    metrics.set_index("round")["mae"].plot(marker="o", color="#d95f02", ax=axes[1], label="MAE")
    metrics.set_index("round")["rmse"].plot(marker="s", color="#1b9e77", ax=axes[1], label="RMSE")
    axes[1].set_title("Score error by testing round")
    axes[1].set_ylabel("Error in score points")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_metrics_by_round.png", dpi=180)
    plt.close(fig)

    final_round = data[data["round"] == ROUNDS[-1]]
    matrix = confusion_matrix(final_round["actual_class"], final_round["predicted_class"])
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
    ax.set_title("Confusion matrix: Round 4 demonstration")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_confusion_matrix_round_4.png", dpi=180)
    plt.close(fig)

    correlation_columns = ["actual_score", "predicted_score", "ocr_quality", "ocr_confidence", "peer_consistency_gap", "anomaly_score"]
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(data[correlation_columns].corr(), annot=True, fmt=".2f", cmap="vlag", center=0, ax=ax)
    ax.set_title("Feature correlation heatmap")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_feature_correlation_heatmap.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.scatterplot(data=data, x="actual_score", y="predicted_score", hue="round", style="flagged", ax=ax)
    ax.plot([0, 100], [0, 100], linestyle="--", color="black", linewidth=1)
    ax.set_title("Actual versus predicted scores")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_actual_vs_predicted_scores.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.histplot(data=data, x="anomaly_score", hue="round", bins=12, element="step", stat="density", common_norm=False, ax=ax)
    ax.set_title("Anomaly-score distributions by round")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_anomaly_score_distributions.png", dpi=180)
    plt.close(fig)

    release_counts = data["flagged"].map({0: "Not flagged", 1: "Flagged"}).value_counts()
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.pie(release_counts.values, labels=release_counts.index, autopct="%1.1f%%", startangle=90, colors=["#66c2a5", "#fc8d62"])
    ax.set_title("Flagged versus not flagged scripts")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "06_flagged_scripts_pie_chart.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(transitions, annot=True, fmt="d", cmap="YlGnBu", cbar=False, ax=ax)
    ax.set_title("State transition matrix: demonstration counts")
    ax.set_xlabel("To state")
    ax.set_ylabel("From state")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "07_state_transition_matrix.png", dpi=180)
    plt.close(fig)


def write_report(data: pd.DataFrame, metrics: pd.DataFrame, transitions: pd.DataFrame) -> None:
    table = metrics.copy()
    numeric_columns = table.select_dtypes(include="number").columns
    table[numeric_columns] = table[numeric_columns].round(4)
    confusion = confusion_matrix(data[data["round"] == ROUNDS[-1]]["actual_class"], data[data["round"] == ROUNDS[-1]]["predicted_class"])
    report = f"""# Sample Evaluation Outputs

**Project:** An Explainable Fairness-Aware Evaluation Pipeline for On-Screen Marking  
**Status:** Demonstration package only. The source documents describe a design-stage project and do not contain empirical data. Every numeric result in this folder is deterministic synthetic data for testing the reporting workflow.

## Scope

This package covers the proposed OCR-confidence gate, semantic score comparison, peer-consistency signals, Isolation Forest-style anomaly scores, and human review routing. It is not a claim of model performance and must be replaced with real predictions and labels before inclusion in a research paper.

## Mathematical Equations and Formulae

For a binary classification output, let $TP$, $TN$, $FP$, and $FN$ denote true positives, true negatives, false positives, and false negatives.

$$Accuracy = \\frac{{TP + TN}}{{TP + TN + FP + FN}}$$

$$Precision = \\frac{{TP}}{{TP + FP}}, \\quad Recall = \\frac{{TP}}{{TP + FN}}$$

$$F1 = 2 \\times \\frac{{Precision \\times Recall}}{{Precision + Recall}}$$

For agreement beyond chance, with observed agreement $p_o$ and expected agreement $p_e$:

$$\\kappa = \\frac{{p_o - p_e}}{{1 - p_e}}$$

For continuous score predictions $y_i$ and predictions $\\hat{{y}}_i$:

$$MAE = \\frac{{1}}{{n}} \\sum_{{i=1}}^n |y_i - \\hat{{y}}_i|$$

$$RMSE = \\sqrt{{\\frac{{1}}{{n}} \\sum_{{i=1}}^n (y_i - \\hat{{y}}_i)^2}}$$

$$R^2 = 1 - \\frac{{\\sum_i (y_i - \\hat{{y}}_i)^2}}{{\\sum_i (y_i - \\bar{{y}})^2}}$$

For an Isolation Forest tree, the normalized path-length anomaly score is commonly represented as:

$$s(x, n) = 2^{{-E[h(x)] / c(n)}}$$

where $E[h(x)]$ is the mean path length, $n$ is the sample size, and $c(n)$ is the average path length of an unsuccessful search in a binary search tree. Higher $s(x,n)$ indicates greater anomaly evidence. A real implementation must document its library's score orientation and threshold convention.

The demonstration anomaly signal is a transparent proxy used only to create sample outputs:

$$A = 0.35(1-Q_{{OCR}}) + 0.35(1-C_{{OCR}}) + 0.30G_{{peer}}$$

where $Q_{{OCR}}$ is scan quality, $C_{{OCR}}$ is OCR confidence, and $G_{{peer}}$ is the peer-consistency gap.

## Evaluation Metrics by Testing Round

Metrics intentionally vary because each round uses a different deterministic synthetic sample. The complete table is also available as `data/metrics_by_round.csv`.

{markdown_table(table)}

## Predicted and Actual Results

The full row-level table is in `data/predicted_vs_actual_results.csv`, including actual class, predicted class, actual score, predicted score, OCR signals, anomaly score, and flag status. A small preview follows:

{markdown_table(data.head(12).round(4))}

## Confusion Matrix

Round 4 demonstration matrix, with rows as actual classes and columns as predicted classes:

```text
{confusion}
```

The plotted version is `figures/02_confusion_matrix_round_4.png`.

## State Transition Matrix

Rows represent the current state and columns represent the next state. Counts are synthetic routing counts across the four rounds; zero entries mean no direct transition was encoded in this simple demonstration.

{markdown_table(transitions, include_index=True)}

The plotted version is `figures/07_state_transition_matrix.png`.

## Graphs, Heatmaps, Pie Chart, and Plots

![Metrics by round](figures/01_metrics_by_round.png)

![Confusion matrix](figures/02_confusion_matrix_round_4.png)

![Feature correlation heatmap](figures/03_feature_correlation_heatmap.png)

![Actual versus predicted scores](figures/04_actual_vs_predicted_scores.png)

![Anomaly distributions](figures/05_anomaly_score_distributions.png)

![Flagged scripts pie chart](figures/06_flagged_scripts_pie_chart.png)

![State transition matrix](figures/07_state_transition_matrix.png)

## Demonstration Conclusion

This sample package demonstrates the intended evaluation-report structure: score agreement, classification quality, anomaly routing, state transitions, and visual diagnostics are separated and reproducibly generated. The outputs show how performance can be compared across multiple testing rounds and how flagged cases can be routed for human review. They do not validate the proposed pipeline. Empirical conclusions require a documented dataset, ground-truth human marks, OCR ground truth, model versions, train/test partitions, confidence intervals, and a pre-registered anomaly threshold. The most important next step is to replace the synthetic generator inputs with real actual labels and model predictions while preserving the same audit tables and figure-generation code.

## References

1. Carletti, M., Terzi, M., & Susto, G. A. (2020). *Interpretable anomaly detection with DIFFI: Depth-based isolation forest feature importance*. arXiv:2007.11117.
2. Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008/2012). *Isolation forest*.
3. Rudner, L. M., Garcia, V., & Welch, C. (2006). *An evaluation of IntelliMetric essay scoring system*. The Journal of Technology, Learning and Assessment, 4(4).
4. Susanto, H., Gunawan, A. A. S., & Hasani, M. F. (2024). *Development of automated essay scoring system using DeBERTa as a transformer-based language model*. Springer.
5. Xiang, H., Zhang, X., Hu, H., Qi, L., Dou, W., Dras, M., & Beheshti, A. (2023). *OptIForest: Optimal isolation forest for anomaly detection*. arXiv:2306.12703.
6. `DA1/DA1 - FDS project.docx` and `DA2/Comparative_Study_DA1_FDS_Project.docx`, supplied project documents.

## Reproduction

Run `python generate_sample_results.py` from this folder. The script recreates all CSV files and PNG figures with the fixed random seeds shown in the source.
"""
    (ROOT / "sample_results.md").write_text(report, encoding="utf-8")


def main() -> None:
    data = pd.concat([make_round_data(index) for index in range(len(ROUNDS))], ignore_index=True)
    metrics = calculate_metrics(data)
    transitions = make_state_transitions()
    data.to_csv(DATA_DIR / "predicted_vs_actual_results.csv", index=False)
    metrics.to_csv(DATA_DIR / "metrics_by_round.csv", index=False)
    transitions.to_csv(DATA_DIR / "state_transition_matrix.csv")
    save_figures(data, metrics, transitions)
    write_report(data, metrics, transitions)
    print(f"Generated {len(data)} sample rows, {len(metrics)} testing rounds, and 7 figures in {ROOT}")


if __name__ == "__main__":
    main()