# Sample Evaluation Outputs

**Project:** An Explainable Fairness-Aware Evaluation Pipeline for On-Screen Marking  
**Status:** Demonstration package only. The source documents describe a design-stage project and do not contain empirical data. Every numeric result in this folder is deterministic synthetic data for testing the reporting workflow.

## Scope

This package covers the proposed OCR-confidence gate, semantic score comparison, peer-consistency signals, Isolation Forest-style anomaly scores, and human review routing. It is not a claim of model performance and must be replaced with real predictions and labels before inclusion in a research paper.

## Mathematical Equations and Formulae

For a binary classification output, let $TP$, $TN$, $FP$, and $FN$ denote true positives, true negatives, false positives, and false negatives.

$$Accuracy = \frac{TP + TN}{TP + TN + FP + FN}$$

$$Precision = \frac{TP}{TP + FP}, \quad Recall = \frac{TP}{TP + FN}$$

$$F1 = 2 \times \frac{Precision \times Recall}{Precision + Recall}$$

For agreement beyond chance, with observed agreement $p_o$ and expected agreement $p_e$:

$$\kappa = \frac{p_o - p_e}{1 - p_e}$$

For continuous score predictions $y_i$ and predictions $\hat{y}_i$:

$$MAE = \frac{1}{n} \sum_{i=1}^n |y_i - \hat{y}_i|$$

$$RMSE = \sqrt{\frac{1}{n} \sum_{i=1}^n (y_i - \hat{y}_i)^2}$$

$$R^2 = 1 - \frac{\sum_i (y_i - \hat{y}_i)^2}{\sum_i (y_i - \bar{y})^2}$$

For an Isolation Forest tree, the normalized path-length anomaly score is commonly represented as:

$$s(x, n) = 2^{-E[h(x)] / c(n)}$$

where $E[h(x)]$ is the mean path length, $n$ is the sample size, and $c(n)$ is the average path length of an unsuccessful search in a binary search tree. Higher $s(x,n)$ indicates greater anomaly evidence. A real implementation must document its library's score orientation and threshold convention.

The demonstration anomaly signal is a transparent proxy used only to create sample outputs:

$$A = 0.35(1-Q_{OCR}) + 0.35(1-C_{OCR}) + 0.30G_{peer}$$

where $Q_{OCR}$ is scan quality, $C_{OCR}$ is OCR confidence, and $G_{peer}$ is the peer-consistency gap.

## Evaluation Metrics by Testing Round

Metrics intentionally vary because each round uses a different deterministic synthetic sample. The complete table is also available as `data/metrics_by_round.csv`.

| round | accuracy | precision | recall | f1_score | cohen_kappa | mae | rmse | r2 | flag_rate | mean_ocr_confidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Round 1 | 0.675 | 0.85 | 0.6296 | 0.7234 | 0.35 | 5.145 | 6.4818 | 0.6598 | 0.2 | 0.8666 |
| Round 2 | 0.55 | 0.5909 | 0.5909 | 0.5909 | 0.0909 | 5.4948 | 6.9615 | 0.6095 | 0.2 | 0.8564 |
| Round 3 | 0.775 | 0.8235 | 0.7 | 0.7568 | 0.55 | 5.2092 | 6.6758 | 0.7323 | 0.2 | 0.8168 |
| Round 4 | 0.8 | 0.7222 | 0.8125 | 0.7647 | 0.5918 | 3.9745 | 4.8821 | 0.8454 | 0.2 | 0.8181 |

## Predicted and Actual Results

The full row-level table is in `data/predicted_vs_actual_results.csv`, including actual class, predicted class, actual score, predicted score, OCR signals, anomaly score, and flag status. A small preview follows:

| sample_id | round | actual_class | predicted_class | actual_score | predicted_score | ocr_quality | ocr_confidence | peer_consistency_gap | anomaly_score | flagged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R01-001 | Round 1 | 1 | 1 | 66.81 | 64.85 | 0.8577 | 0.8584 | 0.1359 | 0.1401 | 0 |
| R01-002 | Round 1 | 0 | 0 | 67.27 | 70.23 | 0.8229 | 0.8706 | 0.1468 | 0.1513 | 0 |
| R01-003 | Round 1 | 1 | 0 | 70.92 | 69.33 | 0.7117 | 0.8223 | 0.1441 | 0.2063 | 1 |
| R01-004 | Round 1 | 0 | 0 | 76.16 | 79.06 | 0.737 | 0.7197 | 0.2559 | 0.2669 | 1 |
| R01-005 | Round 1 | 0 | 0 | 65.17 | 72.19 | 0.8479 | 0.9644 | 0.1181 | 0.1011 | 0 |
| R01-006 | Round 1 | 1 | 1 | 52.06 | 41.76 | 0.6956 | 0.9019 | 0.1874 | 0.1971 | 0 |
| R01-007 | Round 1 | 1 | 0 | 59.26 | 61.56 | 0.7799 | 0.9226 | 0.2834 | 0.1892 | 0 |
| R01-008 | Round 1 | 1 | 1 | 59.1 | 49.6 | 0.8245 | 0.7363 | 0.1409 | 0.196 | 0 |
| R01-009 | Round 1 | 0 | 0 | 51.62 | 55.78 | 0.9187 | 0.8317 | 0.1061 | 0.1192 | 0 |
| R01-010 | Round 1 | 1 | 1 | 64.63 | 72.8 | 0.7004 | 0.753 | 0.2443 | 0.2646 | 1 |
| R01-011 | Round 1 | 1 | 0 | 48.21 | 34.58 | 0.8568 | 0.8524 | 0.1134 | 0.1358 | 0 |
| R01-012 | Round 1 | 1 | 1 | 82.47 | 100.0 | 0.8427 | 0.9437 | 0.2352 | 0.1453 | 0 |

## Confusion Matrix

Round 4 demonstration matrix, with rows as actual classes and columns as predicted classes:

```text
[[19  5]
 [ 3 13]]
```

The plotted version is `figures/02_confusion_matrix_round_4.png`.

## State Transition Matrix

Rows represent the current state and columns represent the next state. Counts are synthetic routing counts across the four rounds; zero entries mean no direct transition was encoded in this simple demonstration.

|  | OCR pending | Evaluated | Flagged | Reviewed | Released |
| --- | --- | --- | --- | --- | --- |
| OCR pending | 0 | 160 | 0 | 0 | 0 |
| Evaluated | 0 | 0 | 32 | 0 | 128 |
| Flagged | 0 | 0 | 0 | 32 | 0 |
| Reviewed | 0 | 0 | 0 | 0 | 32 |
| Released | 0 | 0 | 0 | 0 | 0 |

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
