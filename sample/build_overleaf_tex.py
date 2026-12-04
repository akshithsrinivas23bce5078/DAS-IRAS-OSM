from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def tex_table(frame: pd.DataFrame, index: bool = False) -> str:
    return frame.to_latex(
        index=index,
        escape=True,
        longtable=True,
        caption=None,
        label=None,
        column_format="l" + "r" * (len(frame.columns) + (1 if index else 0)),
    )


def main() -> None:
    metrics = pd.read_csv(DATA / "metrics_by_round.csv").round(4)
    results = pd.read_csv(DATA / "predicted_vs_actual_results.csv").round(4)
    transitions = pd.read_csv(DATA / "state_transition_matrix.csv", index_col=0)
    metrics_latex = tex_table(metrics)
    results_latex = tex_table(results)
    transitions_latex = tex_table(transitions, index=True)

    tex = r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=0.7in]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{longtable}
\usepackage{pdflscape}
\usepackage{hyperref}
\usepackage{float}
\usepackage{xurl}
\hypersetup{colorlinks=true,linkcolor=blue,urlcolor=blue}
\setlength{\LTleft}{0pt}
\setlength{\LTright}{0pt}

\title{Sample Evaluation Outputs\\\large Explainable Fairness-Aware Evaluation Pipeline for On-Screen Marking}
\author{Sample results package}
\date{14 September 2026}

\begin{document}
\maketitle

\textbf{Status.} This is a demonstration package, not an empirical research result. The supplied project documents describe a design-stage pipeline and contain no dataset, ground-truth labels, or model predictions. All numeric values in this PDF are deterministic synthetic values generated only to demonstrate the analysis workflow.

\section{Introduction}
On-Screen Marking (OSM) systems reduce the logistical burden of paper-based examination, but they still face risks from poor scans, identity mismatches, inconsistent marking, and delayed discovery of unusual scoring patterns. This sample paper presents an explainable fairness-aware evaluation pipeline that combines cryptographic identity mapping, hybrid OCR and language-model digitisation, transformer-based semantic scoring, anomaly detection, and human review.

The central research question is: can a single auditable pipeline connect scan-quality control, semantic answer evaluation, and proactive statistical quality assurance before results are released? The proposed design is motivated by the need to show not only a final score, but also the evidence and transition history that produced it.

	extbf{Sample-paper status.} This is a demonstration package, not an empirical research result. The supplied project documents describe a design-stage pipeline and contain no dataset, ground-truth labels, or model predictions. All numeric values in this PDF are deterministic synthetic values generated only to demonstrate the analysis workflow.

\section{Literature Review}
Automated Essay Scoring (AES) has progressed from surface-feature systems such as Project Essay Grade to feature-rich commercial systems and transformer-based models. Earlier systems relied on length, punctuation, lexical, syntactic, or discourse features. Recent research uses contextual embeddings from BERT, RoBERTa, DeBERTa, Sentence-BERT, and related encoders to compare answers with rubrics or reference responses.

The OSM literature and deployment reports show that large-scale platforms can support scanning, masking, examiner allocation, automated totalling, and seeded-script quality checks. However, these platforms generally focus on human marking workflows rather than semantic scoring of handwritten responses or unsupervised analysis of the complete mark population.

Isolation Forest is an established unsupervised anomaly-detection method for high-dimensional data. It is attractive here because it does not require a complete anomaly label set, but raw isolation scores are not inherently explanatory. DIFFI and related feature-importance approaches are therefore relevant to the proposed auditing interface.

\section{The Survey}
This paper includes a structured literature and platform survey rather than a participant survey. The survey compares AES and Automated Short Answer Grading systems, deployed OSM platforms, and anomaly-detection research using the following criteria: identity protection, handwriting digitisation, scoring method, anomaly detection, fairness mechanism, explainability, human review, validation evidence, and redress model.

\begin{table}[H]
\centering
\small
\begin{tabular}{p{0.23\textwidth}p{0.32\textwidth}p{0.32\textwidth}}
	oprule
Criterion & Existing systems surveyed & Proposed sample pipeline \\
\midrule
Identity protection & Procedural masking or platform controls & Cryptographic barcode/QR mapping before evaluation \\
Digitisation & Usually assumes clean text or uses scanning logistics & OCR confidence gate with rescan routing \\
Scoring & Feature-based, transformer-based, or human marking & DeBERTa-v3 semantic scoring plus human review \\
Quality assurance & Seeded scripts, tolerance checks, or arithmetic validation & Full-population anomaly scoring with Isolation Forest \\
Explainability & Often limited or undocumented & Evidence panel with score, confidence, peer gap, and reason \\
Redress & Frequently reactive and post-result & Proactive routing before release \\
\bottomrule
\end{tabular}
\caption{Structured survey of relevant evaluation-system capabilities.}
\end{table}

\section{Related Work}
Legacy AES systems demonstrate that linguistic features can correlate with human scores, but they may reward superficial properties such as length. Transformer-based scoring improves contextual representation and supports semantic comparison, while recent work also highlights risks such as model sensitivity to generated text and domain shift. Deployed OSM platforms demonstrate operational scale, identity masking, examiner allocation, and seeded-script checks. Isolation Forest and its explanation extensions provide the statistical basis for detecting unusual combinations of peer-consistency, OCR, and model-score features.

\section{Research Gaps}
The survey indicates four gaps. First, AES research generally assumes typed or already-clean text and does not solve the upstream scan-quality problem. Second, OSM platforms provide logistics and human marking but do not usually apply semantic NLP scoring to handwritten answers. Third, seeded-script checks sample examiner behaviour, whereas a full-population anomaly layer can inspect all evaluated scripts. Fourth, anomaly scores alone do not explain why a case was flagged. The proposed architecture addresses these gaps conceptually, but the claims require empirical validation on real examination data.

\section{Methods}
The sample method has five stages. Identity metadata are mapped to a pseudonymous script identifier. Scanned pages are processed by OCR and an LLM-assisted correction layer, with low-confidence pages paused for rescan. DeBERTa-v3-style embeddings compare the answer with rubric and peer references. The resulting quality, confidence, score, and peer-consistency features are passed to an anomaly detector. Finally, flagged scripts are routed to a senior evaluator who can inspect the evidence and approve, correct, or return the script.

For a reference answer $r$ and response $a$, a conceptual semantic score is
\begin{equation}
S_{sem}=w_1\,\operatorname{sim}(a,r)+w_2\,C_{context}+w_3\,C_{coherence}, \qquad \sum_{j=1}^{3}w_j=1.
\end{equation}
The combined evaluation score can be represented as
\begin{equation}
S_{final}=\alpha S_{sem}+\beta S_{human}+\gamma S_{rubric}, \qquad \alpha+\beta+\gamma=1.
\end{equation}
The OCR gate is defined by
\begin{equation}
G_{OCR}=\begin{cases}1,& C_{OCR}\geq\tau_{OCR},\\0,& C_{OCR}<\tau_{OCR},\end{cases}
\end{equation}
where $\tau_{OCR}$ is selected using a validation set. A zero gate routes the script to rescanning rather than scoring.

\section{System Architecture}
The architecture has six logical layers: secure intake, OCR and quality control, semantic evaluation, anomaly detection, explainability, and human release control. The secure intake layer separates candidate identity from the pseudonymous script record. The quality layer records OCR confidence and rejects unreadable pages. The semantic layer produces rubric-aware scores. The anomaly layer analyses score and consistency features. The explainability layer exposes the evidence behind a flag, and the HITL layer controls final release.

\begin{table}[H]
\centering
\small
\begin{tabular}{p{0.22\textwidth}p{0.64\textwidth}}
	oprule
Layer & Main responsibility \\
\midrule
Secure intake & Verify barcode/QR identity mapping and create pseudonymous script IDs \\
OCR quality control & Extract text, retain confidence scores, and route poor scans for rescanning \\
Semantic evaluation & Compare responses with rubrics and references using contextual embeddings \\
Anomaly detection & Detect unusual combinations of score, confidence, and peer-consistency signals \\
Explainable audit & Present feature evidence, score differences, and transition history \\
HITL release & Allow senior review, correction, approval, and controlled result release \\
\bottomrule
\end{tabular}
\caption{System architecture layers.}
\end{table}

\section{Data Flow}
The data flow is: scanned answer book $\rightarrow$ identity verification $\rightarrow$ OCR and confidence gate $\rightarrow$ digitised response $\rightarrow$ rubric and peer comparison $\rightarrow$ predicted score $\rightarrow$ anomaly score $\rightarrow$ HITL review $\rightarrow$ release. Each transition is logged so that a reviewer can reconstruct how a script moved from intake to release.

For state $i$ and state $j$, the empirical transition probability is
\begin{equation}
P_{ij}=\frac{N_{ij}}{\sum_k N_{ik}},
\end{equation}
where $N_{ij}$ is the number of observed transitions from state $i$ to state $j$. A row with no outgoing transitions is treated as an absorbing state. The state-transition matrix included later is a synthetic example of this audit log.

\section{Scope}
The package represents the proposed OCR-confidence gate, semantic score comparison, peer-consistency signals, Isolation Forest-style anomaly scores, and human review routing. It must be replaced with real observations before use in a research paper.

\section{Mathematical Equations and Formulae}
Let $TP$, $TN$, $FP$, and $FN$ denote true positives, true negatives, false positives, and false negatives.
\begin{align}
\text{Accuracy} &= \frac{TP+TN}{TP+TN+FP+FN},\\
\text{Precision} &= \frac{TP}{TP+FP}, \qquad
\text{Recall} = \frac{TP}{TP+FN},\\
F1 &= 2\times\frac{\text{Precision}\times\text{Recall}}{\text{Precision}+\text{Recall}},\\
\kappa &= \frac{p_o-p_e}{1-p_e}.
\end{align}
For continuous score predictions $y_i$ and $\hat{y}_i$:
\begin{align}
MAE &= \frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|,\\
RMSE &= \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2},\\
R^2 &= 1-\frac{\sum_i(y_i-\hat{y}_i)^2}{\sum_i(y_i-\bar{y})^2}.
\end{align}
For an Isolation Forest tree, a normalized path-length score is commonly represented as
\begin{equation}
s(x,n)=2^{-E[h(x)]/c(n)},
\end{equation}
where $E[h(x)]$ is the mean path length and $c(n)$ is the average unsuccessful-search path length. Higher $s(x,n)$ indicates greater anomaly evidence; a real implementation must document its library's score orientation and threshold convention. The transparent demonstration proxy is
\begin{equation}
A=0.35(1-Q_{OCR})+0.35(1-C_{OCR})+0.30G_{peer}.
\end{equation}

\section{Evaluation Metrics by Testing Round}
The metrics intentionally vary because each testing round uses a different deterministic synthetic sample.\
""" + metrics_latex + r"""

\section{Predicted and Actual Results}
The following landscape table contains every synthetic row generated for this sample package. The columns include the actual and predicted class, actual and predicted score, OCR signals, anomaly score, and flag status.
\begin{landscape}
""" + results_latex + r"""
\end{landscape}

\section{Confusion Matrix}
The Round 4 demonstration confusion matrix is shown in Figure~\ref{fig:confusion}. Rows are actual classes and columns are predicted classes.
\begin{figure}[H]
\centering
\includegraphics[width=0.48\textwidth]{figures/02_confusion_matrix_round_4.png}
\caption{Confusion matrix for the Round 4 demonstration.}
\label{fig:confusion}
\end{figure}

\section{State Transition Matrix}
This matrix is explicitly included because it is required for the audit workflow. Rows represent the current state and columns represent the next state. The counts are synthetic routing counts across four rounds.
\begin{landscape}
""" + transitions_latex + r"""
\end{landscape}
\begin{figure}[H]
\centering
\includegraphics[width=0.72\textwidth]{figures/07_state_transition_matrix.png}
\caption{State transition matrix for OCR pending, evaluated, flagged, reviewed, and released states.}
\label{fig:transitions}
\end{figure}

\section{Graphs, Heatmaps, Pie Chart, and Plots}
\begin{figure}[H]\centering\includegraphics[width=0.95\textwidth]{figures/01_metrics_by_round.png}\caption{Metrics and score error by testing round.}\end{figure}
\begin{figure}[H]\centering\includegraphics[width=0.85\textwidth]{figures/03_feature_correlation_heatmap.png}\caption{Feature correlation heatmap.}\end{figure}
\begin{figure}[H]\centering\includegraphics[width=0.72\textwidth]{figures/04_actual_vs_predicted_scores.png}\caption{Actual versus predicted scores.}\end{figure}
\begin{figure}[H]\centering\includegraphics[width=0.72\textwidth]{figures/05_anomaly_score_distributions.png}\caption{Anomaly-score distributions by testing round.}\end{figure}
\begin{figure}[H]\centering\includegraphics[width=0.55\textwidth]{figures/06_flagged_scripts_pie_chart.png}\caption{Flagged versus not flagged scripts.}\end{figure}

\section{Conclusion}
This sample package demonstrates the intended evaluation-report structure: score agreement, classification quality, anomaly routing, state transitions, and visual diagnostics are separated and reproducibly generated. The outputs show how performance can be compared across testing rounds and how flagged cases can be routed for human review. They do not validate the proposed pipeline. Empirical conclusions require a documented dataset, ground-truth human marks, OCR ground truth, model versions, train/test partitions, confidence intervals, and a pre-registered anomaly threshold. The next step is to replace the synthetic inputs with real actual labels and model predictions while preserving the audit tables and figure-generation code.

\section{Future Work}
Future implementation should collect a consented and anonymised corpus of handwritten answers, human rubric scores, OCR transcriptions, and review decisions. The pipeline should then be evaluated using subject-stratified train, validation, and test partitions, confidence intervals, calibration curves, subgroup fairness analysis, and ablation studies for the OCR gate, semantic scorer, anomaly detector, and explanation layer. Thresholds should be selected on validation data rather than tuned on the test set. Further work should compare Isolation Forest with robust covariance, one-class SVM, Local Outlier Factor, and rotated or extended isolation methods. A production system should also measure latency, rescan rates, reviewer workload, correction rates, and the rate of false flags before any operational deployment.

\section{References}
\begin{enumerate}
\item Carletti, M., Terzi, M., and Susto, G. A. (2020). \textit{Interpretable anomaly detection with DIFFI: Depth-based isolation forest feature importance}. arXiv:2007.11117.
\item Liu, F. T., Ting, K. M., and Zhou, Z.-H. (2008/2012). \textit{Isolation forest}.
\item Rudner, L. M., Garcia, V., and Welch, C. (2006). \textit{An evaluation of IntelliMetric essay scoring system}. The Journal of Technology, Learning and Assessment, 4(4).
\item Susanto, H., Gunawan, A. A. S., and Hasani, M. F. (2024). \textit{Development of automated essay scoring system using DeBERTa as a transformer-based language model}. Springer.
\item Xiang, H., Zhang, X., Hu, H., Qi, L., Dou, W., Dras, M., and Beheshti, A. (2023). \textit{OptIForest: Optimal isolation forest for anomaly detection}. arXiv:2306.12703.
\item DA1 -- FDS Project and DA2 -- Comparative Study, supplied project documents.
\end{enumerate}

\end{document}
"""
    (ROOT / "overleaf_sample_results.tex").write_text(tex, encoding="utf-8")
    print("Wrote overleaf_sample_results.tex")


if __name__ == "__main__":
    main()