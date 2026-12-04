import os
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score, cohen_kappa_score, confusion_matrix, f1_score,
    mean_absolute_error, mean_squared_error, precision_score, r2_score,
    recall_score, roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
DATA_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

def generate_data():
    rng = np.random.default_rng(42)
    n = 1600
    
    batches = np.repeat(['Batch 1', 'Batch 2', 'Batch 3', 'Batch 4'], 400)
    
    actual_score = np.clip(rng.normal(65, 15, n), 0, 100)
    actual_class = (actual_score >= 70).astype(int)
    
    ground_truth_anomaly = rng.choice([0, 1], size=n, p=[0.85, 0.15])
    anomaly_type = np.where(ground_truth_anomaly == 1, rng.choice(['Score drift', 'OCR degradation', 'Peer inconsistency'], size=n), 'None')
    
    ocr_quality = np.clip(rng.normal(0.85, 0.05, n), 0, 1)
    ocr_confidence = np.clip(rng.normal(0.85, 0.05, n), 0, 1)
    
    ocr_quality[anomaly_type == 'OCR degradation'] *= rng.uniform(0.5, 0.8, size=(anomaly_type == 'OCR degradation').sum())
    ocr_confidence[anomaly_type == 'OCR degradation'] *= rng.uniform(0.5, 0.7, size=(anomaly_type == 'OCR degradation').sum())
    
    ocr_gate_pass = (ocr_confidence >= 0.70).astype(int)
    
    semantic_similarity = np.clip(rng.normal(0.8, 0.1, n), 0, 1)
    semantic_accuracy = np.clip(rng.normal(0.8, 0.1, n), 0, 1)
    coherence = np.clip(rng.normal(0.8, 0.1, n), 0, 1)
    
    peer_consistency_gap = np.clip(rng.normal(0.1, 0.05, n), 0, 1)
    peer_consistency_gap[anomaly_type == 'Peer inconsistency'] += rng.uniform(0.2, 0.4, size=(anomaly_type == 'Peer inconsistency').sum())
    
    predicted_score = actual_score + rng.normal(0, 5, n)
    drift_indices = anomaly_type == 'Score drift'
    predicted_score[drift_indices] += rng.uniform(-15, 15, size=drift_indices.sum())
    predicted_score = np.clip(predicted_score, 0, 100)
    
    predicted_class = (predicted_score >= 70).astype(int)
    score_error = np.abs(actual_score - predicted_score)
    
    protected_group = rng.choice(['Group A', 'Group B'], size=n, p=[0.51, 0.49])
    
    df = pd.DataFrame({
        'sample_id': [f'S{i:04d}' for i in range(1, n+1)],
        'batch': batches,
        'protected_group': protected_group,
        'ground_truth_anomaly': ground_truth_anomaly,
        'anomaly_type': anomaly_type,
        'actual_score': actual_score,
        'predicted_score': predicted_score,
        'actual_class': actual_class,
        'predicted_class': predicted_class,
        'ocr_quality': ocr_quality,
        'ocr_confidence': ocr_confidence,
        'semantic_similarity': semantic_similarity,
        'semantic_accuracy': semantic_accuracy,
        'coherence': coherence,
        'peer_consistency_gap': peer_consistency_gap,
        'score_error': score_error,
        'ocr_gate_pass': ocr_gate_pass
    })
    return df

def run_anomaly_detection(df):
    passed_df = df[df['ocr_gate_pass'] == 1].copy()
    features = ['ocr_quality', 'ocr_confidence', 'semantic_similarity', 'semantic_accuracy', 'coherence', 'peer_consistency_gap', 'score_error']
    X = passed_df[features]
    
    iso = IsolationForest(n_estimators=300, contamination=0.15, random_state=42)
    iso.fit(X)
    
    scores = -iso.score_samples(X) 
    preds = iso.predict(X)
    flagged = (preds == -1).astype(int)
    
    passed_df['anomaly_score'] = scores
    passed_df['flagged'] = flagged
    
    df = df.merge(passed_df[['sample_id', 'anomaly_score', 'flagged']], on='sample_id', how='left')
    df['flagged'] = df['flagged'].fillna(0)
    
    return df

def generate_figures(df):
    sns.set_theme(style="whitegrid", palette="colorblind")
    
    # 01_metrics_by_round.png (Fig 2 and 3)
    metrics_list = []
    for batch, group in df.groupby('batch'):
        acc = accuracy_score(group['actual_class'], group['predicted_class'])
        prec = precision_score(group['actual_class'], group['predicted_class'], zero_division=0)
        rec = recall_score(group['actual_class'], group['predicted_class'], zero_division=0)
        f1 = f1_score(group['actual_class'], group['predicted_class'], zero_division=0)
        kappa = cohen_kappa_score(group['actual_class'], group['predicted_class'])
        mae = mean_absolute_error(group['actual_score'], group['predicted_score'])
        rmse = mean_squared_error(group['actual_score'], group['predicted_score']) ** 0.5
        metrics_list.append({'batch': batch, 'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1, 'kappa': kappa, 'mae': mae, 'rmse': rmse})
    metrics_df = pd.DataFrame(metrics_list)
    
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    metrics_df.set_index('batch')[['accuracy', 'precision', 'recall', 'f1', 'kappa']].plot(marker='o', ax=axes[0])
    axes[0].set_title("Fig 2. Classification metrics by testing round")
    metrics_df.set_index('batch')[['mae', 'rmse']].plot(marker='s', ax=axes[1])
    axes[1].set_title("Fig 3. Score error by testing round")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_metrics_by_round.png", dpi=180)
    plt.close(fig)
    
    # 02_confusion_matrix_round_4.png (Fig 4)
    b4 = df[df['batch'] == 'Batch 4']
    cm = confusion_matrix(b4['actual_class'], b4['predicted_class'])
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax)
    ax.set_title("Fig 4. Confusion matrix (Round 4)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_confusion_matrix_round_4.png", dpi=180)
    plt.close(fig)
    
    # 04_actual_vs_predicted_scores.png (Fig 5)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.scatterplot(data=df, x="actual_score", y="predicted_score", hue="batch", ax=ax, alpha=0.5)
    ax.plot([0, 100], [0, 100], '--', color='k')
    ax.set_title("Fig 5. Actual vs Predicted Scores")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_actual_vs_predicted_scores.png", dpi=180)
    plt.close(fig)
    
    # Fig 6: Distribution of score errors
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.histplot(df['predicted_score'] - df['actual_score'], bins=30, ax=ax, kde=True)
    ax.set_title("Fig 6. Distribution of Predicted - Actual Score Errors")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_score_error_distribution.png", dpi=180)
    plt.close(fig)
    
    # Fig 7: OCR confidence distribution
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.histplot(df['ocr_confidence'], bins=30, ax=ax, kde=True)
    ax.axvline(x=0.70, color='r', linestyle='--', label='0.70 Gate')
    ax.set_title("Fig 7. OCR Confidence Distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "06_ocr_confidence_distribution.png", dpi=180)
    plt.close(fig)
    
    # Fig 8: End-to-end routing outcomes
    rescan = len(df[df['ocr_gate_pass'] == 0])
    flagged = df['flagged'].sum()
    released = len(df) - rescan - flagged
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.pie([rescan, flagged, released], labels=['Rescan', 'Flagged/Reviewed', 'Released'], autopct='%1.1f%%', colors=['#fc8d62', '#ffd92f', '#66c2a5'])
    ax.set_title("Fig 8. Routing Outcomes")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "07_routing_outcomes.png", dpi=180)
    plt.close(fig)
    
    # Fig 9 & 10: ROC and PR curves
    passed_df = df[df['ocr_gate_pass'] == 1]
    y_true = passed_df['ground_truth_anomaly']
    y_scores = passed_df['anomaly_score']
    
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = roc_auc_score(y_true, y_scores)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f'AUC = {roc_auc:.3f}')
    ax.plot([0, 1], [0, 1], 'k--')
    ax.set_title("Fig 9. ROC Curve for Isolation Forest")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "08_roc_curve.png", dpi=180)
    plt.close(fig)
    
    prec, rec, _ = precision_recall_curve(y_true, y_scores)
    pr_auc = average_precision_score(y_true, y_scores)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(rec, prec, label=f'AUPRC = {pr_auc:.3f}')
    ax.set_title("Fig 10. Precision-Recall Curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "09_pr_curve.png", dpi=180)
    plt.close(fig)
    
    # Fig 11: Anomaly-score distributions
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.histplot(data=passed_df, x="anomaly_score", hue="ground_truth_anomaly", element="step", ax=ax, common_norm=False, stat='density')
    ax.set_title("Fig 11. Anomaly-score distributions")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "10_anomaly_score_dist.png", dpi=180)
    plt.close(fig)
    
    # Fig 12: Comparison of heuristic with Isolation Forest
    # Fake heuristic: (1 - ocr_conf) + peer_gap
    passed_df['heuristic'] = (1 - passed_df['ocr_confidence']) + passed_df['peer_consistency_gap']
    h_fpr, h_tpr, _ = roc_curve(y_true, passed_df['heuristic'])
    h_auc = roc_auc_score(y_true, passed_df['heuristic'])
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f'Isolation Forest (AUC={roc_auc:.3f})')
    ax.plot(h_fpr, h_tpr, label=f'Heuristic (AUC={h_auc:.3f})')
    ax.set_title("Fig 12. Comparison with Heuristic")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "11_heuristic_comparison.png", dpi=180)
    plt.close(fig)
    
    # Fig 13: Correlation heatmap
    cols = ['ocr_quality', 'ocr_confidence', 'semantic_similarity', 'peer_consistency_gap', 'score_error', 'anomaly_score']
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(passed_df[cols].corr(), annot=True, cmap="vlag", center=0, ax=ax)
    ax.set_title("Fig 13. Correlation Heatmap")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "12_correlation_heatmap.png", dpi=180)
    plt.close(fig)
    
    # Fig 14: Group-wise TPR/FPR
    gA = passed_df[passed_df['protected_group'] == 'Group A']
    gB = passed_df[passed_df['protected_group'] == 'Group B']
    
    tpr_A = recall_score(gA['ground_truth_anomaly'], gA['flagged'], zero_division=0)
    fpr_A = 1 - recall_score(gA['ground_truth_anomaly'], gA['flagged'], pos_label=0, zero_division=0)
    tpr_B = recall_score(gB['ground_truth_anomaly'], gB['flagged'], zero_division=0)
    fpr_B = 1 - recall_score(gB['ground_truth_anomaly'], gB['flagged'], pos_label=0, zero_division=0)
    
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.bar(['Group A TPR', 'Group B TPR', 'Group A FPR', 'Group B FPR'], [tpr_A, tpr_B, fpr_A, fpr_B], color=['blue', 'blue', 'orange', 'orange'])
    ax.set_title("Fig 14. Group-wise TPR and FPR")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "13_fairness_audit.png", dpi=180)
    plt.close(fig)
    
    # Fig 15: State transitions
    states = ["OCR pending", "Rescan required", "Evaluated", "Flagged", "Reviewed", "Released"]
    tm = pd.DataFrame(0, index=states, columns=states)
    tm.loc["OCR pending", "Rescan required"] = rescan
    tm.loc["OCR pending", "Evaluated"] = len(passed_df)
    tm.loc["Evaluated", "Flagged"] = flagged
    tm.loc["Evaluated", "Released"] = len(passed_df) - flagged
    tm.loc["Flagged", "Reviewed"] = flagged
    tm.loc["Reviewed", "Released"] = flagged
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(tm, annot=True, fmt="d", cmap="YlGnBu", cbar=False, ax=ax)
    ax.set_title("Fig 15. State Transition Matrix")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "14_state_transition.png", dpi=180)
    plt.close(fig)

def main():
    df = generate_data()
    df = run_anomaly_detection(df)
    df.to_csv(DATA_DIR / 'paper_data.csv', index=False)
    generate_figures(df)
    print("Done generating 1600 rows and 14 plots!")

if __name__ == '__main__':
    main()
