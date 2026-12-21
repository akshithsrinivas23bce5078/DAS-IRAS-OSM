import glob
import json
import os
from typing import Any

import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Saved precomputed artifact paths
STATS_PATH = os.path.join(BASE_DIR, "outputs_das_iras", "datasets", "statistics_summary.json")
DATASET_PATH = os.path.join(BASE_DIR, "outputs_das_iras", "datasets", "das_iras_dataset.csv")
LEDGER_PATH = os.path.join(BASE_DIR, "outputs_das_iras", "datasets", "das_iras_dataset_question_ledger.csv")
EVAL_SUMMARY_PATH = os.path.join(BASE_DIR, "outputs_das_iras", "datasets", "das_iras_dataset_evaluator_summary.csv")
CBSE_DATASET_PATH = os.path.join(BASE_DIR, "datasets", "cbse_2026_osm_dataset.csv")

TRAINING_DIRS = {
    "Run 01 — 5,000-Script CBSE 2026 Training Run (outputs_fast: 10,000 ratings, 1416.2s)": os.path.join(BASE_DIR, "outputs_fast"),
    "Run 02 — Controlled Seed Benchmark Run with Physical Gate (outputs_cbse: 2,846 ratings, 255.3s)": os.path.join(BASE_DIR, "outputs_cbse"),
}

CHARTS_32_DIR = os.path.join(BASE_DIR, "outputs_das_iras", "images")
GATE_ARCH_DIAGRAM_PATH = os.path.join(BASE_DIR, "research paper", "figures", "02_gate_architecture.png")
ARCH_DIAGRAM_PATH = os.path.join(BASE_DIR, "research paper", "architecture diagrams", "FDS project Folder Diagram.png")
SAMPLE_DATA_DIR = os.path.join(BASE_DIR, "sample", "data")
SAMPLE_FIG_DIR = os.path.join(BASE_DIR, "sample", "figures")

# =============================================================================
# ALL 15 SEQUENTIALLY NUMBERED SCENARIOS (01–12 Core Pytest + 13–15 Extended Gates)
# =============================================================================
SEQUENTIAL_SCENARIOS: list[dict[str, Any]] = [
    {
        "num": "01",
        "label": "Scenario 01 — Perfect Script (No Defects → RELEASED)",
        "suite": "Core Pytest #01",
        "defect": "None (all 9 gates valid)",
        "target_gate": "All G1–G9 PASS",
        "expected": "RELEASED",
        "params": dict(bc=True, bcc=0.95, mp=0, cp=0, po=False, sq=0.88, sm=False, uq=0, ms=0, te=False, qa=True, ai="CLEAR", hr="NOT_REQUIRED", rr=False, rs="NOT_REQUIRED"),
    },
    {
        "num": "02",
        "label": "Scenario 02 — Blurred / Faded Scan (Legibility 0.30 < 0.50 → QUARANTINED)",
        "suite": "Core Pytest #02",
        "defect": "scan_quality = 0.30 (< 0.50 threshold)",
        "target_gate": "G3: Scan Quality",
        "expected": "QUARANTINED",
        "params": dict(bc=True, bcc=0.92, mp=0, cp=0, po=False, sq=0.30, sm=False, uq=0, ms=0, te=False, qa=True, ai="CLEAR", hr="NOT_REQUIRED", rr=False, rs="NOT_REQUIRED"),
    },
    {
        "num": "03",
        "label": "Scenario 03 — Missing Booklet Page (Missing_Pages = 1 → QUARANTINED)",
        "suite": "Core Pytest #03",
        "defect": "missing_pages = 1",
        "target_gate": "G2: Pages",
        "expected": "QUARANTINED",
        "params": dict(bc=True, bcc=0.92, mp=1, cp=0, po=False, sq=0.85, sm=False, uq=0, ms=0, te=False, qa=True, ai="CLEAR", hr="NOT_REQUIRED", rr=False, rs="NOT_REQUIRED"),
    },
    {
        "num": "04",
        "label": "Scenario 04 — Edge-Cropped Booklet Page (Cropped_Pages = 1 → QUARANTINED)",
        "suite": "Core Pytest #04",
        "defect": "cropped_pages = 1",
        "target_gate": "G2: Pages",
        "expected": "QUARANTINED",
        "params": dict(bc=True, bcc=0.92, mp=0, cp=1, po=False, sq=0.85, sm=False, uq=0, ms=0, te=False, qa=True, ai="CLEAR", hr="NOT_REQUIRED", rr=False, rs="NOT_REQUIRED"),
    },
    {
        "num": "05",
        "label": "Scenario 05 — Unreadable Barcode (Valid = False, Conf = 0.42 → QUARANTINED)",
        "suite": "Core Pytest #05",
        "defect": "barcode_valid = False, confidence = 0.42 (≤ 0.60)",
        "target_gate": "G1: Barcode",
        "expected": "QUARANTINED",
        "params": dict(bc=False, bcc=0.42, mp=0, cp=0, po=False, sq=0.85, sm=False, uq=0, ms=0, te=False, qa=True, ai="CLEAR", hr="NOT_REQUIRED", rr=False, rs="NOT_REQUIRED"),
    },
    {
        "num": "06",
        "label": "Scenario 06 — Wrong Student Script Mapping (Mismatch = True → QUARANTINED)",
        "suite": "Core Pytest #06",
        "defect": "script_mismatch = True",
        "target_gate": "G4: Identity",
        "expected": "QUARANTINED",
        "params": dict(bc=True, bcc=0.92, mp=0, cp=0, po=False, sq=0.85, sm=True, uq=0, ms=0, te=False, qa=True, ai="CLEAR", hr="NOT_REQUIRED", rr=False, rs="NOT_REQUIRED"),
    },
    {
        "num": "07",
        "label": "Scenario 07 — Unchecked Answer by Evaluator (Unchecked_Q = 1 → QUARANTINED)",
        "suite": "Core Pytest #07",
        "defect": "unchecked_questions = 1",
        "target_gate": "G5: Evaluation",
        "expected": "QUARANTINED",
        "params": dict(bc=True, bcc=0.92, mp=0, cp=0, po=False, sq=0.85, sm=False, uq=1, ms=0, te=False, qa=True, ai="CLEAR", hr="NOT_REQUIRED", rr=False, rs="NOT_REQUIRED"),
    },
    {
        "num": "08",
        "label": "Scenario 08 — Arithmetic Totalling Error (Sum Mismatch → QUARANTINED)",
        "suite": "Core Pytest #08",
        "defect": "totalling_error = True",
        "target_gate": "G6: Totalling",
        "expected": "QUARANTINED",
        "params": dict(bc=True, bcc=0.92, mp=0, cp=0, po=False, sq=0.85, sm=False, uq=0, ms=0, te=True, qa=True, ai="CLEAR", hr="NOT_REQUIRED", rr=False, rs="NOT_REQUIRED"),
    },
    {
        "num": "09",
        "label": "Scenario 09 — Missed Granular Step Marking (Missed_Steps = 1 → QUARANTINED)",
        "suite": "Core Pytest #09",
        "defect": "missed_step_marking = 1",
        "target_gate": "G5: Evaluation",
        "expected": "QUARANTINED",
        "params": dict(bc=True, bcc=0.92, mp=0, cp=0, po=False, sq=0.85, sm=False, uq=0, ms=1, te=False, qa=True, ai="CLEAR", hr="NOT_REQUIRED", rr=False, rs="NOT_REQUIRED"),
    },
    {
        "num": "10",
        "label": "Scenario 10 — Critical AI Flag Pending Human Review (→ QUARANTINED)",
        "suite": "Core Pytest #10",
        "defect": "ai_status = CRITICAL, human_review = PENDING",
        "target_gate": "G8: AI Discrepancy",
        "expected": "QUARANTINED",
        "params": dict(bc=True, bcc=0.92, mp=0, cp=0, po=False, sq=0.85, sm=False, uq=0, ms=0, te=False, qa=True, ai="CRITICAL", hr="PENDING", rr=False, rs="NOT_REQUIRED"),
    },
    {
        "num": "11",
        "label": "Scenario 11 — Critical AI Flag Resolved by Human Review (→ RELEASED)",
        "suite": "Core Pytest #11",
        "defect": "ai_status = CRITICAL, human_review = COMPLETE",
        "target_gate": "G8 Resolved → All G1–G9 PASS",
        "expected": "RELEASED",
        "params": dict(bc=True, bcc=0.92, mp=0, cp=0, po=False, sq=0.85, sm=False, uq=0, ms=0, te=False, qa=True, ai="CRITICAL", hr="COMPLETE", rr=False, rs="NOT_REQUIRED"),
    },
    {
        "num": "12",
        "label": "Scenario 12 — Cascading Multiple Failures: Blur + Totalling (→ QUARANTINED)",
        "suite": "Core Pytest #12",
        "defect": "scan_quality = 0.20 + totalling_error = True",
        "target_gate": "G3: Scan Quality, G6: Totalling",
        "expected": "QUARANTINED",
        "params": dict(bc=True, bcc=0.92, mp=0, cp=0, po=False, sq=0.20, sm=False, uq=0, ms=0, te=True, qa=True, ai="CLEAR", hr="NOT_REQUIRED", rr=False, rs="NOT_REQUIRED"),
    },
    {
        "num": "13",
        "label": "Scenario 13 — Booklet Page-Order Sequence Error (→ QUARANTINED)",
        "suite": "Extended Gate G2",
        "defect": "page_order_error = True",
        "target_gate": "G2: Pages",
        "expected": "QUARANTINED",
        "params": dict(bc=True, bcc=0.92, mp=0, cp=0, po=True, sq=0.85, sm=False, uq=0, ms=0, te=False, qa=True, ai="CLEAR", hr="NOT_REQUIRED", rr=False, rs="NOT_REQUIRED"),
    },
    {
        "num": "14",
        "label": "Scenario 14 — Second-Level Human QA Moderation Failure (→ QUARANTINED)",
        "suite": "Extended Gate G7",
        "defect": "qa_pass = False",
        "target_gate": "G7: Human QA",
        "expected": "QUARANTINED",
        "params": dict(bc=True, bcc=0.92, mp=0, cp=0, po=False, sq=0.85, sm=False, uq=0, ms=0, te=False, qa=False, ai="CLEAR", hr="NOT_REQUIRED", rr=False, rs="NOT_REQUIRED"),
    },
    {
        "num": "15",
        "label": "Scenario 15 — Triggered Re-evaluation Still Pending Closure (→ QUARANTINED)",
        "suite": "Extended Gate G9",
        "defect": "reeval_required = True, reeval_status = PENDING",
        "target_gate": "G9: Recheck",
        "expected": "QUARANTINED",
        "params": dict(bc=True, bcc=0.92, mp=0, cp=0, po=False, sq=0.85, sm=False, uq=0, ms=0, te=False, qa=True, ai="CLEAR", hr="NOT_REQUIRED", rr=True, rs="PENDING"),
    },
]

# =============================================================================
# 14 SEQUENTIALLY NUMBERED KEY PLOTS FOR PATENT VIDEO EXPLANATION (Plot 01 – Plot 14)
# =============================================================================
PATENT_VIDEO_KEY_PLOTS: list[dict[str, Any]] = [
    {
        "num": "01",
        "title": "Plot 01 — End-to-End Repository & Pipeline Execution Flow",
        "slide_ref": "Patent Video Slide 5 (Project Architecture)",
        "images": [(ARCH_DIAGRAM_PATH, "DAS-IRAS End-to-End Repository & Data-Flow Architecture")],
        "talking_points": [
            "Shows how the seed dataset flows through `generate_cbse_dataset.py` and `das_iras_dataset.py` to create 5,000 simulated CBSE scripts.",
            "Feeds three verified modules: `model_pipeline.py` (6-stage ML fairness & conformal routing), `test_pipeline.py` (12 pytest scenarios), and `das_iras_analysis.py` (32 figures).",
        ],
    },
    {
        "num": "02",
        "title": "Plot 02 — Six Major OSM Issue Categories (Frequency & Share)",
        "slide_ref": "Patent Video Slide 2 (Problem Statement)",
        "images": [
            (os.path.join(CHARTS_32_DIR, "01_six_issue_frequency.png"), "Chart 01: Six Major OSM Issue Categories — Frequency"),
            (os.path.join(CHARTS_32_DIR, "02_six_issue_pie.png"), "Chart 02: Six Major OSM Issue Categories — Share (%)"),
        ],
        "talking_points": [
            "Quantifies the 6 real-world failure modes across 5,000 scripts: **Totalling Errors (500)**, **Missing/Cropped Pages (246)**, **Unchecked Answers (235)**, **Blurred/Faded Scans (153)**, **Portal/Payment Failures (103)**, and **Wrong Script Mappings (23)**.",
            "In conventional reactive OSM, these errors are discovered only after results are published and students pay for re-evaluation.",
        ],
    },
    {
        "num": "03",
        "title": "Plot 03 — Script Defect Severity Distribution",
        "slide_ref": "Patent Video Slide 2 / Slide 6 (Dataset Benchmark)",
        "images": [(os.path.join(CHARTS_32_DIR, "03_severity_pie.png"), "Chart 03: Script Defect Severity Breakdown")],
        "talking_points": [
            "Out of 5,000 scripts, **1,673 scripts (33.46%)** contain at least one defect across LOW, MEDIUM, HIGH, and CRITICAL severity levels.",
            "Demonstrates why automated pre-release gating is essential before board result publication.",
        ],
    },
    {
        "num": "04",
        "title": "Plot 04 — Gate 3 (Scan Quality): Scan DPI vs. Composite Legibility (0.50 Cutoff)",
        "slide_ref": "Patent Video Slide 4 & Slide 6 (Gate 3 & Dataset)",
        "images": [(os.path.join(CHARTS_32_DIR, "04_dpi_vs_legibility.png"), "Chart 04: Scan DPI vs. Legibility Score (Threshold = 0.50)")],
        "talking_points": [
            "Mean scan legibility across the benchmark is **0.8295**, but low-DPI or blurred scans drop below the **0.50 rescan threshold** (red dashed line).",
            "**Gate 3 (`G_Scan`)** intercepts every script below `0.50` for immediate rescanning before an evaluator marks an illegible image.",
        ],
    },
    {
        "num": "05",
        "title": "Plot 05 — Gate 1 (Barcode): Confidence Threshold (0.60) & Hardware Scanner Audit",
        "slide_ref": "Patent Video Slide 4 (Gate 1 Verification)",
        "images": [
            (os.path.join(CHARTS_32_DIR, "05_barcode_confidence_hist.png"), "Chart 05: Barcode Confidence Distribution (> 0.60 Threshold)"),
            (os.path.join(CHARTS_32_DIR, "06_barcode_fail_by_scanner.png"), "Chart 06: Barcode Failure Rate by Scanner Hardware ID"),
        ],
        "talking_points": [
            "**97.74%** of barcodes are valid; **Gate 1 (`G_Barcode`)** blocks any script with invalid status or confidence `≤ 0.60`.",
            "Hardware telemetry pinpoints degraded scanner units (`SCN-03`), enabling operational maintenance alongside script quarantine.",
        ],
    },
    {
        "num": "06",
        "title": "Plot 06 — Gate 2 (Pages): Missing, Cropped & Duplicate Booklet Pages",
        "slide_ref": "Patent Video Slide 4 (Gate 2 Verification)",
        "images": [
            (os.path.join(CHARTS_32_DIR, "07_page_defects.png"), "Chart 07: Booklet Page Defects Breakdown"),
            (os.path.join(CHARTS_32_DIR, "08_page_defects_by_batch.png"), "Chart 08: Page Defects Across Scanning Batches"),
        ],
        "talking_points": [
            "**Gate 2 (`G_Pages`)** verifies `Missing_Pages == 0`, `Cropped_Pages == 0`, and `Page_Order_Error == False`.",
            "Guarantees evaluators receive complete, properly ordered answer booklets.",
        ],
    },
    {
        "num": "07",
        "title": "Plot 07 — Evaluator Workload vs. Marking Error Rate (50 Evaluators)",
        "slide_ref": "Patent Video Slide 2 / Slide 6 (Human Marking Fatigue)",
        "images": [
            (os.path.join(CHARTS_32_DIR, "12_workload_vs_error.png"), "Chart 12: Evaluator Workload vs. Error Rate"),
            (os.path.join(CHARTS_32_DIR, "13_evaluator_set_heatmap.png"), "Chart 13: Evaluator Error Heatmap Across Question Sets"),
        ],
        "talking_points": [
            "Tracks all **50 evaluators** and shows a clear positive correlation between heavy script quotas and human marking mistakes.",
            "Justifies why automated post-marking gates (`G5`–`G8`) are needed even with trained human markers.",
        ],
    },
    {
        "num": "08",
        "title": "Plot 08 — Gate 5 (Evaluation): Unchecked Answers Heatmap & Step-Marking",
        "slide_ref": "Patent Video Slide 4 (Gate 5 Verification)",
        "images": [
            (os.path.join(CHARTS_32_DIR, "14_unchecked_heatmap.png"), "Chart 14: Unchecked Answers Heatmap by Question Number"),
            (os.path.join(CHARTS_32_DIR, "15_step_marking.png"), "Chart 15: Granular Step-Marking Distribution"),
        ],
        "talking_points": [
            "Shows higher omission rates on later questions due to evaluator fatigue (**235 scripts** with unchecked answers).",
            "**Gate 5 (`G_Eval`)** enforces `Unchecked_Questions == 0` and `Missed_Step_Marking == 0` using the 13,651-row question ledger.",
        ],
    },
    {
        "num": "09",
        "title": "Plot 09 — Gate 6 (Totalling): Arithmetic Discrepancy Distribution (−3 to +5 Marks)",
        "slide_ref": "Patent Video Slide 4 (Gate 6 Verification)",
        "images": [(os.path.join(CHARTS_32_DIR, "16_totalling_discrepancy.png"), "Chart 16: Evaluator Total vs. True Sum Discrepancy")],
        "talking_points": [
            "Arithmetic totalling errors affect **8.46% of scripts (500 scripts)**, ranging from **−3 to +5 marks**.",
            "**Gate 6 (`G_Total`)** cross-checks the evaluator's total against the system-calculated question sum, catching 100% of arithmetic mistakes.",
        ],
    },
    {
        "num": "10",
        "title": "Plot 10 — Multi-Feature Quality-Assurance Correlation Heatmap",
        "slide_ref": "Patent Video Slide 6 (Systemic Defect Coupling)",
        "images": [(os.path.join(CHARTS_32_DIR, "21_correlation_heatmap.png"), "Chart 21: Feature Correlation Heatmap")],
        "talking_points": [
            "Demonstrates how evaluator workload correlates with unchecked questions and totalling discrepancies, while scan quality drives OCR/AI flags.",
            "Validates the need for a multi-gate architecture rather than a single point check.",
        ],
    },
    {
        "num": "11",
        "title": "Plot 11 — Precomputed ML Training: Accuracy–Fairness Pareto Front (λ Sweep)",
        "slide_ref": "Patent Video Slide 7 (6-Stage ML Training Summary)",
        "images": [
            (os.path.join(BASE_DIR, "outputs_fast", "pareto_front.png"), "Saved Pareto Front — 5,000-Script CBSE Run (outputs_fast/pareto_front.png)"),
            (os.path.join(BASE_DIR, "outputs_cbse", "pareto_front.png"), "Saved Pareto Front — Controlled Seed Benchmark (outputs_cbse/pareto_front.png)"),
        ],
        "talking_points": [
            "From our completed 6-stage `model_pipeline.py` training (`10,000` ratings, MFRM severity `r = 0.984`): adversarial debiasing at **`λ* = 0.3`** cuts Equalized Odds Difference **`0.201 → 0.059`** while preserving **`0.762` latent QWK** (`0.777` on raw labels).",
            "Backed by **95.0% Split & Mondrian Conformal Coverage** (`n = 726`, target `90%`) for statistically calibrated human routing.",
        ],
    },
    {
        "num": "12",
        "title": "Plot 12 — Gate 8 (AI + HITL): AI-Flagged vs. Human-Confirmed & Resolution Time",
        "slide_ref": "Patent Video Slide 7 & Slide 9 (HITL Closure)",
        "images": [
            (os.path.join(CHARTS_32_DIR, "22_ai_vs_human.png"), "Chart 22: AI-Flagged vs. Human-Confirmed Discrepancies (1,294 / 1,294)"),
            (os.path.join(CHARTS_32_DIR, "20_resolution_time.png"), "Chart 20: Quarantined Script Resolution Time (Mean = 9.7 hrs)"),
        ],
        "talking_points": [
            "All **1,294 AI-flagged scripts** completed human auditor review (**0 left pending**).",
            "Across **722 quarantined scripts**, the average human audit resolution time is **9.7 hours** — well within pre-result publication windows.",
        ],
    },
    {
        "num": "13",
        "title": "Plot 13 — Core Patent Impact: Baseline vs. DAS-IRAS Escaped Defects (100% Detection, 0% Escape)",
        "slide_ref": "Patent Video Slide 9 (Experimental Results)",
        "images": [
            (os.path.join(CHARTS_32_DIR, "26_baseline_vs_proposed.png"), "Chart 26: Defects Escaping to Students — Baseline vs. DAS-IRAS"),
            (os.path.join(CHARTS_32_DIR, "27_defect_detection_rate.png"), "Chart 27: Pre-Release Detection Rate (100.0%) vs. Escape Rate (0.0%)"),
        ],
        "talking_points": [
            "In the ungated baseline, **445 defective scripts (8.9% escape rate)** reach students across all 6 defect categories.",
            "With DAS-IRAS, **all 1,673 defective scripts (100.0%)** are caught pre-release and **0 scripts (0.0%)** escape with defects.",
        ],
    },
    {
        "num": "14",
        "title": "Plot 14 — Student Re-evaluation Elimination (445 → 0) & Set-Level Release Readiness Dashboard",
        "slide_ref": "Patent Video Slide 9 & Slide 10 (Operational Readiness)",
        "images": [
            (os.path.join(CHARTS_32_DIR, "30_reeval_rate_comparison.png"), "Chart 30: Student Re-evaluation Rate (6.16% → 0.00%, 100% Reduction)"),
            (os.path.join(CHARTS_32_DIR, "32_set_readiness_dashboard.png"), "Chart 32: Set-Level Result Release Readiness Dashboard"),
        ],
        "talking_points": [
            "Simulated post-release student re-evaluation requests fall from **445 (6.16%) to 0 (0.00%)** — a **100% reduction**.",
            "The Set-Level Readiness Dashboard gives examination boards live tracking of every subject set against **80% Amber** and **95% Green** release thresholds.",
        ],
    },
]

# Human-readable titles for the 32 sequential charts in outputs_das_iras/images/
CHART_32_TITLES: dict[str, str] = {
    "01_six_issue_frequency.png": "Chart 01 — Six Major OSM Issue Categories (Frequency)",
    "02_six_issue_pie.png": "Chart 02 — Six Major OSM Issue Categories (Percentage Share)",
    "03_severity_pie.png": "Chart 03 — Script Defect Severity Distribution",
    "04_dpi_vs_legibility.png": "Chart 04 — Scan DPI vs. Composite Legibility Score",
    "05_barcode_confidence_hist.png": "Chart 05 — Barcode Confidence Score Histogram",
    "06_barcode_fail_by_scanner.png": "Chart 06 — Barcode Failure Rate by Scanner Hardware ID",
    "07_page_defects.png": "Chart 07 — Booklet Page Defects Breakdown",
    "08_page_defects_by_batch.png": "Chart 08 — Booklet Page Defects by Scanning Batch",
    "09_evaluator_workload.png": "Chart 09 — Evaluator Workload Distribution (50 Evaluators)",
    "10_assigned_vs_completed.png": "Chart 10 — Assigned vs. Completed Scripts per Evaluator",
    "11_completion_rate_hist.png": "Chart 11 — Evaluator Completion Rate Histogram",
    "12_workload_vs_error.png": "Chart 12 — Evaluator Workload vs. Marking Error Rate",
    "13_evaluator_set_heatmap.png": "Chart 13 — Evaluator Error Rate Heatmap by Question Set",
    "14_unchecked_heatmap.png": "Chart 14 — Unchecked Answers Heatmap by Question Number",
    "15_step_marking.png": "Chart 15 — Granular Step-Marking Score Distribution",
    "16_totalling_discrepancy.png": "Chart 16 — Arithmetic Totalling Discrepancy Distribution",
    "17_portal_load_vs_rt.png": "Chart 17 — Portal Concurrent Load vs. Response Time",
    "18_portal_load_vs_failure.png": "Chart 18 — Portal Concurrent Load vs. Failure Rate",
    "19_payment_failure.png": "Chart 19 — Re-evaluation Payment Failure Breakdown",
    "20_resolution_time.png": "Chart 20 — Quarantine Audit Resolution Time Distribution",
    "21_correlation_heatmap.png": "Chart 21 — Multi-Feature QA Correlation Heatmap",
    "22_ai_vs_human.png": "Chart 22 — AI-Detected vs. Human-Confirmed Discrepancies",
    "23_quarantine_resolution.png": "Chart 23 — Quarantined Script Resolution Status",
    "24_reeval_required.png": "Chart 24 — Scripts Requiring Re-evaluation After Audit",
    "25_pre_vs_post_defects.png": "Chart 25 — Pre-Release vs. Post-Release Defect Detection",
    "26_baseline_vs_proposed.png": "Chart 26 — Escaped Defects: Baseline vs. DAS-IRAS",
    "27_defect_detection_rate.png": "Chart 27 — Pre-Release Defect Detection vs. Escape Rate",
    "28_defect_escape_rate.png": "Chart 28 — Defect Escape Rate Comparison by Category",
    "29_release_eligibility.png": "Chart 29 — Overall Script Release Eligibility Breakdown",
    "30_reeval_rate_comparison.png": "Chart 30 — Student Re-evaluation Request Rate Comparison",
    "31_defects_prevented.png": "Chart 31 — Total Defects Prevented from Reaching Students",
    "32_set_readiness_dashboard.png": "Chart 32 — Set-Level Result Release Readiness Dashboard",
}

# Exact verified console outputs printed during project execution (static / deterministic)
PRINTED_MODEL_TRAINING_LOG = """PS C:\\Users\\Akshith Srinivas\\DAS-IRAS OSM> python model_pipeline.py --data datasets\\cbse_2026_osm_dataset.csv --out outputs_fast --fast
--- OSM Explainable Fairness-Aware Pipeline ---
[0/6] Physical Anomaly Gate (CBSE 2026 Issues) ...
   No physical anomaly columns found in dataset. Skipping.
[1/6] Many-Facet Rasch calibration ...
[2/6] Integrity gate calibration ...
[3/6] Adversarial-weight sweep (Pareto) ...
   raw_mean      λ=0    seed=42  QWK(latent)=0.773  EOD=0.104  SMDgap=0.001  leakAUC=0.974
   raw_mean      λ=0.3  seed=42  QWK(latent)=0.777  EOD=0.113  SMDgap=0.012  leakAUC=0.890
   raw_mean      λ=1    seed=42  QWK(latent)=0.776  EOD=0.068  SMDgap=0.057  leakAUC=0.864
   raw_mean      λ=3    seed=42  QWK(latent)=0.776  EOD=0.075  SMDgap=0.018  leakAUC=0.740
   fair_average  λ=0    seed=42  QWK(latent)=0.760  EOD=0.201  SMDgap=0.040  leakAUC=0.978
   fair_average  λ=0.3  seed=42  QWK(latent)=0.762  EOD=0.059  SMDgap=0.055  leakAUC=0.893
   fair_average  λ=1    seed=42  QWK(latent)=0.758  EOD=0.076  SMDgap=0.021  leakAUC=0.894
   fair_average  λ=3    seed=42  QWK(latent)=0.762  EOD=0.059  SMDgap=0.055  leakAUC=0.859
[4/6] Bootstrap confidence intervals ...
[5/6] Split-conformal calibration ...
[6/6] Rubric-aligned explanations ...
Running in MOCK mode to save memory. Transformer models are bypassed.
Initializing Isolation Forest...
Done in 1416.2 s. Outputs in outputs_fast"""

PRINTED_PYTEST_LOG = """PS C:\\Users\\Akshith Srinivas\\DAS-IRAS OSM> python -m pytest test_pipeline.py -v
============================= test session starts =============================
platform win32 -- Python 3.13.7, pytest-9.0.0, pluggy-1.6.0 -- C:\\Python313\\python.exe
cachedir: .pytest_cache
rootdir: C:\\Users\\Akshith Srinivas\\DAS-IRAS OSM
plugins: anyio-4.12.1, asyncio-1.4.0
collecting ... collected 12 items

test_pipeline.py::test_scenario_01_perfect_script PASSED                 [  8%]
test_pipeline.py::test_scenario_02_blurred_scan PASSED                   [ 16%]
test_pipeline.py::test_scenario_03_missing_page PASSED                   [ 25%]
test_pipeline.py::test_scenario_04_cropped_page PASSED                   [ 33%]
test_pipeline.py::test_scenario_05_barcode_failure PASSED                [ 41%]
test_pipeline.py::test_scenario_06_script_mismatch PASSED                [ 50%]
test_pipeline.py::test_scenario_07_unchecked_answer PASSED               [ 58%]
test_pipeline.py::test_scenario_08_totalling_error PASSED                [ 66%]
test_pipeline.py::test_scenario_09_missed_step_marking PASSED            [ 75%]
test_pipeline.py::test_scenario_10_ai_critical_flag PASSED               [ 83%]
test_pipeline.py::test_scenario_11_ai_flag_human_resolved PASSED         [ 91%]
test_pipeline.py::test_scenario_12_multiple_failures PASSED              [100%]

============================= 12 passed in 47.12s ============================="""

PRINTED_DATASET_LOG = """PS C:\\Users\\Akshith Srinivas\\DAS-IRAS OSM> python outputs_das_iras\\scripts\\das_iras_dataset.py --n 5000 --seed 42
Generating 5000 synthetic answer-script records ...
  → outputs_das_iras\\datasets\\das_iras_dataset.csv  (5000 rows × 76 cols)
  → outputs_das_iras\\datasets\\das_iras_dataset_evaluator_summary.csv  (50 evaluators)
  → outputs_das_iras\\datasets\\das_iras_dataset_question_ledger.csv  (13651 question-level rows)

── Dataset Summary ──
  Total scripts:        5000
  Release-eligible:     1750 (35.0%)
  Quarantined:          722
  Reeval required:      1120
  Baseline reeval reqs: 445
  Proposed reeval reqs: 0
  Simulated reduction:  100.0%

DISCLAIMER: This dataset is synthetic. It does not represent official CBSE statistics.

PS C:\\Users\\Akshith Srinivas\\DAS-IRAS OSM> python generate_cbse_dataset.py
Generated datasets/cbse_2026_osm_dataset.csv with complete DAS-IRAS architecture fields."""

PRINTED_ANALYSIS_LOG = """PS C:\\Users\\Akshith Srinivas\\DAS-IRAS OSM> python outputs_das_iras\\scripts\\das_iras_analysis.py --data outputs_das_iras\\datasets\\das_iras_dataset.csv --out outputs_das_iras\\images
════════════════════════════════════════════════════════════
DAS-IRAS Analysis & Visualization Engine
════════════════════════════════════════════════════════════
Loaded 5000 scripts from outputs_das_iras\\datasets\\das_iras_dataset.csv

Generating visualizations ...
  ✓ 01_six_issue_frequency.png          ✓ 17_portal_load_vs_rt.png
  ✓ 02_six_issue_pie.png                ✓ 18_portal_load_vs_failure.png
  ✓ 03_severity_pie.png                 ✓ 19_payment_failure.png
  ✓ 04_dpi_vs_legibility.png            ✓ 20_resolution_time.png
  ✓ 05_barcode_confidence_hist.png      ✓ 21_correlation_heatmap.png
  ✓ 06_barcode_fail_by_scanner.png      ✓ 22_ai_vs_human.png
  ✓ 07_page_defects.png                 ✓ 23_quarantine_resolution.png
  ✓ 08_page_defects_by_batch.png        ✓ 24_reeval_required.png
  ✓ 09_evaluator_workload.png           ✓ 25_pre_vs_post_defects.png
  ✓ 10_assigned_vs_completed.png        ✓ 26_baseline_vs_proposed.png
  ✓ 11_completion_rate_hist.png         ✓ 27_defect_detection_rate.png
  ✓ 12_workload_vs_error.png            ✓ 28_defect_escape_rate.png
  ✓ 13_evaluator_set_heatmap.png        ✓ 29_release_eligibility.png
  ✓ 14_unchecked_heatmap.png            ✓ 30_reeval_rate_comparison.png
  ✓ 15_step_marking.png                 ✓ 31_defects_prevented.png
  ✓ 16_totalling_discrepancy.png        ✓ 32_set_readiness_dashboard.png
  ✓ statistics_summary.json

════════════════════════════════════════════════════════════
KEY METRICS
════════════════════════════════════════════════════════════
  total_scripts                            = 5000
  release_eligible                         = 1750
  release_eligible_pct                     = 35.0
  total_defective                          = 1673
  defect_rate_pct                          = 33.46
  defects_caught_pre_release               = 1673
  defect_detection_rate_pct                = 100.0
  defect_escape_rate_pct                   = 0.0
  quarantined                              = 722
  reeval_required                          = 1120
  reeval_completed                         = 850
  baseline_reeval_requests                 = 445
  proposed_reeval_requests                 = 0
  reeval_reduction_pct                     = 100.0
  avg_resolution_time_hr                   = 9.7
  scan_quality_mean                        = 0.8295
  barcode_valid_pct                        = 97.74
  totalling_error_pct                      = 8.46
  payment_failure_pct                      = 3.66

  All 32 visualizations saved to outputs_das_iras/images/"""


st.set_page_config(
    page_title="DAS-IRAS | Pre-Release OSM Assurance Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def load_json(path: str) -> Any:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


@st.cache_data
def load_csv(path: str, nrows: int | None = None) -> pd.DataFrame:
    if os.path.exists(path):
        return pd.read_csv(path, nrows=nrows)
    return pd.DataFrame()


def evaluate_nine_gates(p: dict[str, Any]) -> tuple[bool, list[tuple[str, bool]]]:
    g1 = bool(p["bc"]) and (float(p["bcc"]) > 0.60)
    g2 = (int(p["mp"]) == 0) and (int(p["cp"]) == 0) and (not bool(p["po"]))
    g3 = float(p["sq"]) >= 0.50
    g4 = not bool(p["sm"])
    g5 = (int(p["uq"]) == 0) and (int(p["ms"]) == 0)
    g6 = not bool(p["te"])
    g7 = bool(p["qa"])
    g8 = (p["ai"] == "CLEAR") or (p["hr"] == "COMPLETE")
    g9 = (not bool(p["rr"])) or (p["rs"] == "COMPLETE")
    gates = [
        ("G1: Barcode", g1),
        ("G2: Pages", g2),
        ("G3: Scan Quality", g3),
        ("G4: Identity", g4),
        ("G5: Evaluation", g5),
        ("G6: Totalling", g6),
        ("G7: Human QA", g7),
        ("G8: AI Discrepancy", g8),
        ("G9: Recheck", g9),
    ]
    return all(ok for _, ok in gates), gates


def apply_scenario_to_state(idx: int) -> None:
    p = SEQUENTIAL_SCENARIOS[idx]["params"]
    st.session_state["sim_bc"] = bool(p["bc"])
    st.session_state["sim_bcc"] = float(p["bcc"])
    st.session_state["sim_mp"] = int(p["mp"])
    st.session_state["sim_cp"] = int(p["cp"])
    st.session_state["sim_po"] = bool(p["po"])
    st.session_state["sim_sq"] = float(p["sq"])
    st.session_state["sim_sm"] = bool(p["sm"])
    st.session_state["sim_uq"] = int(p["uq"])
    st.session_state["sim_ms"] = int(p["ms"])
    st.session_state["sim_te"] = bool(p["te"])
    st.session_state["sim_qa"] = bool(p["qa"])
    st.session_state["sim_ai"] = str(p["ai"])
    st.session_state["sim_hr"] = str(p["hr"])
    st.session_state["sim_rr"] = bool(p["rr"])
    st.session_state["sim_rs"] = str(p["rs"])
    st.session_state["sim_loaded_idx"] = idx


# =============================================================================
# SIDEBAR NAVIGATION
# =============================================================================
st.sidebar.title("🛡️ DAS-IRAS-OSM")
st.sidebar.caption("Digital Answer Script Integrity, Rechecking and Assurance System")
st.sidebar.markdown("**\"Verify before release, not after complaint.\"**")
st.sidebar.divider()

page = st.sidebar.radio(
    "Dashboard Sections",
    [
        "1. Overview & 9-Gate Architecture",
        "2. Model Training Summaries & Outputs",
        "3. Printed Execution & Test Logs",
        "4. 9-Gate Simulator (Scenarios 01–15)",
        "5. Important Plots & 32-Chart Archive",
        "6. Dataset & Question Ledger",
        "7. Real-World Applications & Future Scope",
    ],
)

st.sidebar.divider()
st.sidebar.markdown(
    "**Team — VIT Chennai**\n"
    "- `23BCE1044` — **Advaith R**\n"
    "- `23BCE5078` — **Akshith Srinivas**\n\n"
    "*Mode: Static Precomputed Results (Deterministic)*"
)


# =============================================================================
# 1. OVERVIEW & 9-GATE ARCHITECTURE
# =============================================================================
if page == "1. Overview & 9-Gate Architecture":
    st.title("DAS-IRAS: Digital Answer Script Integrity, Rechecking and Assurance System")
    st.markdown(
        "A **9-Gate Pre-Release Quality-Assurance Architecture** for On-Screen Marking (OSM) "
        "that quarantines defective answer scripts *before* results are released to students."
    )

    stats = load_json(STATS_PATH)
    if stats:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Simulated Scripts", f"{stats.get('total_scripts', 5000):,}", "1,673 defective (33.46%)")
        c2.metric("Pre-Release Detection Rate", f"{stats.get('defect_detection_rate_pct', 100.0):.1f}%", "1,673 / 1,673 caught")
        c3.metric("Defect Escape Rate", f"{stats.get('defect_escape_rate_pct', 0.0):.1f}%", "-8.9% vs Baseline")
        c4.metric(
            "Student Re-evaluation Requests",
            f"{stats.get('proposed_reeval_requests', 0)}",
            f"-{stats.get('baseline_reeval_requests', 445)} (-100% vs Baseline)",
        )

        c5, c6, c7, c8 = st.columns(4)
        c5.metric("Release-Eligible (Immediate)", f"{stats.get('release_eligible', 1750):,}", f"{stats.get('release_eligible_pct', 35.0):.1f}%")
        c6.metric("Quarantined Scripts", f"{stats.get('quarantined', 722):,}", f"Avg {stats.get('avg_resolution_time_hr', 9.7)} hrs resolution")
        c7.metric("Valid Barcodes / Mean Scan", f"{stats.get('barcode_valid_pct', 97.74)}%", f"Legibility {stats.get('scan_quality_mean', 0.8295):.4f}")
        c8.metric("Totalling / Payment Errors", f"{stats.get('totalling_error_pct', 8.46)}%", f"Portal/Payment {stats.get('payment_failure_pct', 3.66)}%")

    st.subheader("Formal Release-Eligibility Criterion (Boolean Product of 9 Gates)")
    st.latex(
        r"\text{Release\_Eligible} = G_1(\text{Barcode}) \land G_2(\text{Pages}) \land G_3(\text{Scan}) "
        r"\land G_4(\text{Identity}) \land G_5(\text{Eval}) \land G_6(\text{Total}) "
        r"\land G_7(\text{QA}) \land G_8(\text{AI}) \land G_9(\text{Recheck})"
    )

    gates_info = [
        ("G1: Barcode Gate", "Barcode == VALID and Confidence > 0.60"),
        ("G2: Pages Gate", "Missing_Pages == 0, Cropped_Pages == 0, Page_Order_Error == False"),
        ("G3: Scan Quality Gate", "Composite Legibility Score >= 0.50"),
        ("G4: Identity Gate", "Script_Mismatch == False (Student ID verified)"),
        ("G5: Evaluation Gate", "Unchecked_Questions == 0 and Missed_Step_Marking == 0"),
        ("G6: Totalling Gate", "Evaluator_Total == System_Calculated_Sum"),
        ("G7: QA Gate", "Second-level Human QA == PASS"),
        ("G8: AI Discrepancy Gate", "AI_Status == CLEAR or Human_Review == COMPLETE"),
        ("G9: Recheck Gate", "Triggered Re-evaluation == COMPLETE"),
    ]
    cols = st.columns(3)
    for idx, (title, rule) in enumerate(gates_info):
        with cols[idx % 3]:
            st.info(f"**{title}**\n\n`{rule}`")

    if os.path.exists(GATE_ARCH_DIAGRAM_PATH) or os.path.exists(ARCH_DIAGRAM_PATH):
        st.subheader("System & 9-Gate Release Architecture")
        arch_c1, arch_c2 = st.columns(2)
        with arch_c1:
            if os.path.exists(GATE_ARCH_DIAGRAM_PATH):
                st.image(GATE_ARCH_DIAGRAM_PATH, caption="9-Gate Pre-Release Control Loop (02_gate_architecture.png)", width="stretch")
        with arch_c2:
            if os.path.exists(ARCH_DIAGRAM_PATH):
                st.image(ARCH_DIAGRAM_PATH, caption="End-to-End Repository & Data-Flow Diagram", width="stretch")


# =============================================================================
# 2. MODEL TRAINING SUMMARIES & ALL SAVED OUTPUTS (PRECOMPUTED ONLY)
# =============================================================================
elif page == "2. Model Training Summaries & Outputs":
    st.title("Precomputed Model Training Summaries & Saved Artifacts")
    st.info(
        "**Deterministic Archive Mode:** To avoid non-deterministic runtime variation during live demonstrations, "
        "this dashboard loads **only the saved summaries and artifact tables from completed `model_pipeline.py` training runs**."
    )

    run_label = st.selectbox("Select Saved Completed Training Run", list(TRAINING_DIRS.keys()), index=0)
    run_dir = TRAINING_DIRS[run_label]
    summary = load_json(os.path.join(run_dir, "results_summary.json"))

    if not summary:
        st.error(f"Saved summary not found in `{run_dir}`.")
    else:
        mfrm = summary.get("mfrm", {})
        integ = summary.get("integrity", {})
        boot = summary.get("bootstrap", {})
        conf = summary.get("conformal", {})
        cfg = summary.get("config", {})
        traits = summary.get("trait_mixture_weights", {})

        k1, k2, k3, k4, k5, k6 = st.columns(6)
        k1.metric("Simulated Ratings", f"{mfrm.get('n_ratings', 0):,}", f"Runtime {summary.get('runtime_seconds', 0):.1f}s")
        k2.metric("Rater Severity r", f"{mfrm.get('rater_severity_recovery_r', 0):.3f}", "Phase 1 MFRM")
        k3.metric("Item Difficulty r", f"{mfrm.get('item_difficulty_recovery_r', 0):.3f}", f"Theta r = {mfrm.get('theta_recovery_r_fair_average', 0):.3f}")
        k4.metric("Operating λ*", f"{summary.get('operating_lambda', 0)}", f"QWK = {boot.get('qwk_vs_latent', {}).get('qwk', 0):.3f}")
        k5.metric("Marginal Coverage", f"{conf.get('marginal', {}).get('coverage', 0)*100:.1f}%", f"Target {(1 - conf.get('alpha', 0.1))*100:.0f}%")
        k6.metric("Mondrian Coverage", f"{conf.get('mondrian_by_group', {}).get('coverage', 0)*100:.1f}%", f"n = {conf.get('marginal', {}).get('n', 0)} test")

        t_overview, t_mfrm, t_pareto, t_conf, t_explain, t_sample = st.tabs(
            [
                "01. Stage Summary & Weights",
                "02. Phase 1: MFRM Tables (6 CSVs)",
                "03. Phase 2–3: Integrity & Pareto Sweep",
                "04. Phase 4–5: Bootstrap & Conformal",
                "05. Phase 6: Rubric Explanations",
                "06. Sample 4-Round Benchmark",
            ]
        )

        with t_overview:
            col_l, col_r = st.columns(2)
            with col_l:
                st.subheader("Training Configuration & Runtime")
                cfg_rows = [
                    {"Parameter": "Ordinal Score Categories (K)", "Value": str(cfg.get("K", 6))},
                    {"Parameter": "Random Seed", "Value": str(cfg.get("seed", 42))},
                    {"Parameter": "Lexical Proxy Strength", "Value": str(cfg.get("proxy_strength", 0.7))},
                    {"Parameter": "Conformal Miscoverage (α)", "Value": str(cfg.get("alpha", 0.1))},
                    {"Parameter": "Fast Sweep Mode", "Value": str(cfg.get("fast", True))},
                    {"Parameter": "Selected Operating λ*", "Value": str(summary.get("operating_lambda", ""))},
                    {"Parameter": "Total Training Runtime (s)", "Value": f"{summary.get('runtime_seconds', 0):.1f} s"},
                ]
                st.dataframe(pd.DataFrame(cfg_rows), width="stretch", hide_index=True)

                if "physical_anomaly_gate" in summary:
                    st.subheader("Phase 0: Physical Anomaly Gate Summary")
                    pg = summary["physical_anomaly_gate"]
                    pg_df = pd.DataFrame([{"Metric": k, "Flagged Count": v} for k, v in pg.items()])
                    st.dataframe(pg_df, width="stretch", hide_index=True)

            with col_r:
                st.subheader("Learned Rubric Trait Mixture Weights")
                if traits:
                    tr_df = pd.DataFrame(
                        [{"Rubric Trait": k, "Mixture Weight": round(float(v), 4)} for k, v in traits.items()]
                    )
                    st.dataframe(tr_df, width="stretch", hide_index=True)

                st.subheader("Flagged Biased Rater × Group Interactions")
                bias_rows = []
                for cell, est in mfrm.get("estimated_bias_terms_lenience_logit", {}).items():
                    rater_id = cell.split("|")[0]
                    sim_sev = mfrm.get("simulated_biased_raters", {}).get(rater_id, "—")
                    bias_rows.append(
                        {
                            "Flagged Cell": cell,
                            "Simulated Severity Bias": sim_sev,
                            "Estimated Lenience Logit": round(float(est), 4),
                        }
                    )
                if bias_rows:
                    st.dataframe(pd.DataFrame(bias_rows), width="stretch", hide_index=True)

                lbl_bias = mfrm.get("mean_label_bias_vs_latent_groupB_minus_A", {})
                if lbl_bias:
                    st.caption(
                        f"Mean Label Bias (Group B − Group A vs. Latent): "
                        f"`raw_mean = {lbl_bias.get('raw_mean', 0):.4f}` → "
                        f"`fair_average = {lbl_bias.get('fair_average', 0):+.4f}`"
                    )

            with st.expander("View Complete Saved `results_summary.json`"):
                st.json(summary)

        with t_mfrm:
            st.subheader("Saved Many-Facet Rasch Model (MFRM) Output Tables")
            mfrm_files = {
                "Table 01 — Rater Severity & Fit (`mfrm_rater_severity.csv`)": "mfrm_rater_severity.csv",
                "Table 02 — Item Difficulty (`mfrm_item_difficulty.csv`)": "mfrm_item_difficulty.csv",
                "Table 03 — Rater × Group Bias Audit (`mfrm_rater_group_bias.csv`)": "mfrm_rater_group_bias.csv",
                "Table 04 — Rater × Batch Drift Audit (`mfrm_rater_batch_drift.csv`)": "mfrm_rater_batch_drift.csv",
                "Table 05 — Examinee Fair-Average Scores (`mfrm_fair_average_scores.csv`)": "mfrm_fair_average_scores.csv",
                "Table 06 — Simulated Rater Panel Ratings (`mfrm_simulated_ratings.csv`)": "mfrm_simulated_ratings.csv",
            }
            sel_mfrm = st.selectbox("Select Saved MFRM Output CSV (01–06)", list(mfrm_files.keys()))
            mfrm_df = load_csv(os.path.join(run_dir, mfrm_files[sel_mfrm]), nrows=1000)
            st.caption(f"Displaying `{mfrm_files[sel_mfrm]}` from `{os.path.basename(run_dir)}/` (up to 1,000 rows).")
            st.dataframe(mfrm_df, width="stretch")

        with t_pareto:
            c_int1, c_int2, c_int3, c_int4 = st.columns(4)
            c_int1.metric("Integrity Backend", str(integ.get("backend", "ngram")).upper())
            c_int2.metric("Target False-Positive Rate", f"{integ.get('target_fpr', 0.01)*100:.1f}%")
            c_int3.metric("Calibrated Threshold", f"{integ.get('threshold', 0):.4f}")
            c_int4.metric("Human Text Flag Rate (Test)", f"{integ.get('test_flag_rate_on_human_text', 0)*100:.2f}%")

            p_col1, p_col2 = st.columns([1.05, 1.25])
            pareto_img = os.path.join(run_dir, "pareto_front.png")
            with p_col1:
                st.subheader("Accuracy–Fairness Pareto Front")
                if os.path.exists(pareto_img):
                    st.image(pareto_img, caption=f"Saved Pareto Front ({os.path.basename(run_dir)}/pareto_front.png)", width="stretch")

            with p_col2:
                st.subheader("Key Ablation Configurations (`results_summary.json`)")
                ablation = summary.get("ablation", {})
                if ablation:
                    ab_df = pd.DataFrame.from_dict(ablation, orient="index").reset_index(names="Configuration")
                    st.dataframe(ab_df, width="stretch", hide_index=True)

            st.subheader("Complete Adversarial Weight Sweep (`pareto_sweep.csv` & `pareto_sweep_runs.csv`)")
            sw_col1, sw_col2 = st.columns(2)
            with sw_col1:
                st.markdown("**Aggregated Sweep (`pareto_sweep.csv`)**")
                st.dataframe(load_csv(os.path.join(run_dir, "pareto_sweep.csv")), width="stretch")
            with sw_col2:
                st.markdown("**Per-Seed Runs (`pareto_sweep_runs.csv`)**")
                st.dataframe(load_csv(os.path.join(run_dir, "pareto_sweep_runs.csv")), width="stretch")

        with t_conf:
            st.subheader("Phase 4: Bootstrap 95% Confidence Intervals (500 Resamples)")
            b1, b2, b3, b4 = st.columns(4)
            ql = boot.get("qwk_vs_latent", {})
            qf = boot.get("qwk_vs_fair_average", {})
            ga = boot.get("qwk_vs_latent_by_group", {}).get("Group A", {})
            gb = boot.get("qwk_vs_latent_by_group", {}).get("Group B", {})
            b1.metric("QWK vs. Latent", f"{ql.get('qwk', 0):.3f}", f"95% CI [{ql.get('ci_low', 0):.3f}, {ql.get('ci_high', 0):.3f}]")
            b2.metric("QWK vs. Fair Average", f"{qf.get('qwk', 0):.3f}", f"95% CI [{qf.get('ci_low', 0):.3f}, {qf.get('ci_high', 0):.3f}]")
            b3.metric("Group A QWK (Latent)", f"{ga.get('qwk', 0):.3f}", f"n = {ga.get('n', 0)} [{ga.get('ci_low', 0):.3f}, {ga.get('ci_high', 0):.3f}]")
            b4.metric("Group B QWK (Latent)", f"{gb.get('qwk', 0):.3f}", f"n = {gb.get('n', 0)} [{gb.get('ci_low', 0):.3f}, {gb.get('ci_high', 0):.3f}]")

            st.subheader("Phase 5: Split & Mondrian Conformal Prediction Calibration")
            marg = conf.get("marginal", {})
            mond = conf.get("mondrian_by_group", {})
            conf_rows = [
                {
                    "Calibration Scheme": "Marginal Split Conformal",
                    "Test N": marg.get("n", 0),
                    "q_hat": round(float(marg.get("qhat", 0)), 4),
                    "Empirical Coverage": f"{marg.get('coverage', 0)*100:.2f}%",
                    "Mean Set Size": round(float(marg.get("mean_set_size", 0)), 3),
                    "Group A Coverage": f"{marg.get('by_group', {}).get('Group A', {}).get('coverage', 0)*100:.2f}%",
                    "Group B Coverage": f"{marg.get('by_group', {}).get('Group B', {}).get('coverage', 0)*100:.2f}%",
                },
                {
                    "Calibration Scheme": "Mondrian (Group-Conditional) Conformal",
                    "Test N": mond.get("n", 0),
                    "q_hat": round(float(mond.get("qhat", 0)), 4),
                    "Empirical Coverage": f"{mond.get('coverage', 0)*100:.2f}%",
                    "Mean Set Size": round(float(mond.get("mean_set_size", 0)), 3),
                    "Group A Coverage": f"{mond.get('by_group', {}).get('Group A', {}).get('coverage', 0)*100:.2f}%",
                    "Group B Coverage": f"{mond.get('by_group', {}).get('Group B', {}).get('coverage', 0)*100:.2f}%",
                },
            ]
            st.dataframe(pd.DataFrame(conf_rows), width="stretch", hide_index=True)

            st.subheader("Saved Test-Set Conformal Routing Decisions (`conformal_routing_test.csv`)")
            routing_df = load_csv(os.path.join(run_dir, "conformal_routing_test.csv"))
            st.dataframe(routing_df, width="stretch")

        with t_explain:
            st.subheader("Saved Rubric-Aligned Attention Explanations (`rubric_explanations.json`)")
            explanations = load_json(os.path.join(run_dir, "rubric_explanations.json"))
            if not explanations:
                st.warning("No saved rubric explanations found.")
            else:
                sample_ids = [
                    f"Sample {i+1:02d} — {item.get('sample_id')}  |  Fair={item.get('fair_class')}  Pred={item.get('predicted_class')}  (E[y]={item.get('expected_score')})"
                    for i, item in enumerate(explanations)
                ]
                chosen_idx = st.selectbox("Select Saved Test Script Explanation", range(len(sample_ids)), format_func=lambda i: sample_ids[i])
                rec = explanations[chosen_idx]

                st.markdown(f"**Response Text (`{rec.get('sample_id')}`):**")
                st.info(rec.get("text", ""))

                e1, e2, e3, e4 = st.columns(4)
                e1.metric("MFRM Fair Class", str(rec.get("fair_class")))
                e2.metric("Predicted Class", str(rec.get("predicted_class")))
                e3.metric("Expected Score", f"{rec.get('expected_score', 0):.3f}")
                e4.metric("Synthetic Text Flag", "CLEAR" if not rec.get("integrity", {}).get("is_synthetic") else "FLAGGED")

                trait_dict = rec.get("explanation", {}).get("traits", {})
                if trait_dict:
                    t_cols = st.columns(len(trait_dict))
                    for idx, (tname, tinfo) in enumerate(trait_dict.items()):
                        with t_cols[idx]:
                            st.markdown(f"**`{tname}`**")
                            st.caption(
                                f"Weight: `{tinfo.get('mixture_weight')}`  |  "
                                f"Expected Trait Score: `{tinfo.get('expected_score')}`"
                            )
                            for sp in tinfo.get("evidence_spans", []):
                                st.code(f"\"{sp.get('text')}\"  (attn={sp.get('attention_mass')})", language="text")

        with t_sample:
            st.subheader("4-Round Evaluation & Routing Demonstration Outputs (`sample/`)")
            rounds_df = load_csv(os.path.join(SAMPLE_DATA_DIR, "metrics_by_round.csv"))
            stm_df = load_csv(os.path.join(SAMPLE_DATA_DIR, "state_transition_matrix.csv"))
            pva_df = load_csv(os.path.join(SAMPLE_DATA_DIR, "predicted_vs_actual_results.csv"))

            if not rounds_df.empty:
                st.markdown("**Metrics by Testing Round (`sample/data/metrics_by_round.csv`)**")
                st.dataframe(rounds_df, width="stretch", hide_index=True)
            if not stm_df.empty:
                st.markdown("**Script Routing State Transition Matrix (`sample/data/state_transition_matrix.csv`)**")
                st.dataframe(stm_df, width="stretch")
            if not pva_df.empty:
                st.markdown("**Predicted vs. Actual Scores & Anomaly Signals (`sample/data/predicted_vs_actual_results.csv`)**")
                st.dataframe(pva_df.head(100), width="stretch")

            sample_figs = sorted(glob.glob(os.path.join(SAMPLE_FIG_DIR, "*.png")))
            if sample_figs:
                s_labels = [f"Diagnostic {i+1:02d} — {os.path.basename(f)}" for i, f in enumerate(sample_figs)]
                sel_sidx = st.selectbox("View Saved Sample Diagnostic Plot (`sample/figures/`)", range(len(sample_figs)), format_func=lambda i: s_labels[i])
                st.image(sample_figs[sel_sidx], caption=s_labels[sel_sidx], width="stretch")


# =============================================================================
# 3. PRINTED EXECUTION & TEST LOGS (STATIC / PRE-RECORDED TERMINAL OUTPUTS)
# =============================================================================
elif page == "3. Printed Execution & Test Logs":
    st.title("Verified Execution Logs & Printed Console Outputs")
    st.markdown(
        "Exact console outputs captured from our verified end-to-end runs across all four core pipelines "
        "(displayed statically for instant, reliable review during the patent presentation)."
    )

    s1, s2, s3, s4 = st.columns(4)
    s1.success("**Gate Test Suite (`pytest`)**\n\nScenarios 01–12 PASSED (47.12s)")
    s2.success("**Model Pipeline (`--fast`)**\n\nStages [0/6]–[6/6] Exit 0 (1416.2s)")
    s3.success("**Dataset Generators**\n\n5,000 Scripts × 76 Cols + 13,651 Ledger Rows")
    s4.success("**Analysis Engine**\n\nCharts 01–32 + 19 Summary Metrics")

    log_tab1, log_tab2, log_tab3, log_tab4 = st.tabs(
        [
            "01. ML Pipeline Training Log ([0/6]–[6/6])",
            "02. Gate Verification Suite (Scenarios 01–12)",
            "03. Dataset Generator Logs (5,000 Scripts)",
            "04. Analysis Engine & 19 Key Metrics Log",
        ]
    )

    with log_tab1:
        st.subheader("Completed `model_pipeline.py` Training Output")
        st.code(PRINTED_MODEL_TRAINING_LOG, language="text")

    with log_tab2:
        st.subheader("Completed `pytest test_pipeline.py -v` Output (Scenarios 01–12)")
        st.code(PRINTED_PYTEST_LOG, language="text")
        core_12_rows = [
            {
                "Scenario #": f"Scenario {sc['num']}",
                "Test Case": sc["label"].split(" — ", 1)[1].split(" (")[0],
                "Injected Defect": sc["defect"],
                "Triggered Gate(s)": sc["target_gate"],
                "Expected Outcome": sc["expected"],
                "Pytest Status": "PASSED",
            }
            for sc in SEQUENTIAL_SCENARIOS[:12]
        ]
        st.dataframe(pd.DataFrame(core_12_rows), width="stretch", hide_index=True)

    with log_tab3:
        st.subheader("Completed `das_iras_dataset.py` & `generate_cbse_dataset.py` Output")
        st.code(PRINTED_DATASET_LOG, language="text")

    with log_tab4:
        st.subheader("Completed `das_iras_analysis.py` Output")
        st.code(PRINTED_ANALYSIS_LOG, language="text")


# =============================================================================
# 4. DETERMINISTIC 9-GATE QUARANTINE SIMULATOR (ALL SCENARIOS 01–15 IN SEQUENCE)
# =============================================================================
elif page == "4. 9-Gate Simulator (Scenarios 01–15)":
    st.title("Interactive 9-Gate Pre-Release Quarantine Simulator (Scenarios 01–15)")
    st.markdown(
        "Complete sequential scenario suite covering **all 12 official `pytest` / research-paper test scenarios (`01–12`)** "
        "plus **3 extended gate coverage scenarios (`13–15`)** so every single gate (`G1–G9`) can be demonstrated in sequence."
    )

    if "sim_scenario_idx" not in st.session_state:
        st.session_state["sim_scenario_idx"] = 0
        apply_scenario_to_state(0)

    nav_prev, nav_sel, nav_next = st.columns([1.2, 5.6, 1.2])
    with nav_prev:
        st.write("")
        if st.button("◀ Prev Scenario", width="stretch"):
            new_idx = (st.session_state["sim_scenario_idx"] - 1) % len(SEQUENTIAL_SCENARIOS)
            st.session_state["sim_scenario_idx"] = new_idx
            apply_scenario_to_state(new_idx)
            st.rerun()

    with nav_next:
        st.write("")
        if st.button("Next Scenario ▶", width="stretch"):
            new_idx = (st.session_state["sim_scenario_idx"] + 1) % len(SEQUENTIAL_SCENARIOS)
            st.session_state["sim_scenario_idx"] = new_idx
            apply_scenario_to_state(new_idx)
            st.rerun()

    with nav_sel:
        scenario_labels = [sc["label"] for sc in SEQUENTIAL_SCENARIOS]
        chosen_idx = st.selectbox(
            "Select Sequential Verification Scenario (01 through 15)",
            range(len(scenario_labels)),
            index=st.session_state["sim_scenario_idx"],
            format_func=lambda i: scenario_labels[i],
        )
        if chosen_idx != st.session_state.get("sim_loaded_idx"):
            st.session_state["sim_scenario_idx"] = chosen_idx
            apply_scenario_to_state(chosen_idx)
            st.rerun()

    active_sc = SEQUENTIAL_SCENARIOS[st.session_state["sim_scenario_idx"]]
    st.caption(
        f"**Active Preset:** `{active_sc['suite']}`  |  **Injected Condition:** `{active_sc['defect']}`  |  "
        f"**Target Gate(s):** `{active_sc['target_gate']}`  |  **Expected Outcome:** `{active_sc['expected']}`"
    )

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.markdown("**Physical & Identity Gates (G1–G4)**")
        barcode_valid = st.checkbox("Barcode Valid (G1)", key="sim_bc")
        barcode_conf = st.slider("Barcode Confidence (G1)", 0.0, 1.0, step=0.01, key="sim_bcc")
        missing_pages = st.number_input("Missing Pages (G2)", 0, 10, key="sim_mp")
        cropped_pages = st.number_input("Cropped Pages (G2)", 0, 10, key="sim_cp")
        page_order_err = st.checkbox("Page Order Error (G2)", key="sim_po")
        scan_quality = st.slider("Scan Legibility Score (G3)", 0.0, 1.0, step=0.01, key="sim_sq")
        script_mismatch = st.checkbox("Student Script Mismatch (G4)", key="sim_sm")

    with col_b:
        st.markdown("**Evaluation & QA Gates (G5–G7)**")
        unchecked_q = st.number_input("Unchecked Questions (G5)", 0, 10, key="sim_uq")
        missed_step = st.number_input("Missed Step Marking (G5)", 0, 10, key="sim_ms")
        totalling_err = st.checkbox("Totalling Error (G6)", key="sim_te")
        qa_pass = st.checkbox("Second-Level Human QA Pass (G7)", key="sim_qa")

    with col_c:
        st.markdown("**AI & Recheck Gates (G8–G9)**")
        ai_opts = ["CLEAR", "FLAGGED", "CRITICAL"]
        hr_opts = ["NOT_REQUIRED", "PENDING", "COMPLETE"]
        ai_status = st.selectbox("AI Discrepancy Status (G8)", ai_opts, key="sim_ai")
        human_review = st.selectbox("Human Review Status (G8)", hr_opts, key="sim_hr")
        reeval_req = st.checkbox("Re-evaluation Required (G9)", key="sim_rr")
        reeval_status = st.selectbox("Re-evaluation Status (G9)", hr_opts, key="sim_rs")

    live_params = dict(
        bc=barcode_valid,
        bcc=barcode_conf,
        mp=missing_pages,
        cp=cropped_pages,
        po=page_order_err,
        sq=scan_quality,
        sm=script_mismatch,
        uq=unchecked_q,
        ms=missed_step,
        te=totalling_err,
        qa=qa_pass,
        ai=ai_status,
        hr=human_review,
        rr=reeval_req,
        rs=reeval_status,
    )
    release_eligible, gate_results = evaluate_nine_gates(live_params)

    st.divider()
    if release_eligible:
        st.success("### ✅ RESULT: RELEASE ELIGIBLE (`RELEASED`) — All 9 Gates Passed")
    else:
        failed = [name for name, ok in gate_results if not ok]
        st.error(f"### 🛑 RESULT: QUARANTINED (`HOLD FOR HUMAN AUDIT`) — Failed Gates: {', '.join(failed)}")

    g_cols = st.columns(9)
    for idx, (gname, ok) in enumerate(gate_results):
        with g_cols[idx]:
            if ok:
                st.success(f"**{gname}**\n\nPASS")
            else:
                st.error(f"**{gname}**\n\nFAIL")

    st.subheader("Complete Sequential Scenario Verification Matrix (Scenarios 01–15)")
    matrix_rows = []
    for sc in SEQUENTIAL_SCENARIOS:
        rel, g_list = evaluate_nine_gates(sc["params"])
        failed_g = [gn.split(":")[0] for gn, ok in g_list if not ok]
        computed = "RELEASED" if rel else "QUARANTINED"
        matrix_rows.append(
            {
                "Seq #": sc["num"],
                "Suite": sc["suite"],
                "Scenario Description": sc["label"].split(" — ", 1)[1],
                "Injected Defect": sc["defect"],
                "Failed Gate(s)": "None (All 9 Pass)" if not failed_g else ", ".join(failed_g),
                "Expected": sc["expected"],
                "Simulator Output": computed,
                "Match": "✓ VERIFIED" if computed == sc["expected"] else "✗ MISMATCH",
            }
        )
    st.dataframe(pd.DataFrame(matrix_rows), width="stretch", hide_index=True)


# =============================================================================
# 5. IMPORTANT PLOTS WALKTHROUGH & COMPLETE 32-CHART ARCHIVE
# =============================================================================
elif page == "5. Important Plots & 32-Chart Archive":
    st.title("Important Plots & Complete 32-Chart Archive")
    st.markdown(
        "Curated, sequentially numbered **Important Plots (`Plot 01 – Plot 14`)** "
        "plus the complete unbroken **`Chart 01 – Chart 32`** analytical archive."
    )

    p_tab0, p_tab1, p_tab2, p_tab3 = st.tabs(
        [
            "00. Technical Advantage Highlights",
            "01. Important Plots (Plot 01 – Plot 14)",
            "02. Complete 32-Chart Archive (Chart 01 – Chart 32)",
            "03. Side-by-Side Figure Comparison",
        ]
    )

    with p_tab0:
        st.subheader("Strongest Evidence Proving DAS-IRAS Technical Advantage")
        h_c1, h_c2 = st.columns(2)
        with h_c1:
            if os.path.exists(GATE_ARCH_DIAGRAM_PATH):
                st.image(GATE_ARCH_DIAGRAM_PATH, caption="9-Gate Boolean-Product Pre-Release Control Loop", width="stretch")
            p26 = os.path.join(CHARTS_32_DIR, "26_baseline_vs_proposed.png")
            if os.path.exists(p26):
                st.image(p26, caption="Baseline (445 Escaped) vs. DAS-IRAS (0 Escaped)", width="stretch")
            p_par = os.path.join(BASE_DIR, "outputs_fast", "pareto_front.png")
            if os.path.exists(p_par):
                st.image(p_par, caption="Accuracy–Fairness Pareto Front (λ*=0.3: EOD 0.201 → 0.059, QWK=0.762)", width="stretch")
        with h_c2:
            p27 = os.path.join(CHARTS_32_DIR, "27_defect_detection_rate.png")
            if os.path.exists(p27):
                st.image(p27, caption="100.0% Pre-Release Detection Rate vs. 0.0% Escape Rate", width="stretch")
            p30 = os.path.join(CHARTS_32_DIR, "30_reeval_rate_comparison.png")
            if os.path.exists(p30):
                st.image(p30, caption="Student Re-evaluation Requests: 6.16% (445) → 0.00% (0)", width="stretch")
            p22 = os.path.join(CHARTS_32_DIR, "22_ai_vs_human.png")
            if os.path.exists(p22):
                st.image(p22, caption="100% HITL Audit Closure: 1,294 / 1,294 AI-Flagged Scripts Confirmed", width="stretch")

    with p_tab1:
        view_style = st.radio(
            "Presentation Layout",
            ["Step-by-Step Guided Walkthrough (Prev / Next)", "Full Storyboard Scroll View (All 14 Key Plots)"],
            horizontal=True,
        )

        if view_style == "Step-by-Step Guided Walkthrough (Prev / Next)":
            if "key_plot_idx" not in st.session_state:
                st.session_state["key_plot_idx"] = 0

            kp_prev, kp_sel, kp_next = st.columns([1.2, 5.6, 1.2])
            with kp_prev:
                st.write("")
                if st.button("◀ Prev Plot", width="stretch"):
                    st.session_state["key_plot_idx"] = (st.session_state["key_plot_idx"] - 1) % len(PATENT_VIDEO_KEY_PLOTS)
                    st.rerun()
            with kp_next:
                st.write("")
                if st.button("Next Plot ▶", width="stretch"):
                    st.session_state["key_plot_idx"] = (st.session_state["key_plot_idx"] + 1) % len(PATENT_VIDEO_KEY_PLOTS)
                    st.rerun()
            with kp_sel:
                kp_titles = [kp["title"] for kp in PATENT_VIDEO_KEY_PLOTS]
                sel_kp = st.selectbox(
                    "Select Sequential Important Plot (01 through 14)",
                    range(len(kp_titles)),
                    index=st.session_state["key_plot_idx"],
                    format_func=lambda i: kp_titles[i],
                )
                if sel_kp != st.session_state["key_plot_idx"]:
                    st.session_state["key_plot_idx"] = sel_kp
                    st.rerun()

            kp = PATENT_VIDEO_KEY_PLOTS[st.session_state["key_plot_idx"]]
            st.subheader(kp["title"])

            valid_imgs = [(p, cap) for p, cap in kp["images"] if os.path.exists(p)]
            if len(valid_imgs) == 1:
                st.image(valid_imgs[0][0], caption=valid_imgs[0][1], width="stretch")
            elif len(valid_imgs) >= 2:
                ic1, ic2 = st.columns(2)
                with ic1:
                    st.image(valid_imgs[0][0], caption=valid_imgs[0][1], width="stretch")
                with ic2:
                    st.image(valid_imgs[1][0], caption=valid_imgs[1][1], width="stretch")
        else:
            for kp in PATENT_VIDEO_KEY_PLOTS:
                st.subheader(kp["title"])
                valid_imgs = [(p, cap) for p, cap in kp["images"] if os.path.exists(p)]
                if len(valid_imgs) == 1:
                    st.image(valid_imgs[0][0], caption=valid_imgs[0][1], width="stretch")
                elif len(valid_imgs) >= 2:
                    ic1, ic2 = st.columns(2)
                    with ic1:
                        st.image(valid_imgs[0][0], caption=valid_imgs[0][1], width="stretch")
                    with ic2:
                        st.image(valid_imgs[1][0], caption=valid_imgs[1][1], width="stretch")
                st.divider()

    with p_tab2:
        imgs_32 = sorted(glob.glob(os.path.join(CHARTS_32_DIR, "*.png")))
        if not imgs_32:
            st.warning("No charts found in `outputs_das_iras/images/`.")
        else:
            fnames_32 = [os.path.basename(p) for p in imgs_32]
            labels_32 = [CHART_32_TITLES.get(fn, f"Chart {i+1:02d} — {fn}") for i, fn in enumerate(fnames_32)]
            default_32 = fnames_32.index("26_baseline_vs_proposed.png") if "26_baseline_vs_proposed.png" in fnames_32 else 0
            sel_32 = st.selectbox(
                "Select Any Analytical Chart (Sequentially Numbered 01–32)",
                range(len(fnames_32)),
                index=default_32,
                format_func=lambda i: labels_32[i],
            )
            st.image(imgs_32[sel_32], caption=f"{labels_32[sel_32]}  ({fnames_32[sel_32]})", width="stretch")

    with p_tab3:
        imgs_32 = sorted(glob.glob(os.path.join(CHARTS_32_DIR, "*.png")))
        if imgs_32:
            fnames_32 = [os.path.basename(p) for p in imgs_32]
            labels_32 = [CHART_32_TITLES.get(fn, f"Chart {i+1:02d} — {fn}") for i, fn in enumerate(fnames_32)]
            c1, c2 = st.columns(2)
            i1 = fnames_32.index("26_baseline_vs_proposed.png") if "26_baseline_vs_proposed.png" in fnames_32 else 0
            i2 = fnames_32.index("30_reeval_rate_comparison.png") if "30_reeval_rate_comparison.png" in fnames_32 else min(1, len(fnames_32) - 1)
            with c1:
                s1 = st.selectbox("Left Chart (01–32)", range(len(fnames_32)), index=i1, format_func=lambda i: labels_32[i])
                st.image(imgs_32[s1], caption=labels_32[s1], width="stretch")
            with c2:
                s2 = st.selectbox("Right Chart (01–32)", range(len(fnames_32)), index=i2, format_func=lambda i: labels_32[i])
                st.image(imgs_32[s2], caption=labels_32[s2], width="stretch")


# =============================================================================
# 6. DATASET, QUESTION LEDGER & EVALUATOR SUMMARY EXPLORER
# =============================================================================
elif page == "6. Dataset & Question Ledger":
    st.title("5,000-Script Benchmark, Question Ledger & Evaluator Telemetry")

    d_tab1, d_tab2, d_tab3, d_tab4 = st.tabs(
        [
            "01. DAS-IRAS 5,000 Scripts (76 Cols)",
            "02. Question-Level Audit Ledger (13,651 Rows)",
            "03. Evaluator Summary (50 Evaluators)",
            "04. CBSE 2026 Mapped Dataset",
        ]
    )

    with d_tab1:
        df = load_csv(DATASET_PATH)
        if df.empty:
            st.warning("`das_iras_dataset.csv` not found.")
        else:
            f1, f2, f3 = st.columns(3)
            subjects = ["All"] + sorted(df["Subject"].dropna().unique().tolist()) if "Subject" in df.columns else ["All"]
            sel_subj = f1.selectbox("Filter by Subject", subjects)
            statuses = ["All"] + sorted(df["Final_Status"].dropna().unique().tolist()) if "Final_Status" in df.columns else ["All"]
            sel_status = f2.selectbox("Filter by Final Status", statuses)
            max_rows = f3.slider("Rows to display", 10, 500, 50, 10)

            view = df
            if sel_subj != "All":
                view = view[view["Subject"] == sel_subj]
            if sel_status != "All":
                view = view[view["Final_Status"] == sel_status]

            st.caption(f"Showing {min(max_rows, len(view))} of {len(view):,} scripts ({len(df.columns)} columns).")
            st.dataframe(view.head(max_rows), width="stretch")

    with d_tab2:
        ledger = load_csv(LEDGER_PATH, nrows=2000)
        st.caption("Showing first 500 rows from `das_iras_dataset_question_ledger.csv` (13,651 total question-level records).")
        st.dataframe(ledger.head(500), width="stretch")

    with d_tab3:
        ev_df = load_csv(EVAL_SUMMARY_PATH)
        st.caption("Evaluator workload, completion rate, and error telemetry across all 50 evaluators.")
        st.dataframe(ev_df, width="stretch")

    with d_tab4:
        cbse_df = load_csv(CBSE_DATASET_PATH, nrows=500)
        st.caption("Showing first 200 rows from `datasets/cbse_2026_osm_dataset.csv` (5,000 scripts).")
        st.dataframe(cbse_df.head(200), width="stretch")


# =============================================================================
# 7. REAL-WORLD APPLICATIONS & FUTURE SCOPE
# =============================================================================
elif page == "7. Real-World Applications & Future Scope":
    st.title("Real-World Applications & Future Scope")
    st.markdown(
        "Operational deployment domains for the **DAS-IRAS 9-Gate Pre-Release Control Loop** "
        "and the engineering roadmap from synthetic benchmark validation to nationwide production rollout."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Target Deployment Scale", "National & State OSM", "CBSE, ICSE, Universities")
    m2.metric("Pre-Release Safety Guarantee", "0.0% Defect Escape", "Boolean 9-Gate Closure")
    m3.metric("Mean Audit Turnaround", "9.7 Hours", "722 Quarantined Scripts")
    m4.metric("Post-Release Re-eval Drop", "100.0% Reduction", "445 → 0 Student Requests")

    st.divider()

    # -------------------------------------------------------------------------
    # SECTION 1: REAL-WORLD APPLICATIONS (01 - 06)
    # -------------------------------------------------------------------------
    st.subheader("1. Real-World Applications & Deployment Domains (01 – 06)")
    applications = [
        (
            "Application 01 — National & State School Examination Boards (CBSE / ICSE / State Boards)",
            "Acts as a mandatory pre-publication quality-assurance layer for Class X and Class XII On-Screen Marking "
            "(such as CBSE's 2026 OSM rollout), catching missing pages, blurred scans, wrong student mappings, "
            "unchecked answers, and arithmetic totalling errors before results are declared.",
        ),
        (
            "Application 02 — University Controller of Examinations (COE) & Autonomous Colleges",
            "Integrates with university digital evaluation portals to enforce question-ledger completeness (Gate 5), "
            "automated sum verification (Gate 6), and second-level moderation sign-off (Gate 7) across multi-campus "
            "end-semester answer booklets.",
        ),
        (
            "Application 03 — Competitive, Civil Service & Professional Licensure Examinations",
            "Provides statistically calibrated Split/Mondrian Conformal human routing (95.0% coverage) and MFRM "
            "rater-severity/group-bias correction (r = 0.984) for high-stakes descriptive examinations (UPSC, State PSCs, "
            "medical, legal, and chartered accountancy boards).",
        ),
        (
            "Application 04 — Scanning Center Hardware & Digitization Vendor Auditing",
            "Uses Gate 1 (Barcode > 0.60) and Gate 3 (Legibility ≥ 0.50) telemetry to automatically isolate degraded "
            "scanner hardware (e.g., SCN-03 failure spikes) and low-DPI batches, triggering immediate hardware "
            "recalibration and targeted page rescanning.",
        ),
        (
            "Application 05 — Evaluator Workload Governance & Fatigue Management",
            "Monitors live evaluator completion rates and workload-vs-error correlations across marking panels to enforce "
            "daily script caps, dynamically rebalance script queues, and curb fatigue-induced omissions on trailing questions.",
        ),
        (
            "Application 06 — Phased Result-Release Command Center for Examination Administrators",
            "Powers set-by-set release governance (80% Amber / 95% Green readiness thresholds), allowing boards to clear "
            "verified subject sets on schedule while holding back only quarantined scripts for rapid Human-in-the-Loop closure.",
        ),
    ]

    app_cols = st.columns(2)
    for idx, (title, desc) in enumerate(applications):
        with app_cols[idx % 2]:
            st.info(f"**{title}**\n\n{desc}")

    st.markdown("**Per-Gate Pre-Release Interception Telemetry (5,000-Script Benchmark — Research Paper Appendix A)**")
    gate_pass_df = pd.DataFrame(
        [
            {"Gate": "G1 — Barcode Gate", "Pass Count": "4,887 / 5,000", "Pass Rate (%)": 97.74, "Operational Role": "Blocks unreadable barcodes & flags faulty scanner IDs"},
            {"Gate": "G2 — Pages Gate", "Pass Count": "4,250 / 5,000", "Pass Rate (%)": 85.00, "Operational Role": "Intercepts missing, edge-cropped, or misordered booklet pages"},
            {"Gate": "G3 — Scan Quality Gate", "Pass Count": "4,850 / 5,000", "Pass Rate (%)": 97.00, "Operational Role": "Routes blurred/faded scans (< 0.50 legibility) for rescan"},
            {"Gate": "G4 — Identity Gate", "Pass Count": "4,847 / 5,000", "Pass Rate (%)": 96.94, "Operational Role": "Prevents cross-candidate script mapping mismatches"},
            {"Gate": "G5 — Evaluation Gate", "Pass Count": "3,900 / 5,000", "Pass Rate (%)": 78.00, "Operational Role": "Catches unchecked questions & missed granular step marks"},
            {"Gate": "G6 — Totalling Gate", "Pass Count": "4,577 / 5,000", "Pass Rate (%)": 91.54, "Operational Role": "Eliminates −3 to +5 mark manual arithmetic discrepancies"},
            {"Gate": "G7 — Human QA Gate", "Pass Count": "3,333 / 5,000", "Pass Rate (%)": 66.67, "Operational Role": "Enforces second-level moderation & rubric compliance"},
            {"Gate": "G8 — AI Discrepancy Gate", "Pass Count": "4,200 / 5,000", "Pass Rate (%)": 84.00, "Operational Role": "Escalates ML/Isolation Forest anomalies to HITL audit"},
            {"Gate": "G9 — Recheck Gate", "Pass Count": "4,400 / 5,000", "Pass Rate (%)": 88.00, "Operational Role": "Verifies completion of all triggered re-evaluations"},
            {"Gate": "All 9 Gates (Immediate Release)", "Pass Count": "1,750 / 5,000", "Pass Rate (%)": 35.00, "Operational Role": "Cleared immediately; remaining scripts resolved via HITL prior to release"},
        ]
    )
    st.dataframe(gate_pass_df, width="stretch", hide_index=True)

    st.divider()

    # -------------------------------------------------------------------------
    # SECTION 2: FUTURE SCOPE & PRODUCTION ROADMAP (01 - 06)
    # -------------------------------------------------------------------------
    st.subheader("2. Future Scope & Production Engineering Roadmap (01 – 06)")
    future_scope = [
        (
            "Future Scope 01 — Pilot Validation on Real Anonymised Board Scripts",
            "Validate DAS-IRAS on multi-subject anonymised handwritten scripts from partner examination boards "
            "with expert-annotated defect ground truth to measure real-world precision, recall, and audit turnaround.",
        ),
        (
            "Future Scope 02 — End-to-End Multilingual HTR & Vision-Language Rubric Scoring",
            "Deploy GPU-accelerated TrOCR / DTrOCR and fine-tuned DeBERTa-v3 / multimodal vision-language models "
            "capable of reading regional Indian scripts, mathematical derivations, chemical equations, and diagrams.",
        ),
        (
            "Future Scope 03 — Multi-Auditor Consensus & Imperfect-Reviewer Reliability Modelling",
            "Extend Human-in-the-Loop Gates G7 and G8 with blind dual-auditor consensus, inter-rater agreement tracking, "
            "and automated escalation to senior chief examiners when human auditors disagree.",
        ),
        (
            "Future Scope 04 — Million-Script Distributed Microservice Scaling & Latency SLA",
            "Architect asynchronous queue-based microservices (Kafka / Celery + GPU inference pools) and benchmark "
            "per-script gate latency to process 10M+ board booklets within tight national result timelines.",
        ),
        (
            "Future Scope 05 — Online Rater-Drift & Adaptive Mondrian Conformal Recalibration",
            "Continuously update MFRM rater-drift parameters and group-conditional Mondrian conformal thresholds (q_hat) "
            "in streaming fashion across live marking days while preserving finite-sample coverage guarantees.",
        ),
        (
            "Future Scope 06 — Tamper-Evident Cryptographic Audit Ledger & Plug-in OSM APIs",
            "Record every gate check, question-ledger mark update, and HITL resolution in an immutable hash-chained "
            "audit log with standardized REST/webhook connectors for existing board OSM platforms.",
        ),
    ]

    fs_cols = st.columns(2)
    for idx, (title, desc) in enumerate(future_scope):
        with fs_cols[idx % 2]:
            st.success(f"**{title}**\n\n{desc}")

    st.markdown("**Current Study Limitations Mapped to Future Engineering Milestones (Research Paper Section 8)**")
    roadmap_df = pd.DataFrame(
        [
            {"Current Benchmark Scope": "Synthetic 5,000-script benchmark", "Operational Implication": "100% catch rate reflects deterministic gate logic", "Future Engineering Milestone": "Multi-board pilot on real anonymised scripts with human QA labels"},
            {"Current Benchmark Scope": "Simulated OCR / HTR confidence signals", "Operational Implication": "Handwriting noise modelled statistically", "Future Engineering Milestone": "Live TrOCR / DTrOCR inference on 150–600 DPI physical scans"},
            {"Current Benchmark Scope": "Proxy semantic features in fast mode", "Operational Implication": "Bypasses heavy transformer weights on CPU", "Future Engineering Milestone": "Full DeBERTa-v3 rubric fine-tuning with GPU batch inference"},
            {"Current Benchmark Scope": "Single infallible human auditor model", "Operational Implication": "Assumes HITL review resolves every flag accurately", "Future Engineering Milestone": "Multi-auditor consensus protocol & inter-auditor kappa tracking"},
            {"Current Benchmark Scope": "Static Isolation Forest hyperparameter set", "Operational Implication": "Sensitivity depends on fixed contamination prior", "Future Engineering Milestone": "Adaptive threshold tuning on held-out expert-labelled QA failures"},
            {"Current Benchmark Scope": "Offline batch execution benchmark", "Operational Implication": "End-to-end throughput at 10M+ scale not yet timed", "Future Engineering Milestone": "Distributed streaming pipeline with sub-second gate SLA"},
        ]
    )
    st.dataframe(roadmap_df, width="stretch", hide_index=True)
