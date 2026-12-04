"""
DAS-IRAS Dataset Generator
===========================
Generates a comprehensive synthetic answer-script dataset for the
Digital Answer Script Integrity, Rechecking and Assurance System.

DISCLAIMER: This dataset is synthetic and is intended for methodological
experimentation, visualization and system evaluation.  It does NOT represent
official CBSE examination statistics.
"""
from __future__ import annotations
import argparse, hashlib, os, uuid
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

# ── Constants ───────────────────────────────────────────────────────────
SUBJECTS = ["Physics", "Chemistry", "Mathematics", "Biology",
            "Computer Science", "Economics", "History", "English"]
SETS = ["A", "B", "C", "D"]
SESSIONS = ["Morning", "Afternoon"]
SCANNERS = [f"SCN-{i:02d}" for i in range(1, 9)]
EVALUATORS = [f"EVL-{i:03d}" for i in range(1, 51)]
BATCHES = [f"BATCH-{i:02d}" for i in range(1, 21)]
CENTRES = [f"CENTRE-{i:03d}" for i in range(1, 31)]
QUESTIONS_PER_PAPER = 15          # simplified model
SUB_QUESTIONS = 3                  # avg sub-parts per question
MAX_MARKS_PER_Q = 5
PAGES_PER_BOOKLET = 24

RNG_SEED = 42


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _generate_barcode_id(booklet_id: str, page_num: int) -> str:
    """Deterministic barcode derived from booklet + page."""
    return _sha256(f"{booklet_id}-P{page_num:02d}")


# ═══════════════════════════════════════════════════════════════════════
# 1.  Script-level dataset
# ═══════════════════════════════════════════════════════════════════════
def generate_scripts(n: int = 5000, seed: int = RNG_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    records: List[dict] = []

    for i in range(n):
        booklet_id = f"BK-{2026}{i+1:06d}"
        script_id  = f"SCR-{i+1:06d}"
        anon_id    = f"ANON-{uuid.uuid5(uuid.NAMESPACE_DNS, booklet_id).hex[:12].upper()}"
        reg_no     = f"REG-{rng.integers(100000, 999999)}"
        subject    = rng.choice(SUBJECTS)
        set_id     = rng.choice(SETS)
        session    = rng.choice(SESSIONS)
        scanner_id = rng.choice(SCANNERS)
        batch_id   = rng.choice(BATCHES)
        centre     = rng.choice(CENTRES)
        evaluator  = rng.choice(EVALUATORS)

        # ── scanner / scan quality ──────────────────────────────────
        scan_dpi = int(rng.choice([200, 300, 300, 300, 300, 600]))
        base_quality = rng.normal(0.82, 0.12)

        # Inject scanner-correlated defects (SCN-03 is a bad scanner)
        if scanner_id == "SCN-03":
            base_quality -= rng.uniform(0.10, 0.30)

        blur_score    = float(np.clip(rng.normal(0.80, 0.15) + (0 if scan_dpi >= 300 else -0.15), 0, 1))
        contrast      = float(np.clip(rng.normal(0.85, 0.10), 0, 1))
        ocr_conf      = float(np.clip(rng.normal(0.88, 0.10), 0, 1))
        edge_density  = float(np.clip(rng.normal(0.75, 0.12), 0, 1))
        noise_score   = float(np.clip(1.0 - rng.exponential(0.08), 0, 1))

        # Composite legibility score  L = 0.25B + 0.20C + 0.25O + 0.15E + 0.15N
        legibility = 0.25*blur_score + 0.20*contrast + 0.25*ocr_conf + 0.15*edge_density + 0.15*noise_score

        # ── barcode ─────────────────────────────────────────────────
        barcode_conf = float(np.clip(rng.normal(0.94, 0.06), 0, 1))
        barcode_readable = barcode_conf > 0.60
        barcode_mismatch = bool(rng.random() < 0.015)   # 1.5 %
        barcode_duplicate = bool(rng.random() < 0.005)

        if not barcode_readable:
            barcode_status = "UNREADABLE"
        elif barcode_duplicate:
            barcode_status = "DUPLICATE"
        elif barcode_mismatch:
            barcode_status = "MISMATCH"
        elif barcode_conf < 0.75:
            barcode_status = "LOW_CONFIDENCE"
        else:
            barcode_status = "VALID"

        # ── pages ───────────────────────────────────────────────────
        expected_pages = PAGES_PER_BOOKLET
        missing_pages  = int(rng.choice([0]*90 + [1]*6 + [2]*3 + [3]*1))
        cropped_pages  = int(rng.choice([0]*93 + [1]*5 + [2]*2))
        duplicate_pages = int(rng.choice([0]*97 + [1]*3))
        page_order_err = bool(rng.random() < 0.02)
        received_pages = expected_pages - missing_pages + duplicate_pages
        script_mismatch = bool(rng.random() < 0.008)

        # ── evaluator workload (will be aggregated later) ───────────
        eval_time_min = float(np.clip(rng.normal(18, 6), 5, 60))

        # ── question-level evaluation ───────────────────────────────
        n_attempted = rng.integers(QUESTIONS_PER_PAPER - 3, QUESTIONS_PER_PAPER + 1)
        unchecked_q = int(rng.choice([0]*88 + [1]*7 + [2]*3 + [3]*2))
        missed_step = int(rng.choice([0]*85 + [1]*8 + [2]*4 + [3]*3))

        true_marks = []
        for q in range(n_attempted):
            for sq in range(rng.integers(1, SUB_QUESTIONS + 1)):
                true_marks.append(rng.integers(0, MAX_MARKS_PER_Q + 1))
        system_total = int(sum(true_marks))

        # Evaluator total may differ
        totalling_error_amt = 0
        if rng.random() < 0.08:
            totalling_error_amt = int(rng.choice([-3, -2, -1, 1, 2, 3, 4, 5]))
        evaluator_total = system_total + totalling_error_amt
        totalling_error = totalling_error_amt != 0

        marks_above_max = bool(rng.random() < 0.01)
        invalid_marks   = bool(rng.random() < 0.005)

        # ── second-level QA ─────────────────────────────────────────
        second_level_check = rng.choice(["PASS", "PASS", "PASS", "PASS", "REVIEW", "FAIL"])

        # ── AI discrepancy ──────────────────────────────────────────
        n_issues = (barcode_status != "VALID") + missing_pages + cropped_pages + \
                   page_order_err + script_mismatch + unchecked_q + missed_step + \
                   totalling_error + marks_above_max + invalid_marks

        if n_issues >= 3:
            ai_status = rng.choice(["CRITICAL", "HIGH_RISK"])
        elif n_issues >= 1:
            ai_status = rng.choice(["REVIEW_REQUIRED", "REVIEW_REQUIRED", "CLEAR"])
        else:
            ai_status = "CLEAR"

        ai_flag = ai_status != "CLEAR"

        human_review = "COMPLETE" if ai_flag and rng.random() < 0.90 else \
                       ("PENDING" if ai_flag else "NOT_REQUIRED")

        # ── mapping ─────────────────────────────────────────────────
        mapping_verified = not script_mismatch and barcode_status == "VALID" and not barcode_mismatch

        # ── portal / payment ────────────────────────────────────────
        portal_load   = float(np.clip(rng.exponential(0.35), 0, 1))
        portal_rt_ms  = float(np.clip(rng.exponential(250) + 50, 50, 5000))
        payment_fail  = bool(rng.random() < 0.03 + 0.10 * (portal_load > 0.8))

        # ── severity ────────────────────────────────────────────────
        if n_issues == 0:
            severity = "NONE"
        elif n_issues <= 1:
            severity = "LOW"
        elif n_issues <= 2:
            severity = "MEDIUM"
        elif n_issues <= 4:
            severity = "HIGH"
        else:
            severity = "CRITICAL"

        resolution_time_hr = 0.0 if severity == "NONE" else \
            float(np.clip(rng.exponential({"LOW": 2, "MEDIUM": 8, "HIGH": 24, "CRITICAL": 72}[severity]), 0.5, 168))

        # ── quarantine / release ────────────────────────────────────
        defect_quarantined = severity in ("HIGH", "CRITICAL") or \
                             barcode_status not in ("VALID", "LOW_CONFIDENCE") or \
                             missing_pages >= 2 or script_mismatch
        reeval_required = defect_quarantined or totalling_error or unchecked_q >= 2

        # Release eligibility gate (Section 27 formula)
        gate_barcode  = barcode_status == "VALID"
        gate_pages    = missing_pages == 0 and cropped_pages == 0 and not page_order_err
        gate_scan     = legibility >= 0.50
        gate_identity = mapping_verified
        gate_eval     = unchecked_q == 0 and missed_step == 0 and not marks_above_max and not invalid_marks
        gate_total    = not totalling_error
        gate_qa       = second_level_check == "PASS"
        gate_ai       = ai_status == "CLEAR"
        gate_human    = human_review in ("COMPLETE", "NOT_REQUIRED")
        gate_recheck  = not reeval_required or rng.random() < 0.80  # 80% resolved before release

        release_eligible = all([gate_barcode, gate_pages, gate_scan, gate_identity,
                                gate_eval, gate_total, gate_qa, gate_ai, gate_human, gate_recheck])

        reeval_completed = reeval_required and rng.random() < 0.75

        final_status = "RELEASED" if release_eligible else \
                       ("QUARANTINED" if defect_quarantined else "BLOCKED")

        records.append({
            "Script_ID": script_id,
            "Anonymous_Script_ID": anon_id,
            "Booklet_ID": booklet_id,
            "Student_Registration_Number": reg_no,
            "Subject": subject,
            "Set_ID": set_id,
            "Batch_ID": batch_id,
            "Scanner_ID": scanner_id,
            "Centre_ID": centre,
            "Session": session,
            "Scan_DPI": scan_dpi,
            "Blur_Score": round(blur_score, 4),
            "Contrast_Score": round(contrast, 4),
            "OCR_Confidence": round(ocr_conf, 4),
            "Edge_Density": round(edge_density, 4),
            "Noise_Score": round(noise_score, 4),
            "Scan_Quality_Score": round(legibility, 4),
            "Barcode_Confidence": round(barcode_conf, 4),
            "Barcode_Read_Status": barcode_readable,
            "Barcode_Mismatch": barcode_mismatch,
            "Barcode_Duplicate": barcode_duplicate,
            "Barcode_Status": barcode_status,
            "Expected_Pages": expected_pages,
            "Received_Pages": received_pages,
            "Missing_Pages": missing_pages,
            "Cropped_Pages": cropped_pages,
            "Duplicate_Pages": duplicate_pages,
            "Page_Order_Error": page_order_err,
            "Script_Mismatch": script_mismatch,
            "Evaluator_ID": evaluator,
            "Evaluation_Time_Min": round(eval_time_min, 1),
            "Questions_Attempted": n_attempted,
            "Unchecked_Questions": unchecked_q,
            "Missed_Step_Marking": missed_step,
            "Marks_Above_Max": marks_above_max,
            "Invalid_Marks": invalid_marks,
            "System_Total": system_total,
            "Evaluator_Total": evaluator_total,
            "Totalling_Error": totalling_error,
            "Totalling_Error_Amount": totalling_error_amt,
            "Second_Level_Check": second_level_check,
            "AI_Discrepancy_Status": ai_status,
            "AI_Flag": ai_flag,
            "Human_Discrepancy_Review": human_review,
            "Mapping_Verified": mapping_verified,
            "Portal_Load": round(portal_load, 4),
            "Portal_Response_Time_ms": round(portal_rt_ms, 1),
            "Payment_Failure": payment_fail,
            "Severity": severity,
            "Resolution_Time_Hours": round(resolution_time_hr, 1),
            "Defect_Quarantined": defect_quarantined,
            "Reevaluation_Required": reeval_required,
            "Reevaluation_Completed": reeval_completed,
            "Result_Release_Eligible": release_eligible,
            "Final_Status": final_status,
            # Gate breakdown for analysis
            "Gate_Barcode": gate_barcode,
            "Gate_Pages": gate_pages,
            "Gate_Scan": gate_scan,
            "Gate_Identity": gate_identity,
            "Gate_Eval": gate_eval,
            "Gate_Total": gate_total,
            "Gate_QA": gate_qa,
            "Gate_AI": gate_ai,
            "Gate_Human": gate_human,
            "Gate_Recheck": gate_recheck,
        })

    return pd.DataFrame(records)


# ═══════════════════════════════════════════════════════════════════════
# 2.  Evaluator workload summary
# ═══════════════════════════════════════════════════════════════════════
def evaluator_summary(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("Evaluator_ID")
    ev = pd.DataFrame({
        "Assigned_Papers":  g.size(),
        "Completed_Papers": g["Final_Status"].apply(lambda s: (s == "RELEASED").sum()),
        "Pending_Papers":   g["Final_Status"].apply(lambda s: (s != "RELEASED").sum()),
        "Returned_Papers":  g["Defect_Quarantined"].sum(),
        "Rechecked_Papers": g["Reevaluation_Completed"].sum(),
        "Escalated_Papers": g["AI_Flag"].sum(),
        "Avg_Eval_Time_Min": g["Evaluation_Time_Min"].mean().round(1),
        "Unchecked_Total":  g["Unchecked_Questions"].sum(),
        "Totalling_Errors": g["Totalling_Error"].sum(),
    })
    ev["Completion_Rate"] = (ev["Completed_Papers"] / ev["Assigned_Papers"] * 100).round(1)
    ev["Error_Rate"]      = ((ev["Unchecked_Total"] + ev["Totalling_Errors"]) / ev["Assigned_Papers"] * 100).round(1)
    ev["Recheck_Rate"]    = (ev["Rechecked_Papers"] / ev["Assigned_Papers"] * 100).round(1)
    return ev.reset_index()


# ═══════════════════════════════════════════════════════════════════════
# 3.  Question-level ledger (sampled)
# ═══════════════════════════════════════════════════════════════════════
def generate_question_ledger(df: pd.DataFrame, sample_n: int = 500, seed: int = RNG_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sample = df.sample(min(sample_n, len(df)), random_state=seed)
    rows = []
    for _, r in sample.iterrows():
        for q in range(1, r["Questions_Attempted"] + 1):
            for sq in range(1, rng.integers(1, SUB_QUESTIONS + 1) + 1):
                attempted = rng.random() > 0.05
                marks = int(rng.integers(0, MAX_MARKS_PER_Q + 1)) if attempted else 0
                evaluated = attempted and rng.random() > 0.03
                step_ok   = evaluated and rng.random() > 0.04
                rows.append({
                    "Script_ID": r["Script_ID"],
                    "Question_ID": f"Q{q:02d}",
                    "Subquestion_ID": f"Q{q:02d}.{sq}",
                    "Attempted": attempted,
                    "Evaluated": evaluated,
                    "Marks_Awarded": marks,
                    "Max_Marks": MAX_MARKS_PER_Q,
                    "Step_Marking_OK": step_ok,
                    "Evaluator_ID": r["Evaluator_ID"],
                })
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════
# 4.  Baseline scenario (no DAS-IRAS protections)
# ═══════════════════════════════════════════════════════════════════════
def add_baseline_outcomes(df: pd.DataFrame, seed: int = RNG_SEED) -> pd.DataFrame:
    """Simulate what happens WITHOUT the DAS-IRAS gates."""
    rng = np.random.default_rng(seed + 99)
    df = df.copy()

    # In baseline, ALL scripts are released regardless of defects
    df["Baseline_Released"] = True

    # Defects that escape to students
    df["Baseline_Blur_Escaped"]       = df["Scan_Quality_Score"] < 0.50
    df["Baseline_MissingPage_Escaped"] = df["Missing_Pages"] > 0
    df["Baseline_CroppedPage_Escaped"] = df["Cropped_Pages"] > 0
    df["Baseline_WrongScript_Escaped"] = df["Script_Mismatch"]
    df["Baseline_Unchecked_Escaped"]   = df["Unchecked_Questions"] > 0
    df["Baseline_Totalling_Escaped"]   = df["Totalling_Error"]
    df["Baseline_Portal_Failure"]      = df["Payment_Failure"]

    # Student re-evaluation requests (only a fraction of affected students apply)
    application_prob = rng.uniform(0.15, 0.40, size=len(df))
    any_defect = (df["Baseline_Blur_Escaped"] | df["Baseline_MissingPage_Escaped"] |
                  df["Baseline_CroppedPage_Escaped"] | df["Baseline_WrongScript_Escaped"] |
                  df["Baseline_Unchecked_Escaped"] | df["Baseline_Totalling_Escaped"])
    df["Baseline_Student_Reeval_Request"] = any_defect & (rng.random(len(df)) < application_prob)

    # In proposed system, defects are caught before release
    df["Proposed_Defect_Caught"] = ~df["Result_Release_Eligible"] & any_defect
    df["Proposed_Student_Reeval_Request"] = any_defect & df["Result_Release_Eligible"] & \
                                            (rng.random(len(df)) < application_prob * 0.15)

    return df


# ═══════════════════════════════════════════════════════════════════════
# main
# ═══════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser(description="DAS-IRAS Dataset Generator")
    ap.add_argument("--n", type=int, default=5000, help="Number of scripts")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                   "datasets", "das_iras_dataset.csv"))
    ap.add_argument("--seed", type=int, default=RNG_SEED)
    a = ap.parse_args()

    print(f"Generating {a.n} synthetic answer-script records ...")
    df = generate_scripts(a.n, a.seed)
    df = add_baseline_outcomes(df, a.seed)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"  → {a.out}  ({len(df)} rows × {len(df.columns)} cols)")

    ev = evaluator_summary(df)
    ev_path = a.out.replace(".csv", "_evaluator_summary.csv")
    ev.to_csv(ev_path, index=False)
    print(f"  → {ev_path}  ({len(ev)} evaluators)")

    ql = generate_question_ledger(df, sample_n=500, seed=a.seed)
    ql_path = a.out.replace(".csv", "_question_ledger.csv")
    ql.to_csv(ql_path, index=False)
    print(f"  → {ql_path}  ({len(ql)} question-level rows)")

    # Summary stats
    print("\n── Dataset Summary ──")
    print(f"  Total scripts:        {len(df)}")
    print(f"  Release-eligible:     {df['Result_Release_Eligible'].sum()} ({df['Result_Release_Eligible'].mean()*100:.1f}%)")
    print(f"  Quarantined:          {df['Defect_Quarantined'].sum()}")
    print(f"  Reeval required:      {df['Reevaluation_Required'].sum()}")
    print(f"  Baseline reeval reqs: {df['Baseline_Student_Reeval_Request'].sum()}")
    print(f"  Proposed reeval reqs: {df['Proposed_Student_Reeval_Request'].sum()}")
    reduction = 1 - df['Proposed_Student_Reeval_Request'].sum() / max(df['Baseline_Student_Reeval_Request'].sum(), 1)
    print(f"  Simulated reduction:  {reduction*100:.1f}%")
    print("\nDISCLAIMER: This dataset is synthetic. It does not represent official CBSE statistics.")


if __name__ == "__main__":
    main()
