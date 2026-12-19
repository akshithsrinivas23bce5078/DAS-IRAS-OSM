import json
import os
import subprocess
import sys
import glob

import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATS_PATH = os.path.join(BASE_DIR, "outputs_das_iras", "datasets", "statistics_summary.json")
DATASET_PATH = os.path.join(BASE_DIR, "outputs_das_iras", "datasets", "das_iras_dataset.csv")
LEDGER_PATH = os.path.join(BASE_DIR, "outputs_das_iras", "datasets", "das_iras_dataset_question_ledger.csv")
ML_SUMMARY_PATH = os.path.join(BASE_DIR, "outputs_cbse", "results_summary.json")
FIGURES_DIR = os.path.join(BASE_DIR, "research paper", "figures")

st.set_page_config(
    page_title="DAS-IRAS | Pre-Release OSM Assurance",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def load_json(path: str) -> dict:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


@st.cache_data
def load_csv(path: str, nrows: int | None = None) -> pd.DataFrame:
    if os.path.exists(path):
        return pd.read_csv(path, nrows=nrows)
    return pd.DataFrame()


# Sidebar
st.sidebar.title("🛡️ DAS-IRAS-OSM")
st.sidebar.caption("Digital Answer Script Integrity, Rechecking and Assurance System")
st.sidebar.markdown("**\"Verify before release, not after complaint.\"**")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "1. Overview & 9-Gate Architecture",
        "2. Live 9-Gate Script Simulator",
        "3. Dataset & Question Ledger",
        "4. Analytical Charts (32 Figures)",
        "5. AI & Fairness Metrics",
        "6. Live Verification (pytest)",
    ],
)

st.sidebar.divider()
st.sidebar.markdown(
    "**Team (VIT Chennai)**\n"
    "- `23BCE1044` — Advaith R\n"
    "- `23BCE5078` — Akshith Srinivas"
)


# =============================================================================
# 1. OVERVIEW & 9-GATE ARCHITECTURE
# =============================================================================
if page == "1. Overview & 9-Gate Architecture":
    st.title("DAS-IRAS: Digital Answer Script Integrity, Rechecking and Assurance System")
    st.markdown(
        "A **9-Gate Pre-Release Quality-Assurance Architecture** for On-Screen Marking (OSM) "
        "that quarantines defective scripts *before* results are released to students."
    )

    stats = load_json(STATS_PATH)
    if stats:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Simulated Scripts", f"{stats.get('total_scripts', 5000):,}")
        c2.metric("Pre-Release Detection Rate", f"{stats.get('defect_detection_rate_pct', 100.0):.1f}%")
        c3.metric("Defect Escape Rate", f"{stats.get('defect_escape_rate_pct', 0.0):.1f}%", "-8.9% vs Baseline")
        c4.metric(
            "Re-evaluation Requests",
            f"{stats.get('proposed_reeval_requests', 0)}",
            f"-{stats.get('baseline_reeval_requests', 445)} vs Baseline",
        )

    st.subheader("Formal Release-Eligibility Criterion")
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


# =============================================================================
# 2. LIVE 9-GATE SCRIPT SIMULATOR
# =============================================================================
elif page == "2. Live 9-Gate Script Simulator":
    st.title("Live 9-Gate Script Simulator")
    st.markdown(
        "Adjust any script parameter below to see how DAS-IRAS evaluates the **9 mandatory gates** "
        "and decides whether the script is **RELEASED** or **QUARANTINED**."
    )

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.markdown("**Physical & Scan Gates (G1–G4)**")
        barcode_valid = st.checkbox("Barcode Valid (G1)", value=True)
        barcode_conf = st.slider("Barcode Confidence (G1)", 0.0, 1.0, 0.92, 0.01)
        missing_pages = st.number_input("Missing Pages (G2)", 0, 10, 0)
        cropped_pages = st.number_input("Cropped Pages (G2)", 0, 10, 0)
        page_order_err = st.checkbox("Page Order Error (G2)", value=False)
        scan_quality = st.slider("Scan Legibility Score (G3)", 0.0, 1.0, 0.85, 0.01)
        script_mismatch = st.checkbox("Student Script Mismatch (G4)", value=False)

    with col_b:
        st.markdown("**Evaluation & QA Gates (G5–G7)**")
        unchecked_q = st.number_input("Unchecked Questions (G5)", 0, 10, 0)
        missed_step = st.number_input("Missed Step Marking (G5)", 0, 10, 0)
        totalling_err = st.checkbox("Totalling Error (G6)", value=False)
        qa_pass = st.checkbox("Second-Level Human QA Pass (G7)", value=True)

    with col_c:
        st.markdown("**AI & Recheck Gates (G8–G9)**")
        ai_status = st.selectbox("AI Discrepancy Status (G8)", ["CLEAR", "FLAGGED", "CRITICAL"])
        human_review = st.selectbox("Human Review Status (G8)", ["NOT_REQUIRED", "PENDING", "COMPLETE"])
        reeval_req = st.checkbox("Re-evaluation Required (G9)", value=False)
        reeval_status = st.selectbox("Re-evaluation Status (G9)", ["NOT_REQUIRED", "PENDING", "COMPLETE"])

    # Evaluate gates
    g1 = barcode_valid and (barcode_conf > 0.60)
    g2 = (missing_pages == 0) and (cropped_pages == 0) and (not page_order_err)
    g3 = scan_quality >= 0.50
    g4 = not script_mismatch
    g5 = (unchecked_q == 0) and (missed_step == 0)
    g6 = not totalling_err
    g7 = qa_pass
    g8 = (ai_status == "CLEAR") or (human_review == "COMPLETE")
    g9 = (not reeval_req) or (reeval_status == "COMPLETE")

    gate_results = [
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
    release_eligible = all(ok for _, ok in gate_results)

    st.divider()
    if release_eligible:
        st.success("### ✅ RESULT: RELEASE ELIGIBLE (`RELEASED`) — All 9 Gates Passed")
    else:
        failed = [name for name, ok in gate_results if not ok]
        st.error(f"### 🛑 RESULT: QUARANTINED (`HOLD`) — Failed Gates: {', '.join(failed)}")

    g_cols = st.columns(9)
    for idx, (gname, ok) in enumerate(gate_results):
        with g_cols[idx]:
            if ok:
                st.success(f"**{gname}**\n\nPASS")
            else:
                st.error(f"**{gname}**\n\nFAIL")


# =============================================================================
# 3. DATASET & QUESTION LEDGER
# =============================================================================
elif page == "3. Dataset & Question Ledger":
    st.title("5,000-Script Benchmark & Question-Level Ledger")
    df = load_csv(DATASET_PATH)
    ledger = load_csv(LEDGER_PATH, nrows=2000)

    if df.empty:
        st.warning("Dataset not found. Run `python outputs_das_iras/scripts/das_iras_dataset.py` first.")
    else:
        f1, f2, f3 = st.columns(3)
        subjects = ["All"] + sorted(df["Subject"].dropna().unique().tolist()) if "Subject" in df.columns else ["All"]
        sel_subj = f1.selectbox("Filter by Subject", subjects)
        statuses = ["All"] + sorted(df["Final_Status"].dropna().unique().tolist()) if "Final_Status" in df.columns else ["All"]
        sel_status = f2.selectbox("Filter by Final Status", statuses)
        max_rows = f3.slider("Rows to display", 10, 500, 50, 10)

        view = df.copy()
        if sel_subj != "All":
            view = view[view["Subject"] == sel_subj]
        if sel_status != "All":
            view = view[view["Final_Status"] == sel_status]

        st.write(f"Showing **{min(max_rows, len(view))}** of **{len(view):,}** matching scripts ({len(df.columns)} attributes).")
        st.dataframe(view.head(max_rows), use_container_width=True)

        if not ledger.empty:
            st.subheader("Question-Level Audit Ledger (Sample)")
            st.dataframe(ledger.head(100), use_container_width=True)


# =============================================================================
# 4. ANALYTICAL CHARTS (32 FIGURES)
# =============================================================================
elif page == "4. Analytical Charts (32 Figures)":
    st.title("Analytical Visualizations & Impact Dashboards")
    imgs = sorted(glob.glob(os.path.join(FIGURES_DIR, "*.png")))
    if not imgs:
        st.warning("No figures found in `research paper/figures/`.")
    else:
        names = [os.path.basename(p) for p in imgs]
        default_idx = names.index("28_baseline_vs_proposed.png") if "28_baseline_vs_proposed.png" in names else 0
        selected = st.selectbox("Select Figure", names, index=default_idx)
        sel_path = os.path.join(FIGURES_DIR, selected)
        st.image(sel_path, caption=selected, use_container_width=True)


# =============================================================================
# 5. AI & FAIRNESS METRICS
# =============================================================================
elif page == "5. AI & Fairness Metrics":
    st.title("ML, Fairness Calibration & Conformal Routing Metrics")
    ml = load_json(ML_SUMMARY_PATH)
    if not ml:
        st.warning("ML summary not found. Run `python model_pipeline.py --data datasets/cbse_2026_osm_dataset.csv --out outputs_cbse` first.")
    else:
        mfrm = ml.get("mfrm", {})
        conf = ml.get("conformal", {})
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("MFRM Rater Severity r", f"{mfrm.get('rater_severity_recovery_r', 0):.3f}")
        c2.metric("MFRM Item Difficulty r", f"{mfrm.get('item_difficulty_recovery_r', 0):.3f}")
        c3.metric("Marginal Conformal Coverage", f"{conf.get('marginal', {}).get('coverage', 0)*100:.1f}%")
        c4.metric("Mondrian Group Coverage", f"{conf.get('mondrian_by_group', {}).get('coverage', 0)*100:.1f}%")

        st.subheader("Ablation Study Results")
        ablation = ml.get("ablation", {})
        if ablation:
            ab_df = pd.DataFrame.from_dict(ablation, orient="index")
            st.dataframe(ab_df, use_container_width=True)


# =============================================================================
# 6. LIVE VERIFICATION (PYTEST)
# =============================================================================
elif page == "6. Live Verification (pytest)":
    st.title("Automated 12-Scenario Gate Verification (`pytest`)")
    st.markdown("Click below to run `python -m pytest test_pipeline.py -v` live and verify all 12 defect quarantine scenarios.")

    if st.button("▶ Run pytest test_pipeline.py -v", type="primary"):
        with st.spinner("Running 12 gate verification tests..."):
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "test_pipeline.py", "-v"],
                cwd=BASE_DIR,
                capture_output=True,
                text=True,
                timeout=120,
            )
        if proc.returncode == 0:
            st.success("All 12 scenarios PASSED!")
        else:
            st.error(f"pytest exited with code {proc.returncode}")
        st.code(proc.stdout + "\n" + proc.stderr, language="text")
