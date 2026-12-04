"""
DAS-IRAS Analysis & Visualization Engine
==========================================
Generates all 32 required visualizations, statistical analysis,
baseline-vs-proposed comparison, and the complete research output
for the Digital Answer Script Integrity, Rechecking and Assurance System.

DISCLAIMER: All data used is synthetic. It does not represent official CBSE statistics.
"""
from __future__ import annotations
import argparse, json, os, textwrap, warnings
from typing import Dict, List

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import FancyBboxPatch
from scipy import stats

warnings.filterwarnings("ignore", category=FutureWarning)

# ── Styling ─────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.family": "sans-serif", "font.size": 10,
    "axes.titlesize": 12, "axes.labelsize": 10,
    "figure.facecolor": "white",
})
PALETTE = ["#2563EB", "#DC2626", "#16A34A", "#F59E0B", "#7C3AED",
           "#EC4899", "#0EA5E9", "#84CC16", "#F97316", "#6366F1"]
DISCLAIMER = "Source: Synthetic DAS-IRAS dataset (not official CBSE data)"


def save(fig, path: str):
    fig.savefig(path, facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"  ✓ {os.path.basename(path)}")


# ═══════════════════════════════════════════════════════════════════════
# CHARTS 1-32
# ═══════════════════════════════════════════════════════════════════════

def chart01_six_issue_frequency(df, out):
    """1. Six-issue frequency bar chart"""
    issues = {
        "Blurred/Faded\nScans":       (df["Scan_Quality_Score"] < 0.50).sum(),
        "Missing/Cropped\nPages":      ((df["Missing_Pages"] > 0) | (df["Cropped_Pages"] > 0)).sum(),
        "Wrong Script\nMapping":       df["Script_Mismatch"].sum(),
        "Unchecked\nAnswers":          (df["Unchecked_Questions"] > 0).sum(),
        "Totalling\nErrors":           df["Totalling_Error"].sum(),
        "Portal/Payment\nFailures":    df["Payment_Failure"].sum(),
    }
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(issues.keys(), issues.values(), color=PALETTE[:6], edgecolor="white", width=0.6)
    for b in bars:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 5, f"{int(b.get_height())}",
                ha="center", va="bottom", fontweight="bold", fontsize=9)
    ax.set_ylabel("Number of Scripts Affected")
    ax.set_title("Six Major OSM Issue Categories — Frequency Distribution", fontweight="bold")
    ax.annotate(DISCLAIMER, xy=(0.5, -0.18), xycoords="axes fraction", ha="center", fontsize=7, color="gray")
    save(fig, os.path.join(out, "01_six_issue_frequency.png"))
    return issues


def chart02_six_issue_pie(df, out, issues):
    """2. Six-issue percentage donut chart"""
    labels = list(issues.keys())
    values = list(issues.values())
    fig, ax = plt.subplots(figsize=(8, 8))
    wedges, texts, autotexts = ax.pie(values, labels=None, autopct="%1.1f%%",
                                       colors=PALETTE[:6], pctdistance=0.78,
                                       wedgeprops=dict(width=0.4, edgecolor="white"))
    ax.legend(wedges, labels, loc="center left", bbox_to_anchor=(1.05, 0.5), fontsize=8)
    ax.set_title("Distribution of OSM Issues by Category", fontweight="bold")
    for t in autotexts:
        t.set_fontsize(8)
        t.set_fontweight("bold")
    ax.annotate(DISCLAIMER, xy=(0.5, -0.05), xycoords="axes fraction", ha="center", fontsize=7, color="gray")
    save(fig, os.path.join(out, "02_six_issue_pie.png"))


def chart03_severity_pie(df, out):
    """3. Severity distribution pie chart"""
    sev = df["Severity"].value_counts()
    order = ["NONE", "LOW", "MEDIUM", "HIGH", "CRITICAL"]
    sev = sev.reindex(order).fillna(0)
    colors = ["#22C55E", "#A3E635", "#FACC15", "#F97316", "#EF4444"]
    fig, ax = plt.subplots(figsize=(7, 7))
    wedges, texts, autotexts = ax.pie(sev.values, labels=None, autopct="%1.1f%%", colors=colors,
           wedgeprops=dict(edgecolor="white"), textprops={"fontsize": 9})
    ax.legend(wedges, sev.index, loc="center left", bbox_to_anchor=(1.05, 0.5), fontsize=8)
    ax.set_title("Script Severity Distribution", fontweight="bold")
    ax.annotate(DISCLAIMER, xy=(0.5, -0.05), xycoords="axes fraction", ha="center", fontsize=7, color="gray")
    save(fig, os.path.join(out, "03_severity_pie.png"))


def chart04_dpi_vs_legibility(df, out):
    """4. Scan DPI vs Legibility Score scatter"""
    fig, ax = plt.subplots(figsize=(8, 5))
    jitter = np.random.default_rng(42).uniform(-15, 15, len(df))
    ax.scatter(df["Scan_DPI"] + jitter, df["Scan_Quality_Score"], alpha=0.25, s=8, c=PALETTE[0])
    ax.axhline(0.50, color="red", ls="--", lw=1, label="Rescan threshold (0.50)")
    ax.set_xlabel("Scan DPI (jittered)")
    ax.set_ylabel("Legibility Score")
    ax.set_title("Scan DPI vs Legibility Score", fontweight="bold")
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.05, 0.5))
    ax.annotate(DISCLAIMER, xy=(0.5, -0.15), xycoords="axes fraction", ha="center", fontsize=7, color="gray")
    save(fig, os.path.join(out, "04_dpi_vs_legibility.png"))


def chart05_barcode_confidence(df, out):
    """5. Barcode confidence histogram"""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(df["Barcode_Confidence"], bins=40, color=PALETTE[0], edgecolor="white", alpha=0.8)
    ax.axvline(0.60, color="red", ls="--", lw=1.5, label="Unreadable threshold (0.60)")
    ax.axvline(0.75, color="orange", ls="--", lw=1.5, label="Low-confidence threshold (0.75)")
    ax.set_xlabel("Barcode Confidence")
    ax.set_ylabel("Frequency")
    ax.set_title("Barcode Confidence Distribution", fontweight="bold")
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.05, 0.5))
    ax.annotate(DISCLAIMER, xy=(0.5, -0.15), xycoords="axes fraction", ha="center", fontsize=7, color="gray")
    save(fig, os.path.join(out, "05_barcode_confidence_hist.png"))


def chart06_barcode_by_scanner(df, out):
    """6. Barcode failure by scanner"""
    bc_fail = df[df["Barcode_Status"] != "VALID"].groupby("Scanner_ID").size()
    bc_total = df.groupby("Scanner_ID").size()
    rate = (bc_fail / bc_total * 100).fillna(0).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(rate.index, rate.values, color=PALETTE[1], edgecolor="white")
    ax.set_ylabel("Barcode Failure Rate (%)")
    ax.set_xlabel("Scanner ID")
    ax.set_title("Barcode Failure Rate by Scanner", fontweight="bold")
    for b in bars:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.3,
                f"{b.get_height():.1f}%", ha="center", fontsize=8)
    ax.annotate(DISCLAIMER, xy=(0.5, -0.15), xycoords="axes fraction", ha="center", fontsize=7, color="gray")
    save(fig, os.path.join(out, "06_barcode_fail_by_scanner.png"))


def chart07_page_defects(df, out):
    """7. Missing / Cropped / Duplicate page chart"""
    cats = ["Missing Pages", "Cropped Pages", "Duplicate Pages"]
    vals = [(df["Missing_Pages"] > 0).sum(), (df["Cropped_Pages"] > 0).sum(), (df["Duplicate_Pages"] > 0).sum()]
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(cats, vals, color=[PALETTE[1], PALETTE[3], PALETTE[4]], edgecolor="white")
    for b in bars:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 3,
                str(int(b.get_height())), ha="center", fontweight="bold", fontsize=9)
    ax.set_ylabel("Number of Scripts")
    ax.set_title("Page-Level Defects", fontweight="bold")
    ax.annotate(DISCLAIMER, xy=(0.5, -0.15), xycoords="axes fraction", ha="center", fontsize=7, color="gray")
    save(fig, os.path.join(out, "07_page_defects.png"))


def chart08_page_defects_by_batch(df, out):
    """8. Page defects by batch"""
    g = df.groupby("Batch_ID").agg(
        missing=("Missing_Pages", lambda x: (x > 0).sum()),
        cropped=("Cropped_Pages", lambda x: (x > 0).sum()),
    ).reset_index()
    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(g))
    w = 0.35
    ax.bar(x - w/2, g["missing"], w, label="Missing Pages", color=PALETTE[1])
    ax.bar(x + w/2, g["cropped"], w, label="Cropped Pages", color=PALETTE[3])
    ax.set_xticks(x)
    ax.set_xticklabels(g["Batch_ID"], rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Scripts Affected")
    ax.set_title("Page Defects by Scanning Batch", fontweight="bold")
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.05, 0.5))
    ax.annotate(DISCLAIMER, xy=(0.5, -0.22), xycoords="axes fraction", ha="center", fontsize=7, color="gray")
    save(fig, os.path.join(out, "08_page_defects_by_batch.png"))


def chart09_evaluator_workload(ev, out):
    """9. Evaluator workload bar chart"""
    ev_s = ev.sort_values("Assigned_Papers", ascending=False).head(25)
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(ev_s["Evaluator_ID"], ev_s["Assigned_Papers"], color=PALETTE[0], edgecolor="white")
    ax.set_ylabel("Assigned Papers")
    ax.set_xlabel("Evaluator ID")
    ax.set_title("Evaluator Workload Distribution (Top 25)", fontweight="bold")
    ax.tick_params(axis="x", rotation=60, labelsize=7)
    ax.annotate(DISCLAIMER, xy=(0.5, -0.25), xycoords="axes fraction", ha="center", fontsize=7, color="gray")
    save(fig, os.path.join(out, "09_evaluator_workload.png"))


def chart10_assigned_vs_completed(ev, out):
    """10. Assigned vs Completed papers per evaluator"""
    ev_s = ev.sort_values("Assigned_Papers", ascending=False).head(25)
    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(ev_s))
    w = 0.35
    ax.bar(x - w/2, ev_s["Assigned_Papers"], w, label="Assigned", color=PALETTE[0])
    ax.bar(x + w/2, ev_s["Completed_Papers"], w, label="Completed", color=PALETTE[2])
    ax.set_xticks(x)
    ax.set_xticklabels(ev_s["Evaluator_ID"], rotation=60, fontsize=7)
    ax.set_ylabel("Papers")
    ax.set_title("Assigned vs Completed Papers per Evaluator (Top 25)", fontweight="bold")
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.05, 0.5))
    ax.annotate(DISCLAIMER, xy=(0.5, -0.25), xycoords="axes fraction", ha="center", fontsize=7, color="gray")
    save(fig, os.path.join(out, "10_assigned_vs_completed.png"))


def chart11_completion_rate_hist(ev, out):
    """11. Evaluator completion rate histogram"""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(ev["Completion_Rate"], bins=20, color=PALETTE[2], edgecolor="white")
    ax.set_xlabel("Completion Rate (%)")
    ax.set_ylabel("Number of Evaluators")
    ax.set_title("Evaluator Completion Rate Distribution", fontweight="bold")
    ax.annotate(DISCLAIMER, xy=(0.5, -0.15), xycoords="axes fraction", ha="center", fontsize=7, color="gray")
    save(fig, os.path.join(out, "11_completion_rate_hist.png"))


def chart12_workload_vs_error(ev, out):
    """12. Evaluator workload vs error rate scatter"""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(ev["Assigned_Papers"], ev["Error_Rate"], alpha=0.6, s=40, c=PALETTE[4])
    z = np.polyfit(ev["Assigned_Papers"], ev["Error_Rate"], 1)
    xs = np.linspace(ev["Assigned_Papers"].min(), ev["Assigned_Papers"].max(), 100)
    ax.plot(xs, np.polyval(z, xs), "r--", lw=1.5, label=f"Trend (slope={z[0]:.3f})")
    ax.set_xlabel("Assigned Papers")
    ax.set_ylabel("Error Rate (%)")
    ax.set_title("Evaluator Workload vs Error Rate", fontweight="bold")
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.05, 0.5))
    ax.annotate(DISCLAIMER, xy=(0.5, -0.15), xycoords="axes fraction", ha="center", fontsize=7, color="gray")
    save(fig, os.path.join(out, "12_workload_vs_error.png"))


def chart13_evaluator_set_heatmap(df, out):
    """13. Evaluator / Set error heatmap"""
    pivot = df.pivot_table(values="Totalling_Error", index="Evaluator_ID",
                            columns="Set_ID", aggfunc="sum", fill_value=0)
    pivot = pivot.loc[pivot.sum(axis=1).nlargest(20).index]
    fig, ax = plt.subplots(figsize=(8, 8))
    im = ax.imshow(pivot.values, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=7)
    plt.colorbar(im, ax=ax, label="Totalling Errors")
    ax.set_title("Evaluator × Set Totalling Error Heatmap (Top 20)", fontweight="bold")
    ax.set_xlabel("Set")
    ax.set_ylabel("Evaluator")
    ax.annotate(DISCLAIMER, xy=(0.5, -0.12), xycoords="axes fraction", ha="center", fontsize=7, color="gray")
    save(fig, os.path.join(out, "13_evaluator_set_heatmap.png"))


def chart14_unchecked_heatmap(df, out):
    """14. Question-level unchecked answer heatmap (by subject)"""
    pivot = df.pivot_table(values="Unchecked_Questions", index="Subject",
                            columns="Set_ID", aggfunc="sum", fill_value=0)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(pivot.values, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=9)
    plt.colorbar(im, ax=ax, label="Unchecked Questions (total)")
    ax.set_title("Unchecked Questions by Subject × Set", fontweight="bold")
    ax.annotate(DISCLAIMER, xy=(0.5, -0.12), xycoords="axes fraction", ha="center", fontsize=7, color="gray")
    save(fig, os.path.join(out, "14_unchecked_heatmap.png"))


def chart15_step_marking(df, out):
    """15. Step-marking discrepancy chart"""
    bins = df["Missed_Step_Marking"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(bins.index.astype(str), bins.values, color=PALETTE[5], edgecolor="white")
    ax.set_xlabel("Missed Step-Marking Count per Script")
    ax.set_ylabel("Number of Scripts")
    ax.set_title("Missed Step-Marking Distribution", fontweight="bold")
    ax.annotate(DISCLAIMER, xy=(0.5, -0.15), xycoords="axes fraction", ha="center", fontsize=7, color="gray")
    save(fig, os.path.join(out, "15_step_marking.png"))


def chart16_totalling_discrepancy(df, out):
    """16. Totalling discrepancy distribution"""
    errs = df[df["Totalling_Error"]]["Totalling_Error_Amount"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(errs, bins=range(int(errs.min())-1, int(errs.max())+2), color=PALETTE[1], edgecolor="white")
    ax.set_xlabel("Totalling Error (Evaluator − System)")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Totalling Discrepancies", fontweight="bold")
    ax.axvline(0, color="black", ls=":", lw=1)
    ax.annotate(DISCLAIMER, xy=(0.5, -0.15), xycoords="axes fraction", ha="center", fontsize=7, color="gray")
    save(fig, os.path.join(out, "16_totalling_discrepancy.png"))


def chart17_portal_load_vs_rt(df, out):
    """17. Portal load vs response time scatter"""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(df["Portal_Load"], df["Portal_Response_Time_ms"], alpha=0.15, s=6, c=PALETTE[6])
    ax.set_xlabel("Portal Load (0–1)")
    ax.set_ylabel("Response Time (ms)")
    ax.set_title("Portal Load vs Response Time", fontweight="bold")
    ax.annotate(DISCLAIMER, xy=(0.5, -0.15), xycoords="axes fraction", ha="center", fontsize=7, color="gray")
    save(fig, os.path.join(out, "17_portal_load_vs_rt.png"))


def chart18_portal_load_vs_failure(df, out):
    """18. Portal load vs failure rate chart"""
    df_c = df.copy()
    df_c["Load_Bin"] = pd.cut(df_c["Portal_Load"], bins=10)
    g = df_c.groupby("Load_Bin", observed=True).agg(
        fail_rate=("Payment_Failure", "mean"),
        n=("Payment_Failure", "count"),
    ).reset_index()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(range(len(g)), g["fail_rate"]*100, color=PALETTE[1], edgecolor="white")
    ax.set_xticks(range(len(g)))
    ax.set_xticklabels([f"{x.left:.1f}–{x.right:.1f}" for x in g["Load_Bin"]], rotation=30, fontsize=7)
    ax.set_ylabel("Payment Failure Rate (%)")
    ax.set_xlabel("Portal Load Band")
    ax.set_title("Payment Failure Rate vs Portal Load", fontweight="bold")
    ax.annotate(DISCLAIMER, xy=(0.5, -0.22), xycoords="axes fraction", ha="center", fontsize=7, color="gray")
    save(fig, os.path.join(out, "18_portal_load_vs_failure.png"))


def chart19_payment_failure(df, out):
    """19. Payment failure chart"""
    pf = df.groupby("Subject")["Payment_Failure"].mean() * 100
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(pf.index, pf.values, color=PALETTE[3], edgecolor="white")
    ax.set_ylabel("Payment Failure Rate (%)")
    ax.set_xlabel("Subject")
    ax.set_title("Payment Failure Rate by Subject", fontweight="bold")
    ax.tick_params(axis="x", rotation=30)
    ax.annotate(DISCLAIMER, xy=(0.5, -0.20), xycoords="axes fraction", ha="center", fontsize=7, color="gray")
    save(fig, os.path.join(out, "19_payment_failure.png"))


def chart20_resolution_time(df, out):
    """20. Resolution time histogram"""
    rt = df[df["Resolution_Time_Hours"] > 0]["Resolution_Time_Hours"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(rt, bins=40, color=PALETTE[6], edgecolor="white")
    ax.set_xlabel("Resolution Time (hours)")
    ax.set_ylabel("Frequency")
    ax.set_title("Defect Resolution Time Distribution", fontweight="bold")
    ax.annotate(DISCLAIMER, xy=(0.5, -0.15), xycoords="axes fraction", ha="center", fontsize=7, color="gray")
    save(fig, os.path.join(out, "20_resolution_time.png"))


def chart21_correlation_heatmap(df, out):
    """21. Correlation heatmap"""
    cols = ["Scan_Quality_Score", "Barcode_Confidence", "Missing_Pages", "Cropped_Pages",
            "Unchecked_Questions", "Missed_Step_Marking", "Totalling_Error",
            "Portal_Load", "Portal_Response_Time_ms", "Payment_Failure",
            "Resolution_Time_Hours", "Result_Release_Eligible"]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([c.replace("_", "\n") for c in cols], fontsize=6, rotation=45, ha="right")
    ax.set_yticks(range(len(cols)))
    ax.set_yticklabels([c.replace("_", "\n") for c in cols], fontsize=6)
    plt.colorbar(im, ax=ax, label="Pearson Correlation")
    ax.set_title("Feature Correlation Heatmap", fontweight="bold")
    ax.annotate(DISCLAIMER, xy=(0.5, -0.22), xycoords="axes fraction", ha="center", fontsize=7, color="gray")
    save(fig, os.path.join(out, "21_correlation_heatmap.png"))


def chart22_ai_vs_human(df, out):
    """22. AI-detected vs human-confirmed discrepancy chart"""
    ai_flagged = df["AI_Flag"].sum()
    human_confirmed = ((df["AI_Flag"]) & (df["Human_Discrepancy_Review"] == "COMPLETE")).sum()
    human_pending   = ((df["AI_Flag"]) & (df["Human_Discrepancy_Review"] == "PENDING")).sum()
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(["AI Flagged", "Human Confirmed", "Human Pending"],
                   [ai_flagged, human_confirmed, human_pending],
                   color=[PALETTE[4], PALETTE[2], PALETTE[3]], edgecolor="white")
    for b in bars:
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+3,
                str(int(b.get_height())), ha="center", fontweight="bold")
    ax.set_ylabel("Scripts")
    ax.set_title("AI-Detected vs Human-Confirmed Discrepancies", fontweight="bold")
    ax.annotate(DISCLAIMER, xy=(0.5, -0.12), xycoords="axes fraction", ha="center", fontsize=7, color="gray")
    save(fig, os.path.join(out, "22_ai_vs_human.png"))


def chart23_quarantine_resolution(df, out):
    """23. Quarantined vs resolved scripts"""
    q = df["Defect_Quarantined"].sum()
    resolved = df["Reevaluation_Completed"].sum()
    unresolved = q - resolved
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(["Quarantined", "Re-evaluated\n& Resolved", "Unresolved"],
           [q, resolved, max(unresolved, 0)],
           color=[PALETTE[1], PALETTE[2], PALETTE[3]], edgecolor="white")
    ax.set_ylabel("Scripts")
    ax.set_title("Quarantined Script Resolution Status", fontweight="bold")
    ax.annotate(DISCLAIMER, xy=(0.5, -0.15), xycoords="axes fraction", ha="center", fontsize=7, color="gray")
    save(fig, os.path.join(out, "23_quarantine_resolution.png"))


def chart24_reeval_required(df, out):
    """24. Scripts requiring re-evaluation"""
    req = df["Reevaluation_Required"].sum()
    comp = df["Reevaluation_Completed"].sum()
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(["Required", "Completed"], [req, comp], color=[PALETTE[1], PALETTE[2]], edgecolor="white")
    ax.set_ylabel("Scripts")
    ax.set_title("Re-evaluation: Required vs Completed", fontweight="bold")
    ax.annotate(DISCLAIMER, xy=(0.5, -0.12), xycoords="axes fraction", ha="center", fontsize=7, color="gray")
    save(fig, os.path.join(out, "24_reeval_required.png"))


def chart25_pre_vs_post_defects(df, out):
    """25. Pre-release vs post-release defects"""
    any_defect = ((df["Scan_Quality_Score"] < 0.50) | (df["Missing_Pages"] > 0) |
                  (df["Cropped_Pages"] > 0) | (df["Script_Mismatch"]) |
                  (df["Unchecked_Questions"] > 0) | (df["Totalling_Error"]))
    pre_release = (any_defect & ~df["Result_Release_Eligible"]).sum()
    post_release = (any_defect & df["Result_Release_Eligible"]).sum()
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.bar(["Caught Before\nRelease (DAS-IRAS)", "Escaped to\nStudent"],
           [pre_release, post_release],
           color=[PALETTE[2], PALETTE[1]], edgecolor="white")
    ax.set_ylabel("Defective Scripts")
    ax.set_title("Pre-Release vs Post-Release Defect Detection", fontweight="bold")
    ax.annotate(DISCLAIMER, xy=(0.5, -0.15), xycoords="axes fraction", ha="center", fontsize=7, color="gray")
    save(fig, os.path.join(out, "25_pre_vs_post_defects.png"))


def chart26_baseline_vs_proposed(df, out):
    """26. Baseline vs Proposed OSM failure comparison"""
    issues = ["Blur\nEscaped", "Missing\nPage", "Cropped\nPage", "Wrong\nScript",
              "Unchecked\nAnswer", "Totalling\nError"]
    baseline = [df["Baseline_Blur_Escaped"].sum(), df["Baseline_MissingPage_Escaped"].sum(),
                df["Baseline_CroppedPage_Escaped"].sum(), df["Baseline_WrongScript_Escaped"].sum(),
                df["Baseline_Unchecked_Escaped"].sum(), df["Baseline_Totalling_Escaped"].sum()]
    # In proposed, only those that pass the release gate escape
    any_defect_cols = ["Baseline_Blur_Escaped", "Baseline_MissingPage_Escaped",
                       "Baseline_CroppedPage_Escaped", "Baseline_WrongScript_Escaped",
                       "Baseline_Unchecked_Escaped", "Baseline_Totalling_Escaped"]
    proposed = []
    for col in any_defect_cols:
        proposed.append((df[col] & df["Result_Release_Eligible"]).sum())

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(issues))
    w = 0.35
    ax.bar(x - w/2, baseline, w, label="Baseline (No DAS-IRAS)", color=PALETTE[1])
    ax.bar(x + w/2, proposed, w, label="Proposed (DAS-IRAS)", color=PALETTE[2])
    ax.set_xticks(x)
    ax.set_xticklabels(issues, fontsize=8)
    ax.set_ylabel("Scripts with Defect Reaching Students")
    ax.set_title("Baseline vs Proposed: Defects Escaping to Students", fontweight="bold")
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.05, 0.5))
    ax.annotate(DISCLAIMER, xy=(0.5, -0.18), xycoords="axes fraction", ha="center", fontsize=7, color="gray")
    save(fig, os.path.join(out, "26_baseline_vs_proposed.png"))
    return baseline, proposed


def chart27_defect_detection_rate(df, out):
    """27. Defect detection rate chart"""
    any_defect = ((df["Scan_Quality_Score"] < 0.50) | (df["Missing_Pages"] > 0) |
                  (df["Cropped_Pages"] > 0) | (df["Script_Mismatch"]) |
                  (df["Unchecked_Questions"] > 0) | (df["Totalling_Error"]))
    total_defective = any_defect.sum()
    detected = (any_defect & ~df["Result_Release_Eligible"]).sum()
    escaped = total_defective - detected
    detection_rate = detected / max(total_defective, 1) * 100
    escape_rate = escaped / max(total_defective, 1) * 100
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.bar(["Detection Rate", "Escape Rate"], [detection_rate, escape_rate],
           color=[PALETTE[2], PALETTE[1]], edgecolor="white")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Defect Detection vs Escape Rate (DAS-IRAS)", fontweight="bold")
    for i, v in enumerate([detection_rate, escape_rate]):
        ax.text(i, v+1, f"{v:.1f}%", ha="center", fontweight="bold")
    ax.annotate(DISCLAIMER, xy=(0.5, -0.12), xycoords="axes fraction", ha="center", fontsize=7, color="gray")
    save(fig, os.path.join(out, "27_defect_detection_rate.png"))
    return detection_rate, escape_rate


def chart28_defect_escape_rate(df, out):
    """28. Defect escape rate by issue type"""
    types = ["Blur", "Missing Page", "Cropped Page", "Wrong Script", "Unchecked", "Totalling"]
    base_cols = ["Baseline_Blur_Escaped", "Baseline_MissingPage_Escaped",
                 "Baseline_CroppedPage_Escaped", "Baseline_WrongScript_Escaped",
                 "Baseline_Unchecked_Escaped", "Baseline_Totalling_Escaped"]
    escape_rates = []
    for col in base_cols:
        total = df[col].sum()
        escaped = (df[col] & df["Result_Release_Eligible"]).sum()
        escape_rates.append(escaped / max(total, 1) * 100)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(types, escape_rates, color=PALETTE[1], edgecolor="white")
    ax.set_ylabel("Escape Rate (%)")
    ax.set_title("Per-Issue Defect Escape Rate Under DAS-IRAS", fontweight="bold")
    for i, v in enumerate(escape_rates):
        ax.text(i, v+1, f"{v:.1f}%", ha="center", fontsize=8)
    ax.annotate(DISCLAIMER, xy=(0.5, -0.15), xycoords="axes fraction", ha="center", fontsize=7, color="gray")
    save(fig, os.path.join(out, "28_defect_escape_rate.png"))


def chart29_release_eligibility(df, out):
    """29. Result release eligibility chart"""
    gates = ["Barcode", "Pages", "Scan", "Identity", "Eval", "Total", "QA", "AI", "Human", "Recheck"]
    gate_cols = [f"Gate_{g}" for g in gates]
    pass_rates = [(df[c].sum() / len(df) * 100) for c in gate_cols]
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = [PALETTE[2] if p > 90 else PALETTE[3] if p > 75 else PALETTE[1] for p in pass_rates]
    bars = ax.bar(gates, pass_rates, color=colors, edgecolor="white")
    ax.set_ylabel("Pass Rate (%)")
    ax.set_title("Result Release Gate — Individual Checkpoint Pass Rates", fontweight="bold")
    ax.axhline(100, ls=":", color="gray", lw=0.8)
    for b, v in zip(bars, pass_rates):
        ax.text(b.get_x()+b.get_width()/2, v+0.5, f"{v:.1f}%", ha="center", fontsize=7)
    ax.annotate(DISCLAIMER, xy=(0.5, -0.15), xycoords="axes fraction", ha="center", fontsize=7, color="gray")
    save(fig, os.path.join(out, "29_release_eligibility.png"))


def chart30_reeval_rate_comparison(df, out):
    """30. Student-initiated re-evaluation rate: baseline vs proposed"""
    base_rate = df["Baseline_Student_Reeval_Request"].mean() * 100
    prop_rate = df["Proposed_Student_Reeval_Request"].mean() * 100
    fig, ax = plt.subplots(figsize=(6, 5))
    bars = ax.bar(["Baseline\n(No DAS-IRAS)", "Proposed\n(DAS-IRAS)"],
                   [base_rate, prop_rate],
                   color=[PALETTE[1], PALETTE[2]], edgecolor="white", width=0.5)
    for b in bars:
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.2,
                f"{b.get_height():.2f}%", ha="center", fontweight="bold")
    ax.set_ylabel("Student Re-evaluation Request Rate (%)")
    ax.set_title("Student-Initiated Re-evaluation Rate\nBaseline vs DAS-IRAS (Simulated)", fontweight="bold")
    reduction = (1 - prop_rate / max(base_rate, 0.01)) * 100
    ax.annotate(f"Simulated reduction: {reduction:.0f}%",
                xy=(0.5, 0.85), xycoords="axes fraction", ha="center", fontsize=11,
                fontweight="bold", color=PALETTE[2])
    ax.annotate(DISCLAIMER, xy=(0.5, -0.18), xycoords="axes fraction", ha="center", fontsize=7, color="gray")
    save(fig, os.path.join(out, "30_reeval_rate_comparison.png"))
    return base_rate, prop_rate, reduction


def chart31_defects_prevented(df, out):
    """31. Defects prevented before result release"""
    any_defect = ((df["Scan_Quality_Score"] < 0.50) | (df["Missing_Pages"] > 0) |
                  (df["Cropped_Pages"] > 0) | (df["Script_Mismatch"]) |
                  (df["Unchecked_Questions"] > 0) | (df["Totalling_Error"]))
    prevented = (any_defect & ~df["Result_Release_Eligible"]).sum()
    escaped = (any_defect & df["Result_Release_Eligible"]).sum()
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.pie([prevented, escaped], labels=["Prevented\nBefore Release", "Escaped\nTo Student"],
           autopct="%1.1f%%", colors=[PALETTE[2], PALETTE[1]],
           wedgeprops=dict(edgecolor="white"), textprops={"fontsize": 10, "fontweight": "bold"})
    ax.set_title("Defects Prevented Before Result Release\nby DAS-IRAS", fontweight="bold")
    ax.annotate(DISCLAIMER, xy=(0.5, -0.05), xycoords="axes fraction", ha="center", fontsize=7, color="gray")
    save(fig, os.path.join(out, "31_defects_prevented.png"))


def chart32_set_readiness_dashboard(df, out):
    """32. Set-level result release readiness dashboard"""
    g = df.groupby(["Subject", "Set_ID"]).agg(
        total=("Script_ID", "count"),
        eligible=("Result_Release_Eligible", "sum"),
        quarantined=("Defect_Quarantined", "sum"),
    ).reset_index()
    g["readiness_pct"] = (g["eligible"] / g["total"] * 100).round(1)
    g["status"] = g["readiness_pct"].apply(lambda x: "GREEN" if x >= 95 else ("AMBER" if x >= 80 else "RED"))
    g["label"] = g["Subject"].str[:4] + "-" + g["Set_ID"]
    g = g.sort_values("readiness_pct")

    fig, ax = plt.subplots(figsize=(12, max(6, len(g)*0.22)))
    color_map = {"GREEN": "#22C55E", "AMBER": "#F59E0B", "RED": "#EF4444"}
    colors = [color_map[s] for s in g["status"]]
    bars = ax.barh(g["label"], g["readiness_pct"], color=colors, edgecolor="white", height=0.6)
    ax.axvline(95, ls="--", color="#22C55E", lw=1, label="GREEN threshold (95%)")
    ax.axvline(80, ls="--", color="#F59E0B", lw=1, label="AMBER threshold (80%)")
    ax.set_xlabel("Release Readiness (%)")
    ax.set_title("Set-Level Result Release Readiness Dashboard", fontweight="bold")
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.05, 0.5))
    ax.set_xlim(0, 105)
    ax.tick_params(axis="y", labelsize=6)
    ax.annotate(DISCLAIMER, xy=(0.5, -0.08), xycoords="axes fraction", ha="center", fontsize=7, color="gray")
    save(fig, os.path.join(out, "32_set_readiness_dashboard.png"))


# ═══════════════════════════════════════════════════════════════════════
# Statistical summary
# ═══════════════════════════════════════════════════════════════════════
def compute_statistics(df: pd.DataFrame) -> dict:
    n = len(df)
    any_defect = ((df["Scan_Quality_Score"] < 0.50) | (df["Missing_Pages"] > 0) |
                  (df["Cropped_Pages"] > 0) | (df["Script_Mismatch"]) |
                  (df["Unchecked_Questions"] > 0) | (df["Totalling_Error"]))
    total_defective = int(any_defect.sum())
    detected_pre = int((any_defect & ~df["Result_Release_Eligible"]).sum())

    return {
        "total_scripts": n,
        "release_eligible": int(df["Result_Release_Eligible"].sum()),
        "release_eligible_pct": round(df["Result_Release_Eligible"].mean()*100, 2),
        "total_defective": total_defective,
        "defect_rate_pct": round(total_defective/n*100, 2),
        "defects_caught_pre_release": detected_pre,
        "defect_detection_rate_pct": round(detected_pre/max(total_defective,1)*100, 2),
        "defect_escape_rate_pct": round((total_defective - detected_pre)/max(total_defective,1)*100, 2),
        "quarantined": int(df["Defect_Quarantined"].sum()),
        "reeval_required": int(df["Reevaluation_Required"].sum()),
        "reeval_completed": int(df["Reevaluation_Completed"].sum()),
        "baseline_reeval_requests": int(df["Baseline_Student_Reeval_Request"].sum()),
        "proposed_reeval_requests": int(df["Proposed_Student_Reeval_Request"].sum()),
        "reeval_reduction_pct": round(
            (1 - df["Proposed_Student_Reeval_Request"].sum() /
             max(df["Baseline_Student_Reeval_Request"].sum(), 1)) * 100, 1),
        "avg_resolution_time_hr": round(df.loc[df["Resolution_Time_Hours"]>0, "Resolution_Time_Hours"].mean(), 1),
        "scan_quality_mean": round(df["Scan_Quality_Score"].mean(), 4),
        "barcode_valid_pct": round((df["Barcode_Status"]=="VALID").mean()*100, 2),
        "totalling_error_pct": round(df["Totalling_Error"].mean()*100, 2),
        "payment_failure_pct": round(df["Payment_Failure"].mean()*100, 2),
    }


# ═══════════════════════════════════════════════════════════════════════
# main
# ═══════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser(description="DAS-IRAS Analysis Engine")
    ap.add_argument("--data", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                    "datasets", "das_iras_dataset.csv"))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                   "outputs_das_iras"))
    a = ap.parse_args()

    print("═" * 60)
    print("DAS-IRAS Analysis & Visualization Engine")
    print("═" * 60)

    df = pd.read_csv(a.data)
    os.makedirs(a.out, exist_ok=True)
    print(f"Loaded {len(df)} scripts from {a.data}\n")

    # Evaluator summary
    from das_iras_dataset import evaluator_summary
    ev = evaluator_summary(df)
    ev.to_csv(os.path.join(a.out, "evaluator_summary.csv"), index=False)

    # ── Generate all 32 charts ──
    print("Generating visualizations ...")
    issues = chart01_six_issue_frequency(df, a.out)
    chart02_six_issue_pie(df, a.out, issues)
    chart03_severity_pie(df, a.out)
    chart04_dpi_vs_legibility(df, a.out)
    chart05_barcode_confidence(df, a.out)
    chart06_barcode_by_scanner(df, a.out)
    chart07_page_defects(df, a.out)
    chart08_page_defects_by_batch(df, a.out)
    chart09_evaluator_workload(ev, a.out)
    chart10_assigned_vs_completed(ev, a.out)
    chart11_completion_rate_hist(ev, a.out)
    chart12_workload_vs_error(ev, a.out)
    chart13_evaluator_set_heatmap(df, a.out)
    chart14_unchecked_heatmap(df, a.out)
    chart15_step_marking(df, a.out)
    chart16_totalling_discrepancy(df, a.out)
    chart17_portal_load_vs_rt(df, a.out)
    chart18_portal_load_vs_failure(df, a.out)
    chart19_payment_failure(df, a.out)
    chart20_resolution_time(df, a.out)
    chart21_correlation_heatmap(df, a.out)
    chart22_ai_vs_human(df, a.out)
    chart23_quarantine_resolution(df, a.out)
    chart24_reeval_required(df, a.out)
    chart25_pre_vs_post_defects(df, a.out)
    baseline, proposed = chart26_baseline_vs_proposed(df, a.out)
    det_rate, esc_rate = chart27_defect_detection_rate(df, a.out)
    chart28_defect_escape_rate(df, a.out)
    chart29_release_eligibility(df, a.out)
    base_r, prop_r, reduction = chart30_reeval_rate_comparison(df, a.out)
    chart31_defects_prevented(df, a.out)
    chart32_set_readiness_dashboard(df, a.out)

    # ── Statistics ──
    stats_dict = compute_statistics(df)
    stats_path = os.path.join(a.out, "statistics_summary.json")
    with open(stats_path, "w") as f:
        json.dump(stats_dict, f, indent=2)
    print(f"\n  ✓ statistics_summary.json")

    # ── Print key metrics ──
    print("\n" + "═" * 60)
    print("KEY METRICS")
    print("═" * 60)
    for k, v in stats_dict.items():
        print(f"  {k:40s} = {v}")

    print(f"\n  All {32} visualizations saved to {a.out}/")
    print("  DISCLAIMER: All data is synthetic and does not represent official CBSE statistics.")


if __name__ == "__main__":
    main()
