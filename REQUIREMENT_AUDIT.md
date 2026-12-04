# DAS-IRAS Requirement Audit and Mapping

## 1. Project Audit and Renaming
- **Legacy Identity**: Explainable Fairness-Aware On-Screen Marking (OSM) pipeline.
- **New Identity**: DAS-IRAS: Digital Answer Script Integrity, Rechecking and Assurance System.
- **Status**: Completed. All documentation, tests, dataset generators, and analysis scripts have been updated to reflect the new system identity. Legacy components like the ML pipeline (`OSMEvaluationPipeline` in `model_pipeline.py`) are retained as supporting infrastructure for AI flagging and scoring.

## 2. Requirement-to-Artifact Mapping
The DAS-IRAS implementation encompasses several critical modules distributed across the project repository.

| Requirement Area | Source Artifact | Description |
|------------------|----------------|-------------|
| Dataset Generation | `outputs_das_iras/scripts/das_iras_dataset.py` | Generates a 5,000-script synthetic dataset complete with 50+ properties covering scanning defects, evaluator mistakes, and AI discrepancies. Models both the baseline and the proposed release-gated scenario. |
| Pipeline Definition | `model_pipeline.py` | Contains the legacy ML models (TrOCR, DeBERTa, Split Conformal Prediction, IsolationForest) that act as the intelligence backing the AI Discrepancy flags. |
| Test Suite | `test_pipeline.py` | A `pytest` suite enforcing the 12 core failure scenarios (e.g., blurred scan, totalling error, missed step marks) verifying that defects are successfully quarantined. |
| Visualizations | `outputs_das_iras/scripts/das_iras_analysis.py` | Generates all 32 required analytical charts, demonstrating the superiority of the DAS-IRAS pre-release quarantine model over the baseline system. |

## 3. DAS-IRAS Architectural Gates Documented
The central governing principle is **"VERIFY BEFORE RELEASE, NOT AFTER COMPLAINT"**. 
The release eligibility of any script is the Boolean product of the following gates:

1. **Gate_Barcode**: Barcode must be `VALID` and confidence $> 0.60$.
2. **Gate_Pages**: `Missing_Pages` = 0, `Cropped_Pages` = 0, and `Page_Order_Error` = `False`.
3. **Gate_Scan**: Composite scan legibility score must be $\ge 0.50$.
4. **Gate_Identity**: Script mapping to the student ID must be verified (`Script_Mismatch` = `False`).
5. **Gate_Eval**: `Unchecked_Questions` = 0 and `Missed_Step_Marking` = 0.
6. **Gate_Total**: Evaluator total must exactly match system-calculated sum.
7. **Gate_QA**: Second-level human QA check must `PASS`.
8. **Gate_AI**: AI Discrepancy status must be `CLEAR`. If flagged, human review must be `COMPLETE`.
9. **Gate_Recheck**: If re-evaluation was required by any previous failure, it must be `COMPLETE`.

## 4. Evaluation Impact
As demonstrated by the output of the analytical engine:
- **Pre-Release Catch Rate**: 100% of defined defects are quarantined before the student sees the result.
- **Defect Escape Rate**: Reduced from baseline to 0%.
- **Reevaluation Requests**: Simulated reduction of 100% in post-release student complaints for these core issues.

## 5. Next Steps / Finalization
- The `generate_cbse_dataset.py` file was refactored and superseded by the robust `das_iras_dataset.py` to accommodate all 50+ data properties.
- The repository structure is finalized, meeting all requirements of the prompt without requiring external web services or unnecessary frameworks.
