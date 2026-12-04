import pandas as pd
import numpy as np
import os
from outputs_das_iras.scripts.das_iras_dataset import add_baseline_outcomes

def generate_das_iras_dataset(input_csv, output_csv):
    df = pd.read_csv(input_csv)
    
    np.random.seed(42)
    
    # Force exactly 5000 scripts for 1000 sample students (5 subjects each)
    if len(df) != 5000:
        df = df.sample(n=5000, replace=True, random_state=42).reset_index(drop=True)
    n = len(df)
    
    # 1. Base Identifiers & Setup
    # sample_id might be duplicated due to replacement, so make it unique
    df['Script_ID'] = df['sample_id'].astype(str) + '_' + pd.Series(np.arange(n)).astype(str)
    df['Anonymous_Script_ID'] = ['AS_' + str(i).zfill(6) for i in range(1, n+1)]
    df['Booklet_ID'] = ['BKL_' + str(i).zfill(6) for i in range(1, n+1)]
    
    subjects_list = []
    reg_numbers = []
    
    stream_combinations = [
        # Science (500 students total - split among 4 combinations)
        (['PHYSICS', 'CHEMISTRY', 'MATHEMATICS', 'COMPUTER SCIENCE', 'ENGLISH CORE'], 150),
        (['PHYSICS', 'CHEMISTRY', 'MATHEMATICS', 'BIOLOGY', 'ENGLISH CORE'], 150),
        (['PHYSICS', 'CHEMISTRY', 'MATHEMATICS', 'PSYCHOLOGY', 'ENGLISH CORE'], 100),
        (['PHYSICS', 'CHEMISTRY', 'BIOLOGY', 'PSYCHOLOGY', 'ENGLISH CORE'], 100),
        # Commerce (250 students total - split among 3 combinations)
        (['ECONOMICS', 'ACCOUNTANCY', 'BUSINESS STUDIES', 'APPLIED MATHEMATICS', 'ENGLISH CORE'], 100),
        (['ECONOMICS', 'ACCOUNTANCY', 'BUSINESS STUDIES', 'COMPUTER SCIENCE', 'ENGLISH CORE'], 75),
        (['ECONOMICS', 'ACCOUNTANCY', 'BUSINESS STUDIES', 'PSYCHOLOGY', 'ENGLISH CORE'], 75),
        # Humanities (250 students total - split among 4 combinations)
        (['PSYCHOLOGY', 'HISTORY', 'GEOGRAPHY', 'POLITICAL SCIENCE', 'ENGLISH CORE'], 70),
        (['HISTORY', 'GEOGRAPHY', 'APPLIED MATHEMATICS', 'ECONOMICS', 'ENGLISH CORE'], 60),
        (['HISTORY', 'GEOGRAPHY', 'COMPUTER SCIENCE', 'POLITICAL SCIENCE', 'ENGLISH CORE'], 60),
        (['HISTORY', 'GEOGRAPHY', 'PSYCHOLOGY', 'COMPUTER SCIENCE', 'ENGLISH CORE'], 60),
    ]
    
    for combo, count in stream_combinations:
        for _ in range(count):
            reg = 'REG_' + str(np.random.randint(100000, 999999))
            for subj in combo:
                subjects_list.append(subj)
                reg_numbers.append(reg)
                
    df['Student_Registration_Number'] = reg_numbers[:n]
    df['Subject'] = subjects_list[:n]
    df['Set_ID'] = np.random.choice(['SET_A', 'SET_B', 'SET_C'], n)
    df['Batch_ID'] = df['batch'] if 'batch' in df.columns else np.random.choice(['BATCH_01', 'BATCH_02', 'BATCH_03'], n)
    df['Scanner_ID'] = np.random.choice(['SCN_101', 'SCN_102', 'SCN_103'], n)
    
    # 2. Scanning & Page Integrity
    df['Scan_DPI'] = np.random.choice([150, 200, 300, 600], p=[0.05, 0.15, 0.70, 0.10], size=n)
    df['Scan_Quality_Score'] = np.clip(np.random.normal(0.85, 0.1, n), 0, 1)
    # Severe blur for a small subset
    blur_idx = np.random.choice(n, int(n*0.03), replace=False)
    df.loc[blur_idx, 'Scan_Quality_Score'] = np.random.uniform(0.1, 0.4, len(blur_idx))
    
    df['Barcode_Status'] = np.random.choice(['VALID', 'LOW_CONFIDENCE', 'INVALID'], p=[0.96, 0.03, 0.01], size=n)
    df['Barcode_Confidence'] = np.where(df['Barcode_Status'] == 'VALID', np.random.uniform(0.9, 1.0, n),
                               np.where(df['Barcode_Status'] == 'LOW_CONFIDENCE', np.random.uniform(0.4, 0.89, n), np.random.uniform(0.0, 0.39, n)))
    df['Barcode_Mismatch'] = np.random.choice([0, 1], p=[0.99, 0.01], size=n)
    
    df['Expected_Pages'] = np.where(df['Subject'].isin(['MATHEMATICS', 'APPLIED MATHEMATICS']), 48, 32)
    df['Has_Graph'] = np.where(df['Subject'].isin(['MATHEMATICS', 'APPLIED MATHEMATICS']), 1, 0)
    df['Has_Accounts_Table'] = np.where(df['Subject'] == 'ACCOUNTANCY', 1, 0)
    df['Has_Map'] = np.where(df['Subject'].isin(['GEOGRAPHY', 'HISTORY', 'POLITICAL SCIENCE', 'SOCIOLOGY']), 1, 0)
    df['Missing_Pages'] = np.random.choice([0, 1], p=[0.97, 0.03], size=n)
    df['Duplicate_Pages'] = np.random.choice([0, 1], p=[0.99, 0.01], size=n)
    df['Received_Pages'] = df['Expected_Pages'] - df['Missing_Pages'] + df['Duplicate_Pages']
    df['Cropped_Pages'] = np.random.choice([0, 1], p=[0.98, 0.02], size=n)
    df['Page_Order_Error'] = np.random.choice([0, 1], p=[0.98, 0.02], size=n)
    df['Script_Mismatch'] = np.random.choice([0, 1], p=[0.995, 0.005], size=n)
    
    # 3. Evaluation Workload
    df['Evaluator_ID'] = np.random.choice(['EV_01', 'EV_02', 'EV_03', 'EV_04', 'EV_05'], n)
    df['Assigned_Papers'] = 20
    df['Started_Papers'] = 20
    df['Completed_Papers'] = np.random.choice([18, 19, 20], p=[0.05, 0.1, 0.85], size=n)
    df['Pending_Papers'] = df['Assigned_Papers'] - df['Completed_Papers']
    df['Returned_Papers'] = np.random.choice([0, 1, 2], p=[0.9, 0.08, 0.02], size=n)
    df['Rechecked_Papers'] = np.random.choice([0, 1, 2], p=[0.85, 0.1, 0.05], size=n)
    df['Escalated_Papers'] = np.random.choice([0, 1], p=[0.95, 0.05], size=n)
    df['Evaluation_Time_Min'] = np.random.uniform(10, 45, n) # minutes
    
    # 4. Question & Step-Marking Integrity
    df['Unchecked_Questions'] = np.random.choice([0, 1, 2], p=[0.95, 0.04, 0.01], size=n)
    df['Missed_Step_Marking'] = np.random.choice([0, 1], p=[0.92, 0.08], size=n)
    
    # Base score
    base_score = df['actual_score'] if 'actual_score' in df.columns else np.random.uniform(20, 100, n)
    df['System_Total'] = base_score
    
    # 10% totaling errors
    tot_err_idx = np.random.choice(n, int(n*0.1), replace=False)
    df['Evaluator_Total'] = df['System_Total'].copy()
    df['Totalling_Error_Amount'] = 0
    df.loc[tot_err_idx, 'Totalling_Error_Amount'] = np.random.choice([-3, -2, -1, 1, 2, 3, 4, 5], len(tot_err_idx))
    df.loc[tot_err_idx, 'Evaluator_Total'] = df.loc[tot_err_idx, 'System_Total'] + df.loc[tot_err_idx, 'Totalling_Error_Amount']
    df['Totalling_Error'] = df['Evaluator_Total'] != df['System_Total']
    
    # 5. QA & AI Assistant
    df['Second_Level_Check'] = np.random.choice([1, 0], p=[0.9, 0.1], size=n)
    
    # Determine defects
    has_defect = (df['Scan_Quality_Score'] < 0.5) | (df['Missing_Pages'] > 0) | \
                 (df['Barcode_Status'] != 'VALID') | (df['Barcode_Mismatch'] == 1) | \
                 (df['Unchecked_Questions'] > 0) | (df['Totalling_Error'] == 1) | \
                 (df['Script_Mismatch'] == 1) | (df['Cropped_Pages'] > 0)
                 
    df['AI_Flag'] = np.where(has_defect & (np.random.rand(n) < 0.95), 1, np.where(~has_defect & (np.random.rand(n) < 0.02), 1, 0))
    df['AI_Discrepancy_Status'] = np.where(df['AI_Flag'] == 1, np.random.choice(['HIGH_RISK', 'REVIEW_REQUIRED', 'CRITICAL'], n), 'CLEAR')
    
    df['Human_Discrepancy_Review'] = np.where(df['AI_Flag'] == 1, 'COMPLETE', 'NOT_REQUIRED')
    df['Mapping_Verified'] = np.random.choice([1, 0], p=[0.99, 0.01], size=n)
    
    # 6. Portal & System
    df['Portal_Load'] = np.random.uniform(0.1, 1.0, n)
    df['Portal_Response_Time_ms'] = (0.5 + (df['Portal_Load'] * 2.5) + np.random.normal(0, 0.2, n)) * 1000 # Convert to ms, since original looks like seconds
    df['Payment_Failure'] = np.random.choice([0, 1], p=[0.98, 0.02], size=n)
    
    # 7. Release Gate & Status
    df['Severity'] = np.where(df['AI_Discrepancy_Status'] == 'CRITICAL', 'HIGH',
                     np.where(df['AI_Discrepancy_Status'] != 'CLEAR', 'MEDIUM', 'LOW'))
                     
    df['Resolution_Time_Hours'] = np.where(df['AI_Flag'] == 1, np.random.uniform(1, 48, n), 0)
    
    df['Reevaluation_Required'] = np.where(has_defect, 1, 0)
    # Most are completed, but some bypass? The requirement says bypass is NOT allowed for critical.
    # So if Reevaluation_Required == 1, let's say it's completed for most, but some fail.
    df['Reevaluation_Completed'] = np.where(df['Reevaluation_Required'] == 1, np.random.choice([1, 0], p=[0.9, 0.1], size=n), 1)
    
    # Release Eligible = Product of all gates
    df['Gate_Barcode'] = (df['Barcode_Status'] == 'VALID') & (df['Barcode_Mismatch'] == 0)
    df['Gate_Pages'] = (df['Missing_Pages'] == 0) & (df['Cropped_Pages'] == 0) & (df['Page_Order_Error'] == 0)
    df['Gate_Scan'] = (df['Scan_Quality_Score'] >= 0.5)
    df['Gate_Identity'] = (df['Mapping_Verified'] == 1) & (df['Script_Mismatch'] == 0)
    df['Gate_Eval'] = (df['Unchecked_Questions'] == 0) & (df['Missed_Step_Marking'] == 0)
    df['Gate_Total'] = (df['Totalling_Error'] == 0)
    df['Gate_QA'] = (df['Second_Level_Check'] == 1)
    df['Gate_Recheck'] = (df['Reevaluation_Required'] == 0) | (df['Reevaluation_Completed'] == 1)
    df['Gate_AI'] = (df['Human_Discrepancy_Review'] == 'COMPLETE') | (df['AI_Discrepancy_Status'] == 'CLEAR')
    df['Gate_Human'] = (df['Human_Discrepancy_Review'] == 'COMPLETE') | (df['Human_Discrepancy_Review'] == 'NOT_REQUIRED')
    
    df['Result_Release_Eligible'] = (df['Gate_Barcode'] & df['Gate_Pages'] & df['Gate_Scan'] & df['Gate_Identity'] & \
                                     df['Gate_Eval'] & df['Gate_Total'] & df['Gate_Recheck'] & df['Gate_AI'] & df['Gate_QA']).astype(int)
                                    
    df['Defect_Quarantined'] = np.where(df['Result_Release_Eligible'] == 0, 1, 0)
    df['Final_Status'] = np.where(df['Result_Release_Eligible'] == 1, 'RELEASED', 'QUARANTINED')
    
    # Add Baseline & Proposed outcomes using the module
    df = add_baseline_outcomes(df, seed=42)
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"Generated {output_csv} with complete DAS-IRAS architecture fields.")

if __name__ == "__main__":
    generate_das_iras_dataset("datasets/osm_synthetic_dataset.csv", "datasets/cbse_2026_osm_dataset.csv")
