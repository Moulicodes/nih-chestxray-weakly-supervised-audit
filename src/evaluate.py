import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix

from pipeline import PATHOLOGY_COLS

# =========================================================================
# 1. PATH RESOLVER FOR SAVED INPUT ARTIFACTS
# =========================================================================
def find_saved_file(filename):
    """Searches /kaggle/input and /kaggle/working for saved CSV/NPY artifacts."""
    candidates = glob.glob(f"/kaggle/input/**/{filename}", recursive=True) + \
                 glob.glob(f"/kaggle/working/**/{filename}", recursive=True)
    if not candidates:
        raise FileNotFoundError(f"Could not locate {filename} in /kaggle/input or /kaggle/working.")
    return candidates[0]

# =========================================================================
# 2. MERGE BENCHMARK & ABLATION AUC TABLES
# =========================================================================
def build_benchmark_comparison_table(output_csv='/kaggle/working/results/benchmark_auc_table.csv'):
    run_names = [
        'resnet50_ave_wcel',     # Wang et al. (2017) faithful replication baseline
        'resnet50_max_wcel',     # Ablation 1A: Global Max Pooling
        'resnet50_lse_wcel',     # Ablation 1B: Log-Sum-Exp Pooling
        'resnet50_ave_focal',    # Ablation 2: Multi-Label Focal Loss
        'densenet121_ave_wcel'   # Ablation 3: DenseNet-121 backbone
    ]

    dfs = []
    for run in run_names:
        csv_path = find_saved_file(f"{run}_auc.csv")
        df_run = pd.read_csv(csv_path, index_col=0)
        dfs.append(df_run)

    merged = pd.concat(dfs, axis=1)
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    merged.to_csv(output_csv)
    print("\n=== UNIFIED BENCHMARK & ABLATION COMPARISON TABLE ===")
    print(merged)
    return merged

# =========================================================================
# 3. BOOTSTRAP 95% CONFIDENCE INTERVALS & YOUDEN'S J THRESHOLDS
# =========================================================================
def compute_bootstrap_ci_and_thresholds(y_true, y_pred, n_bootstraps=1000, seed=42):
    rng = np.random.RandomState(seed)
    n_samples = len(y_true)
    records = []

    for idx, pathology in enumerate(PATHOLOGY_COLS):
        yt = y_true[:, idx]
        yp = y_pred[:, idx]
        base_auc = roc_auc_score(yt, yp)

        # Bootstrap resampling for 95% CI
        boot_aucs = []
        for _ in range(n_bootstraps):
            indices = rng.randint(0, n_samples, n_samples)
            if len(np.unique(yt[indices])) < 2:
                continue
            boot_aucs.append(roc_auc_score(yt[indices], yp[indices]))

        ci_lower = np.percentile(boot_aucs, 2.5)
        ci_upper = np.percentile(boot_aucs, 97.5)

        # Optimal threshold via Youden's J = Sensitivity + Specificity - 1
        fpr, tpr, thresholds = roc_curve(yt, yp)
        youden_j = tpr - fpr
        best_idx = np.argmax(youden_j)
        opt_thresh = thresholds[best_idx]

        y_bin = (yp >= opt_thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(yt, y_bin).ravel()
        sens = tp / (tp + fn + 1e-8)
        spec = tn / (tn + fp + 1e-8)

        records.append({
            'Pathology': pathology,
            'Test_AUC': round(base_auc, 4),
            '95%_CI': f"[{ci_lower:.4f}, {ci_upper:.4f}]",
            'Optimal_Threshold': round(float(opt_thresh), 4),
            'Sensitivity': round(float(sens), 4),
            'Specificity': round(float(spec), 4)
        })

    return pd.DataFrame(records)

# =========================================================================
# 4. EPIDEMIOLOGICAL SUBGROUP FAIRNESS AUDIT (VIEW, SEX, AGE)
# =========================================================================
def run_subgroup_audit(test_df, y_pred, output_csv='/kaggle/working/results/subgroup_audit_metrics.csv'):
    y_true = test_df[PATHOLOGY_COLS].values

    # Define clinical subgroups
    test_df = test_df.copy()
    test_df['age_group'] = pd.cut(
        test_df['age'], bins=[0, 40, 65, 120], labels=['<40', '40-65', '>65']
    )

    subgroups = {
        'View: PA (Standing)': test_df['view_position'] == 'PA',
        'View: AP (Portable/ICU)': test_df['view_position'] == 'AP',
        'Sex: Male': test_df['gender'] == 'M',
        'Sex: Female': test_df['gender'] == 'F',
        'Age: <40': test_df['age_group'] == '<40',
        'Age: 40-65': test_df['age_group'] == '40-65',
        'Age: >65': test_df['age_group'] == '>65'
    }

    audit_rows = []
    for group_name, mask in subgroups.items():
        mask_arr = mask.values
        yt_sub = y_true[mask_arr]
        yp_sub = y_pred[mask_arr]

        valid_aucs = []
        for idx in range(len(PATHOLOGY_COLS)):
            if len(np.unique(yt_sub[:, idx])) == 2:
                valid_aucs.append(roc_auc_score(yt_sub[:, idx], yp_sub[:, idx]))

        audit_rows.append({
            'Subgroup': group_name,
            'Sample_Count': int(mask_arr.sum()),
            'Positive_Rate_%': round(float((yt_sub.sum(axis=1) > 0).mean() * 100), 2),
            'Mean_Macro_AUC': round(float(np.mean(valid_aucs)), 4)
        })

    audit_df = pd.DataFrame(audit_rows)
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    audit_df.to_csv(output_csv, index=False)
    print("\n=== EPIDEMIOLOGICAL SUBGROUP FAIRNESS AUDIT ===")
    print(audit_df)
    return audit_df

# =========================================================================
# 5. PUBLICATION FIGURES: 14-CLASS ROC CURVES & SUBGROUP FAIRNESS BAR CHART
# =========================================================================
def generate_evaluation_figures(test_df, y_pred, audit_df):
    os.makedirs('/kaggle/working/figures', exist_ok=True)
    y_true = test_df[PATHOLOGY_COLS].values

    # Figure 1: Multi-Class ROC Curves
    plt.figure(figsize=(10, 8), dpi=300)
    for idx, pathology in enumerate(PATHOLOGY_COLS):
        fpr, tpr, _ = roc_curve(y_true[:, idx], y_pred[:, idx])
        auc_val = roc_auc_score(y_true[:, idx], y_pred[:, idx])
        plt.plot(fpr, tpr, lw=1.6, label=f"{pathology} (AUC = {auc_val:.3f})")

    plt.plot([0, 1], [0, 1], 'k--', lw=1.2, label='Random Classifier (AUC = 0.500)')
    plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=11)
    plt.ylabel('True Positive Rate (Sensitivity)', fontsize=11)
    plt.title('Test ROC Curves Across All 14 Thoracic Pathologies (ResNet-50 + W-CEL)', fontsize=12, fontweight='bold')
    plt.legend(loc='lower right', fontsize=8.5, ncol=2)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig('/kaggle/working/figures/roc_curves_14_classes.png')
    plt.close()

    # Figure 2: Subgroup Fairness Comparison
    plt.figure(figsize=(9, 5), dpi=300)
    colors = ['#2b5c8f', '#d95f02', '#1b9e77', '#7570b3', '#66a61e', '#e6ab02', '#a6761d']
    bars = plt.barh(audit_df['Subgroup'][::-1], audit_df['Mean_Macro_AUC'][::-1], color=colors[::-1])
    plt.xlim(0.55, 0.85)
    plt.xlabel('Mean Macro AUC-ROC', fontsize=11)
    plt.title('Epidemiological Subgroup Audit: Performance Across View, Sex & Age', fontsize=12, fontweight='bold')
    for bar in bars:
        w = bar.get_width()
        plt.text(w + 0.004, bar.get_y() + bar.get_height()/2, f"{w:.4f}", va='center', fontsize=9.5)
    plt.grid(axis='x', alpha=0.25)
    plt.tight_layout()
    plt.savefig('/kaggle/working/figures/subgroup_fairness_audit.png')
    plt.close()
    print("Saved publication figures to /kaggle/working/figures/.")

# =========================================================================
# 6. MAIN AUDIT EXECUTION
# =========================================================================
if __name__ == '__main__':
    splits_path = find_saved_file('splits_metadata.csv')
    preds_path = find_saved_file('resnet50_ave_wcel_test_preds.npy')

    df = pd.read_csv(splits_path)
    test_df = df[(df['is_subset_15k'] == True) & (df['split'] == 'test')].reset_index(drop=True)
    y_pred = np.load(preds_path)

    build_benchmark_comparison_table()
    ci_df = compute_bootstrap_ci_and_thresholds(test_df[PATHOLOGY_COLS].values, y_pred)
    ci_df.to_csv('/kaggle/working/results/baseline_bootstrap_ci_thresholds.csv', index=False)
    print("\n=== BOOTSTRAP 95% CIs & YOUDEN'S J CLINICAL THRESHOLDS ===")
    print(ci_df)

    audit_df = run_subgroup_audit(test_df, y_pred)
    generate_evaluation_figures(test_df, y_pred, audit_df)