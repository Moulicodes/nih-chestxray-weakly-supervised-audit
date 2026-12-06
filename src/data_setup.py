import os
import glob
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# =========================================================================
# 1. CONFIGURATION & REPRODUCIBILITY SEEDS
# =========================================================================
SEED = 42
np.random.seed(SEED)

# Create output directories in Kaggle's persistent working directory
os.makedirs('/kaggle/working/results', exist_ok=True)
os.makedirs('/kaggle/working/figures', exist_ok=True)

# Exact 14 thoracic pathologies (Wang et al., 2017 encodes 'No Finding' as all zeros)
PATHOLOGY_COLS = [
    'atelectasis', 'cardiomegaly', 'consolidation', 'edema', 'effusion',
    'emphysema', 'fibrosis', 'hernia', 'infiltration', 'mass',
    'nodule', 'pleural_thickening', 'pneumonia', 'pneumothorax'
]

# =========================================================================
# 2. LOAD METADATA & MAP IMAGE FILE PATHS
# =========================================================================
DATA_DIR = '/kaggle/input/datasets/nih-chest-xrays/data'
# Fallback path check in case Kaggle mounts under /kaggle/input/nih-chest-xrays
if not os.path.exists(DATA_DIR):
    DATA_DIR = '/kaggle/input/nih-chest-xrays'

df = pd.read_csv(os.path.join(DATA_DIR, 'Data_Entry_2017.csv'))

# Drop empty trailing column if present and standardize column names
df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
df.columns = [
    'img_idx', 'findings', 'follow_up', 'p_id', 'age',
    'gender', 'view_position', 'width', 'height', 'x', 'y'
]

# Map each image filename to its full directory path across images_001..images_012
all_image_paths = glob.glob(os.path.join(DATA_DIR, 'images_*', 'images', '*.png'))
path_map = {os.path.basename(p): p for p in all_image_paths}
df['file_path'] = df['img_idx'].map(path_map)

# Verify no missing image paths
missing_files = df['file_path'].isna().sum()
assert missing_files == 0, f"Error: {missing_files} image paths could not be resolved!"
print(f"Successfully mapped {len(df):,} total images from {df['p_id'].nunique():,} unique patients.")

# =========================================================================
# 3. MULTI-HOT TARGET ENCODING (ALL-ZERO VECTOR FOR 'NO FINDING')
# =========================================================================
df['findings_clean'] = df['findings'].str.lower().str.strip()

# Generate binary indicator columns for all 14 pathologies
for pathology in PATHOLOGY_COLS:
    df[pathology] = df['findings_clean'].apply(
        lambda text: 1 if pathology in text.split('|') else 0
    )

# Verify 'No Finding' rows have an all-zero vector across the 14 pathology columns
no_finding_mask = df['findings_clean'] == 'no finding'
assert (df.loc[no_finding_mask, PATHOLOGY_COLS].sum(axis=1) == 0).all(), \
    "Error: 'No Finding' rows must have all-zero pathology targets!"

# =========================================================================
# 4. PATIENT-AWARE TRAIN / VAL / TEST SPLIT (70% / 10% / 20%)
# =========================================================================
# Step 4a: Hold out 20% of unique patients for the unseen Test set
gss_test = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
train_val_idx, test_idx = next(gss_test.split(df, groups=df['p_id']))

df_train_val = df.iloc[train_val_idx].copy()

# Step 4b: Split remaining 80% into 70% Train and 10% Val (0.10 / 0.80 = 0.125)
gss_val = GroupShuffleSplit(n_splits=1, test_size=0.125, random_state=SEED)
train_sub_idx, val_sub_idx = next(gss_val.split(df_train_val, groups=df_train_val['p_id']))

train_idx = df_train_val.iloc[train_sub_idx].index
val_idx = df_train_val.iloc[val_sub_idx].index

# Assign split labels
df['split'] = 'unassigned'
df.loc[train_idx, 'split'] = 'train'
df.loc[val_idx, 'split'] = 'val'
df.loc[test_idx, 'split'] = 'test'

# Strict leakage check: verify zero overlap of Patient IDs across splits
train_pids = set(df[df['split'] == 'train']['p_id'])
val_pids = set(df[df['split'] == 'val']['p_id'])
test_pids = set(df[df['split'] == 'test']['p_id'])

assert len(train_pids & val_pids) == 0, "LEAKAGE: Train and Val share patients!"
assert len(train_pids & test_pids) == 0, "LEAKAGE: Train and Test share patients!"
assert len(val_pids & test_pids) == 0, "LEAKAGE: Val and Test share patients!"
print("Leakage Check Passed: 0 overlapping patients across Train, Val, and Test.")

# =========================================================================
# 5. CREATE FAST-PROTOTYPING SUBSET (~15,000 IMAGES)
# =========================================================================
# Sample ~13.5% of unique patients proportionally across splits (~15k images total)
# so rapid ablation experiments cache cleanly in RAM and run in seconds per epoch.
TARGET_TOTAL_IMAGES = 15000
sample_fraction = TARGET_TOTAL_IMAGES / len(df)

sampled_pids = []
for split_name in ['train', 'val', 'test']:
    split_pids = df[df['split'] == split_name]['p_id'].unique()
    n_sample = int(len(split_pids) * sample_fraction)
    chosen = np.random.choice(split_pids, size=n_sample, replace=False)
    sampled_pids.extend(chosen)

df['is_subset_15k'] = df['p_id'].isin(sampled_pids)

# Save full split metadata to disk for reproducibility and GitHub documentation
df[['img_idx', 'p_id', 'age', 'gender', 'view_position', 'split', 'is_subset_15k'] + PATHOLOGY_COLS].to_csv(
    '/kaggle/working/results/splits_metadata.csv', index=False
)

# =========================================================================
# 6. PRINT SUMMARY REPORT
# =========================================================================
print("\n=== FULL DATASET SPLIT SUMMARY ===")
for s in ['train', 'val', 'test']:
    sub = df[df['split'] == s]
    print(f"{s.upper():<5} | Images: {len(sub):>6,} | Unique Patients: {sub['p_id'].nunique():>5,}")

print("\n=== 15K FAST-PROTOTYPING SUBSET SUMMARY ===")
df_sub = df[df['is_subset_15k']]
for s in ['train', 'val', 'test']:
    sub = df_sub[df_sub['split'] == s]
    print(f"{s.upper():<5} | Images: {len(sub):>6,} | Unique Patients: {sub['p_id'].nunique():>5,}")

print("\n=== RARE CLASS CHECK IN 15K SUBSET (POSITIVE COUNTS) ===")
print(pd.DataFrame({
    'Train_15k': df_sub[df_sub['split'] == 'train'][PATHOLOGY_COLS].sum(),
    'Val_15k': df_sub[df_sub['split'] == 'val'][PATHOLOGY_COLS].sum(),
    'Test_15k': df_sub[df_sub['split'] == 'test'][PATHOLOGY_COLS].sum(),
}))