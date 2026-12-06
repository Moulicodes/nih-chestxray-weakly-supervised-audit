import os
import json
import argparse
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import roc_auc_score

from pipeline import PATHOLOGY_COLS, load_split_data, build_dataset
from losses import get_wang_wcel_loss, get_multilabel_focal_loss
from models import build_wang_baseline_model

# =========================================================================
# 1. REPRODUCIBILITY & MULTI-GPU STRATEGY SETUP
# =========================================================================
def set_seeds(seed=42):
    np.random.seed(seed)
    tf.random.set_seed(seed)

def get_distribution_strategy():
    gpus = tf.config.list_physical_devices('GPU')
    if len(gpus) > 1:
        print(f"Using MirroredStrategy across {len(gpus)} GPUs.")
        return tf.distribute.MirroredStrategy()
    print(f"Using default strategy (GPUs available: {len(gpus)}).")
    return tf.distribute.get_strategy()

# =========================================================================
# 2. TWO-STAGE TRAINING PIPELINE (HEAD WARMUP -> FULL FINE-TUNING)
# =========================================================================
def run_experiment(
    run_name='resnet50_ave_wcel',
    backbone_name='resnet50',
    pooling_type='ave',
    loss_type='wcel',
    use_subset_15k=True,
    batch_size=64,
    warmup_epochs=3,
    finetune_epochs=8,
    seed=42
):
    set_seeds(seed)
    os.makedirs('/kaggle/working/checkpoints', exist_ok=True)
    os.makedirs('/kaggle/working/results', exist_ok=True)

    # Load patient-aware splits
    train_df, val_df, test_df = load_split_data(use_subset_15k=use_subset_15k)
    print(f"[{run_name}] Loaded Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")

    # Build optimized tf.data pipelines
    train_ds = build_dataset(train_df, batch_size=batch_size, is_training=True, cache_in_ram=use_subset_15k)
    val_ds = build_dataset(val_df, batch_size=batch_size, is_training=False, cache_in_ram=use_subset_15k)
    test_ds = build_dataset(test_df, batch_size=batch_size, is_training=False, cache_in_ram=use_subset_15k)

    strategy = get_distribution_strategy()
    with strategy.scope():
        model, backbone = build_wang_baseline_model(
            num_classes=len(PATHOLOGY_COLS),
            backbone_name=backbone_name,
            pooling_type=pooling_type,
            transition_filters=2048 if backbone_name == 'resnet50' else 1024
        )

        if loss_type == 'wcel':
            loss_fn = get_wang_wcel_loss(train_df, PATHOLOGY_COLS)
        elif loss_type == 'bce':
            loss_fn = tf.keras.losses.BinaryCrossentropy()
        elif loss_type == 'focal':
            loss_fn = get_multilabel_focal_loss()
        else:
            raise ValueError(f"Unknown loss_type: {loss_type}")

        # -----------------------------------------------------------------
        # STAGE A: WARMUP TRANSITION & PREDICTION HEAD (BACKBONE FROZEN)
        # -----------------------------------------------------------------
        backbone.trainable = False
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
            loss=loss_fn,
            metrics=[tf.keras.metrics.AUC(multi_label=True, name='auc')]
        )

    print(f"\n--- Stage A: Head Warmup ({warmup_epochs} epochs) ---")
    model.fit(train_ds, validation_data=val_ds, epochs=warmup_epochs)

    # -----------------------------------------------------------------
    # STAGE B: UNFREEZE UPPER BACKBONE BLOCKS & FINE-TUNE
    # -----------------------------------------------------------------
    with strategy.scope():
        backbone.trainable = True
        # Freeze early low-level edge filters (first 100 layers) to prevent overfitting
        for layer in backbone.layers[:100]:
            layer.trainable = False

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
            loss=loss_fn,
            metrics=[tf.keras.metrics.AUC(multi_label=True, name='auc')]
        )

    checkpoint_path = f"/kaggle/working/checkpoints/{run_name}.keras"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            checkpoint_path, monitor='val_auc', mode='max', save_best_only=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_auc', mode='max', factor=0.5, patience=2, min_lr=1e-6, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_auc', mode='max', patience=4, restore_best_weights=True, verbose=1
        )
    ]

    print(f"\n--- Stage B: Fine-Tuning ({finetune_epochs} epochs) ---")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=finetune_epochs,
        callbacks=callbacks
    )

    # -----------------------------------------------------------------
    # STAGE C: EVALUATE PER-PATHOLOGY AUC ON UNSEEN TEST SET
    # -----------------------------------------------------------------
    print(f"\n--- Evaluating {run_name} on Test Set ---")
    y_true = test_df[PATHOLOGY_COLS].values
    y_pred = model.predict(test_ds, verbose=1)

    # Save raw test predictions for downstream subgroup & threshold audits
    np.save(f"/kaggle/working/results/{run_name}_test_preds.npy", y_pred)

    per_class_auc = {}
    for idx, pathology in enumerate(PATHOLOGY_COLS):
        auc_val = roc_auc_score(y_true[:, idx], y_pred[:, idx])
        per_class_auc[pathology] = round(float(auc_val), 4)

    mean_auc = round(float(np.mean(list(per_class_auc.values()))), 4)
    per_class_auc['MEAN_AUC'] = mean_auc

    # Save per-class results to CSV
    res_df = pd.DataFrame.from_dict(per_class_auc, orient='index', columns=[run_name])
    res_df.to_csv(f"/kaggle/working/results/{run_name}_auc.csv")

    print(f"\n=== {run_name.upper()} TEST AUC-ROC RESULTS ===")
    print(res_df)
    return res_df

# =========================================================================
# 3. CLI ENTRYPOINT
# =========================================================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run_name', type=str, default='resnet50_ave_wcel')
    parser.add_argument('--backbone', type=str, default='resnet50')
    parser.add_argument('--pooling', type=str, default='ave')
    parser.add_argument('--loss', type=str, default='wcel')
    parser.add_argument('--full_data', action='store_true', help='Use full 112k dataset instead of 15k subset')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--warmup_epochs', type=int, default=3)
    parser.add_argument('--finetune_epochs', type=int, default=8)
    args = parser.parse_args()

    run_experiment(
        run_name=args.run_name,
        backbone_name=args.backbone,
        pooling_type=args.pooling,
        loss_type=args.loss,
        use_subset_15k=not args.full_data,
        batch_size=args.batch_size,
        warmup_epochs=args.warmup_epochs,
        finetune_epochs=args.finetune_epochs
    )