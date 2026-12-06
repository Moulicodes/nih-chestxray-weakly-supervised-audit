import os
import glob
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from pipeline import PATHOLOGY_COLS, IMG_SIZE
from models import LogSumExpPooling2D

# =========================================================================
# 1. LOCATE SAVED MODEL & NIH DATASET FILES
# =========================================================================
def find_file(filename):
    candidates = glob.glob(f"/kaggle/input/**/{filename}", recursive=True) + \
                 glob.glob(f"/kaggle/working/**/{filename}", recursive=True)
    if not candidates:
        raise FileNotFoundError(f"Could not find {filename}")
    return candidates[0]

# =========================================================================
# 2. WANG ET AL. (2017) TRANSITION-LAYER HEATMAP GENERATOR
# =========================================================================
def build_cam_extractor(model):
    """
    Extracts spatial activations from 'transition_layer' (S x S x D) and
    weights from 'prediction_layer' (D x C), exactly matching Figure 4 of Wang et al.
    """
    transition_layer = model.get_layer('transition_layer')
    prediction_layer = model.get_layer('prediction_layer')
    pred_weights, _ = prediction_layer.get_weights()  # shape: (D, 14)

    cam_model = tf.keras.Model(
        inputs=model.input,
        outputs=[transition_layer.output, model.output]
    )
    return cam_model, pred_weights

def compute_disease_heatmap(cam_model, pred_weights, img_path, class_idx):
    """
    Computes normalized 224x224 localization heatmap for a target pathology index.
    """
    raw_bytes = tf.io.read_file(img_path)
    orig_img = tf.image.decode_png(raw_bytes, channels=3).numpy()
    resized = tf.image.resize(orig_img, IMG_SIZE)
    preprocessed = tf.keras.applications.resnet50.preprocess_input(tf.expand_dims(resized, 0))

    feature_maps, preds = cam_model(preprocessed, training=False)
    fmap = feature_maps[0].numpy()         # (7, 7, 2048)
    class_weights = pred_weights[:, class_idx]  # (2048,)

    # Weighted sum across transition channels
    cam = np.dot(fmap, class_weights)
    cam = np.maximum(cam, 0)  # ReLU to retain positive spatial evidence
    if cam.max() > 0:
        cam = cam / cam.max()

    heatmap_224 = cv2.resize(cam, IMG_SIZE)
    return resized.numpy().astype(np.uint8), heatmap_224, float(preds[0, class_idx])

# =========================================================================
# 3. BOUNDING BOX EXTRACTION & INTERSECTION-OVER-UNION (IOU) AUDIT
# =========================================================================
def heatmap_to_bbox(heatmap, threshold=0.5):
    """Thresholds normalized heatmap and extracts bounding box [x, y, w, h]."""
    binary_mask = (heatmap >= threshold).astype(np.uint8)
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return [0, 0, 0, 0]
    largest = max(contours, key=cv2.contourArea)
    return list(cv2.boundingRect(largest))

def compute_iou(boxA, boxB):
    """Computes IoU between two boxes formatted as [x, y, w, h]."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[0] + boxA[2], boxB[0] + boxB[2])
    yB = min(boxA[1] + boxA[3], boxB[1] + boxB[3])

    inter_area = max(0, xB - xA) * max(0, yB - yA)
    boxA_area = boxA[2] * boxA[3]
    boxB_area = boxB[2] * boxB[3]
    union_area = float(boxA_area + boxB_area - inter_area + 1e-8)
    return inter_area / union_area

def run_bbox_localization_audit(model_path, n_visual_samples=6):
    model = tf.keras.models.load_model(
        model_path,
        custom_objects={'LogSumExpPooling2D': LogSumExpPooling2D},
        compile=False
    )
    cam_model, pred_weights = build_cam_extractor(model)

    bbox_csv = find_file('BBox_list_2017.csv')
    splits_csv = find_file('splits_metadata.csv')

    bbox_df = pd.read_csv(bbox_csv)
    bbox_df = bbox_df.loc[:, ~bbox_df.columns.str.contains('^Unnamed')]
    bbox_df.columns = ['img_idx', 'label', 'x', 'y', 'w', 'h']
    bbox_df['label_clean'] = bbox_df['label'].str.lower().str.strip().replace({'infiltrate': 'infiltration'})

    # Filter to unseen test patients so localization audit has zero data leakage
    splits_df = pd.read_csv(splits_csv)
    test_imgs = set(splits_df[splits_df['split'] == 'test']['img_idx'])
    test_bbox_df = bbox_df[bbox_df['img_idx'].isin(test_imgs)].reset_index(drop=True)

    # Map image file paths
    data_dir = '/kaggle/input/datasets/nih-chest-xrays/data'
    if not os.path.exists(data_dir):
        data_dir = '/kaggle/input/nih-chest-xrays'
    all_paths = glob.glob(os.path.join(data_dir, 'images_*', 'images', '*.png'))
    path_map = {os.path.basename(p): p for p in all_paths}

    iou_records = []
    visual_examples = []
    scale = 224.0 / 1024.0  # BBox coordinates in NIH CSV are on original 1024x1024 grid

    for _, row in test_bbox_df.iterrows():
        label = row['label_clean']
        if label not in PATHOLOGY_COLS or row['img_idx'] not in path_map:
            continue

        class_idx = PATHOLOGY_COLS.index(label)
        img_path = path_map[row['img_idx']]
        img_224, heatmap, prob = compute_disease_heatmap(cam_model, pred_weights, img_path, class_idx)

        gt_box = [row['x'] * scale, row['y'] * scale, row['w'] * scale, row['h'] * scale]
        pred_box = heatmap_to_bbox(heatmap, threshold=0.5)
        iou = compute_iou(gt_box, pred_box)

        iou_records.append({
            'img_idx': row['img_idx'],
            'Pathology': label,
            'Pred_Prob': round(prob, 4),
            'IoU': round(iou, 4),
            'Hit_IoU_0.1': int(iou >= 0.10),
            'Hit_IoU_0.25': int(iou >= 0.25)
        })

        if len(visual_examples) < n_visual_samples and iou >= 0.15:
            visual_examples.append((img_224, heatmap, gt_box, pred_box, label, prob, iou))

    iou_df = pd.DataFrame(iou_records)
    os.makedirs('/kaggle/working/results', exist_ok=True)
    iou_df.to_csv('/kaggle/working/results/bbox_localization_iou.csv', index=False)

    summary = iou_df.groupby('Pathology')[['IoU', 'Hit_IoU_0.1', 'Hit_IoU_0.25']].mean().round(4)
    print("\n=== WEAKLY-SUPERVISED LOCALIZATION AUDIT (UNSEEN TEST BBOXES) ===")
    print(summary)
    print(f"\nOverall Mean IoU: {iou_df['IoU'].mean():.4f} | Acc@IoU>=0.1: {iou_df['Hit_IoU_0.1'].mean():.4f}")

    # Save visual overlay grid (Ground-Truth Green Box vs. Predicted Red Box + Heatmap)
    if visual_examples:
        os.makedirs('/kaggle/working/figures', exist_ok=True)
        fig, axes = plt.subplots(2, 3, figsize=(13, 8.5), dpi=300)
        for ax, (img, hmap, gt, pred, lbl, pr, iou_val) in zip(axes.flat, visual_examples):
            ax.imshow(img)
            ax.imshow(hmap, cmap='jet', alpha=0.38)
            ax.add_patch(patches.Rectangle((gt[0], gt[1]), gt[2], gt[3], linewidth=2, edgecolor='#00ff00', facecolor='none', label='Radiologist GT'))
            ax.add_patch(patches.Rectangle((pred[0], pred[1]), pred[2], pred[3], linewidth=2, edgecolor='#ff3333', linestyle='--', facecolor='none', label='CAM Pred'))
            ax.set_title(f"{lbl.title()} | P={pr:.2f} | IoU={iou_val:.2f}", fontsize=10, fontweight='bold')
            ax.axis('off')
        axes.flat[0].legend(loc='upper right', fontsize=8)
        plt.suptitle('Weakly-Supervised Disease Localization vs. Radiologist Ground-Truth Bounding Boxes', fontsize=12, fontweight='bold')
        plt.tight_layout()
        plt.savefig('/kaggle/working/figures/cam_bbox_localization.png')
        plt.close()
        print("Saved localization visual overlays to /kaggle/working/figures/cam_bbox_localization.png.")

if __name__ == '__main__':
    best_model_path = find_file('resnet50_ave_wcel.keras')
    run_bbox_localization_audit(best_model_path)