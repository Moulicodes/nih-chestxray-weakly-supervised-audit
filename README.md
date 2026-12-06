# Weakly-Supervised Thoracic Disease Classification, Clinical Subgroup Auditing & Spatial Localization on NIH ChestX-ray14

A reproducible TensorFlow/Keras benchmark and clinical reliability audit replicating **Wang et al. (CVPR 2017)** (*ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases*).

Beyond raw classification AUC, this repository evaluates **patient-level data leakage prevention**, **controlled architectural/loss ablations**, **epidemiological subgroup fairness** (`PA` vs. `AP` view position, sex, and age), **Youden's $J$ operating thresholds**, and **anatomical faithfulness** against radiologist-annotated bounding boxes (`BBox_List_2017.csv`).

---

## 1. Methodology & Leakage-Free Experimental Design
* **Patient-Aware Partitioning (`src/data_setup.py`):** All 112,120 radiographs (30,805 unique patients) are partitioned strictly by `Patient ID` (`70% Train / 10% Val / 20% Test`) via `GroupShuffleSplit`, guaranteeing **zero patient overlap** across splits.
* **Paper-Faithful Network Surgery (`src/models.py`):** Pre-trained backbones (`ResNet-50`, `DenseNet-121`) stripped of top layers, followed by a $1 \times 1$ **Transition Convolutional Layer** ($S \times S \times D$), spatial pooling (**AVE**, **MAX**, or **Log-Sum-Exp**), and a 14-neuron Sigmoid prediction head (`"No Finding"` encoded as an all-zero target vector per Section 3.1).
* **Imbalance-Aware Loss (`src/losses.py`):** Implements Wang et al.'s Weighted Cross-Entropy Loss (`W-CEL`) with positive/negative balancing factors $\beta_P, \beta_N$, benchmarked against Multi-Label Focal Loss.

---

## 2. Benchmark & Controlled Ablation Results (Unseen Test Set)

| Experiment | Backbone | Pooling | Loss | Mean Test AUC | Top Performing Pathologies (AUC) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Wang et al. Baseline** | ResNet-50 | AVE | W-CEL | **0.7492** | Edema (0.8823), Hernia (0.8680), Effusion (0.8194), Pneumothorax (0.8082) |
| **Ablation 1A (Pooling)** | ResNet-50 | MAX | W-CEL | 0.7271 | Edema (0.8516), Effusion (0.8121), Pneumothorax (0.7950) |
| **Ablation 1B (Pooling)** | ResNet-50 | LSE ($r=5$) | W-CEL | 0.7155 | Edema (0.8432), Effusion (0.7956), Pneumothorax (0.7891) |
| **Ablation 2 (Loss)** | ResNet-50 | AVE | Focal | 0.7204 | Edema (0.8593), Pneumothorax (0.8046), Effusion (0.7914) |
| **Ablation 3 (Backbone)** | DenseNet-121 | AVE | W-CEL | 0.7161 | Edema (0.8864), Effusion (0.7940), Pneumothorax (0.7736) |

![14-Class Test ROC Curves](figures/roc_curves_14_classes.png)

---

## 3. Epidemiological Subgroup Fairness Audit

To test clinical deployment safety beyond aggregate metrics, test predictions were stratified across acquisition geometry, sex, and age (`results/subgroup_audit_metrics.csv`):

| Clinical Subgroup | Test Images | Pathology Prevalence (%) | Mean Macro AUC | Key Epidemiological Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| **View: PA (Standing)** | 1,768 | 41.06% | **0.7419** | Standard outpatient upright protocol yields stronger discrimination |
| **View: AP (Portable/ICU)** | 1,012 | 52.77% | **0.7169** | $-0.0250$ AUC drop on higher-acuity portable bedside scans |
| **Sex: Female** | 1,207 | 49.30% | **0.7515** | Consistent sensitivity/specificity balance |
| **Sex: Male** | 1,573 | 42.28% | **0.7343** | $-0.0172$ delta across biological sex |
| **Age: <40** | 932 | 42.81% | **0.7593** | Highest separability in younger cohorts |
| **Age: 40–65** | 1,405 | 46.62% | **0.7416** | Moderate attenuation with age-related comorbidities |
| **Age: >65** | 442 | 46.61% | **0.7034** | $-0.0559$ drop vs. $<40$, highlighting geriatric domain shift |

![Epidemiological Subgroup Audit](figures/subgroup_fairness_audit.png)

---

## 4. Weakly-Supervised Localization Faithfulness (`BBox_List_2017.csv`)

Class Activation Maps extracted directly from `transition_layer` activations $\times$ `prediction_layer` weights were evaluated against radiologist bounding boxes on unseen test patients (`results/bbox_localization_iou.csv`):
* **Overall Mean IoU:** `0.1237` | **Accuracy @ IoU $\ge 0.10$:** `40.11%`
* **Macro-Anatomical Findings:** Cardiomegaly (`0.2376` Mean IoU, `61.54%` Hit@0.10), Pneumonia (`0.1589` Mean IoU, `45.45%` Hit@0.10), and Effusion (`0.1164` Mean IoU, `48.65%` Hit@0.10) align reliably with expected anatomical regions.
* **Spatial Resolution Limitation:** Focal Nodules (`0.0157` Mean IoU) demonstrate the inherent bottleneck of $7 \times 7$ final feature maps (32 px stride) for sub-centimeter lesions despite `0.6522` image-level classification AUC.

![Weakly-Supervised Localization Overlays](figures/cam_bbox_localization.png)

---

## 5. Repository Structure & Reproduction

```bash
git clone [https://github.com/Moulicodes/nih-chestxray-weakly-supervised-audit.git](https://github.com/Moulicodes/nih-chestxray-weakly-supervised-audit.git)
cd nih-chestxray-weakly-supervised-audit
pip install -r requirements.txt

# 1. Generate leakage-free patient splits
python src/data_setup.py

# 2. Train Wang et al. baseline (ResNet-50 + Transition Layer + W-CEL)
python src/train.py --run_name resnet50_ave_wcel --backbone resnet50 --pooling ave --loss wcel

# 3. Run bootstrap CIs, Youden thresholds & subgroup fairness audit
python src/evaluate.py

# 4. Run Transition-Layer CAM localization audit against radiologist BBoxes
python src/localization.py