# Automated Butterfly and Moth Classification Using Deep Learning: A Comparative Benchmark Analysis

**Author:** Lee Re Xuan  
**Institution:** Faculty of Computer Science & Information Technology, Universiti Malaya (Master in Data Science, 2026)

A controlled deep learning benchmark evaluating a heavyweight residual baseline (**ResNet-50**) against a lightweight inverted-residual architecture (**MobileNetV2**) across **100 Lepidoptera (butterfly and moth) species**. By enforcing an identical two-stage transfer learning and regularization pipeline (`AdamW`, `CosineDecay`, `label_smoothing=0.1`, and 100% Stage 2 backbone unfreezing), this study isolates architectural capacity from training-recipe confounds and verifies predictive equivalence via Paired McNemar's testing.

---

## Key Empirical Highlights

* **Statistical Accuracy Parity:** ResNet-50 achieved **95.88%** Top-1 accuracy (`2,047 / 2,135`, Macro F1: `0.958551`) and MobileNetV2 achieved **95.46%** (`2,038 / 2,135`, Macro F1: `0.953720`) on the unseen test set—a difference of **0.42 percentage points** (9 images) that is statistically non-significant under Paired McNemar's test (exact binomial $p = 0.2110$; continuity-corrected $\chi^2 = 1.5610, p = 0.2115$).
* **~10× Smaller Footprint:** MobileNetV2 reduced total parameters by **89.97%** (`2.39M` vs. `23.79M`) and weights-only deployment file size (`include_optimizer=False`) by **89.44%** (`9.65 MB` vs. `91.37 MB`).
* **Faster GPU Inference & Lower VRAM:** On an NVIDIA Tesla T4 GPU, MobileNetV2 achieved a **1.63× speedup** in warm-up-stabilized single-image forward-pass latency (`5.67 ms` vs. `9.27 ms` median) and reduced peak tensor VRAM by **38.05%** (`283.04 MiB` vs. `456.89 MiB`).

---

## Repository Structure

| File | Description |
| :--- | :--- |
| `P2_MobileNetV2_FinalVersion.ipynb` | Deterministic dataset partitioning, two-stage transfer learning, and evaluation for MobileNetV2. |
| `P2_ResNet50_Benchmark_FinalVersion.ipynb` | Deterministic dataset partitioning, two-stage transfer learning, and evaluation for ResNet-50. |
| `P2_Model_Comparison_and_Verification.ipynb` | Deterministic (`shuffle=False`) checkpoint evaluation, weights-only size & GPU latency profiling, and Paired McNemar's test. |

---

## Dataset & Deterministic Partitioning

* **Source:** Kaggle — [Butterfly & Moths Image Classification 100 Species](https://www.kaggle.com/datasets/gpiosenka/butterfly-images40-species) (`gpiosenka/butterfly-images40-species`)
* **Scale:** `13,594` RGB images resized to `224 × 224 × 3` across **100 butterfly and moth species**
* **Splitting Protocol:** All raw Kaggle folders were merged into a unified master directory and partitioned deterministically via `splitfolders.ratio(..., seed=42, ratio=(0.70, 0.15, 0.15))` to eliminate pre-packaged split bias:

| Split | Image Count | Target Ratio | Purpose |
| :--- | :---: | :---: | :--- |
| **Training** | `9,473` | `70%` | Gradient updates with online spatial augmentation (`batch_size=16`) |
| **Validation** | `1,986` | `15%` | `EarlyStopping` monitoring and best-checkpoint selection |
| **Test** | `2,135` | `15%` | Held-out post-training benchmark (`17–31` images per species) |
| **Total** | **`13,594`** | **`100%`** | Full 100-species dataset |

---

## Controlled Two-Stage Training Pipeline

Both models used their native `keras.applications.*.preprocess_input` transforms, identical online training augmentations (rotation $\pm 30^\circ$, width/height shift $10\%$, shear $15\%$, zoom $20\%$, horizontal flip), and the shared classification head `GlobalAveragePooling2D` $\rightarrow$ `Dropout(0.4)` $\rightarrow$ `Dense(100, activation='softmax')`:

1. **Stage 1 — Classification Head Warm-Up:** Backbone frozen (`trainable=False`); trained with `AdamW(learning_rate=1e-3, weight_decay=1e-5)` and `CategoricalCrossentropy(label_smoothing=0.1)` for up to 15 epochs (`EarlyStopping` on `val_loss`, `patience=5`). ResNet-50 converged at **Epoch 10** (`204,900` trainable params); MobileNetV2 converged at **Epoch 11** (`128,100` trainable params).
2. **Stage 2 — Full-Network Fine-Tuning:** 100% backbone unfreezing (`trainable=True`); fine-tuned for **40 epochs** using `AdamW(weight_decay=1e-5)` with `CosineDecay` annealing smoothly from `initial_lr=1e-4` to `0` (`EarlyStopping` on `val_loss`, `patience=10`). Both models completed all 40 fine-tuning epochs (`23,739,492` trainable params for ResNet-50; `2,351,972` for MobileNetV2).

---

## Benchmark Results

### 1. Multi-Class Classification Performance (Test Set, $n = 2,135$)

*Evaluated deterministically with `shuffle=False` on saved Stage 2 checkpoints (`resnet50_stage2_best.keras` and `P2_MobileNetV2_Tuned_Model.keras`).*

| Evaluation Metric | ResNet-50 (Heavy Baseline) | MobileNetV2 (Lightweight) | Difference (MobileNetV2 vs. ResNet-50) |
| :--- | :---: | :---: | :---: |
| **Correct Test Predictions** | `2,047 / 2,135` | `2,038 / 2,135` | `-9 images` |
| **Top-1 Test Accuracy** | `95.88%` | `95.46%` | `-0.42 percentage points` |
| **Top-5 Test Accuracy** | `98.74%` | `99.02%` | `+0.28 percentage points` |
| **Test Cross-Entropy Loss** | `0.9597` | `0.9914` | `+0.0317` |
| **Macro Precision** | `0.9605` | `0.9576` | `-0.0029` |
| **Macro Recall** | `0.9586` | `0.9551` | `-0.0035` |
| **Macro F1-Score (6 d.p.)** | `0.958551` | `0.953720` | `-0.004831` |
| **Weighted F1-Score (6 d.p.)** | `0.958579` | `0.954276` | `-0.004303` |

### 2. Paired McNemar's Statistical Significance Test ($n = 2,135$)

| Classification Outcome Pair | Count | Percentage of Test Set | Statistical Interpretation |
| :--- | :---: | :---: | :--- |
| **Both Models Correct ($n_{11}$)** | `2,022` | `94.71%` | Joint agreement |
| **ResNet-50 Correct, MobileNetV2 Wrong ($n_{10}$)** | `25` | `1.17%` | Discordant pair |
| **MobileNetV2 Correct, ResNet-50 Wrong ($n_{01}$)** | `16` | `0.75%` | Discordant pair |
| **Both Models Wrong ($n_{00}$)** | `72` | `3.37%` | Shared difficult specimens |
| **Total Discordant Pairs ($n_{10} + n_{01}$)** | **`41`** | **`1.92%`** | — |
| **McNemar's Exact Binomial $p$-value** | **`0.2110`** | — | **Not significant ($p > 0.05$)** |
| **Continuity-Corrected $\chi^2$ / $p$-value** | **`1.5610` ($p = 0.2115$)** | — | **Parity hypothesis retained ($\Delta \le 1.0\%$)** |

### 3. Computational Footprint & Speed Benchmark (NVIDIA Tesla T4 GPU)

| Efficiency Metric | ResNet-50 (Heavy Baseline) | MobileNetV2 (Lightweight) | Relative Improvement / Ratio |
| :--- | :---: | :---: | :---: |
| **Total Parameters** | `23,792,612 (90.76 MB)` | `2,386,084 (9.10 MB)` | `-89.97% (~10.0× fewer)` |
| **Stage 1 Trainable Head Params** | `204,900 (800.39 KB)` | `128,100 (500.39 KB)` | `-37.48%` |
| **Stage 2 Trainable Params** | `23,739,492` | `2,351,972` | `-90.09% (~10.1× fewer)` |
| **Full Checkpoint Size (`.keras`)** | `272.65 MB (285,896,593 B)` | `27.71 MB (29,057,194 B)` | `-89.84% (~9.84× smaller)` |
| **Weights-Only Size (`include_optimizer=False`)** | `91.37 MB` | `9.65 MB` | `-89.44% (~9.47× smaller)` |
| **Pure GPU Single-Image Latency (Median)** | `9.27 ms (IQR: 0.34 ms)` | `5.67 ms (IQR: 0.45 ms)` | `-38.8% latency (1.63× speedup)` |
| **Pure GPU Single-Image Latency (Mean)** | `9.38 ms` | `5.93 ms` | `-36.8% latency (1.58× speedup)` |
| **Batch Test Inference ($n = 2,135, B = 16$)** | `15.58 s (7.30 ms/img \| 137.1 FPS)` | `12.49 s (5.85 ms/img \| 170.9 FPS)` | `-19.8% latency (1.25× speedup)` |
| **Peak Tensor VRAM (`get_memory_info`)** | `456.89 MiB` | `283.04 MiB` | `-38.05% (1.61× lower)` |
| **Training Process GPU Memory (`nvidia-smi`)** | `11,410 MiB` | `2,186 MiB` | `-80.84% (5.22× lower)` |
| **Stage 1 Training Time (Per-Epoch Avg)** | `1,657.57 s (165.76 s/ep, 10 ep)` | `1,674.05 s (152.19 s/ep, 11 ep)` | `-8.19% per epoch` |
| **Stage 2 Training Time (Per-Epoch Avg)** | `7,288.00 s (182.20 s/ep, 40 ep)` | `6,304.02 s (157.60 s/ep, 40 ep)` | `-13.50% per epoch` |
| **Total Wall-Clock Training Time** | `8,945.57 s (149.09 mins)` | `7,978.08 s (132.97 mins)` | `-10.82% total duration` |

---

## Biological Error Analysis Summary

Both models shared **72 identical misclassifications** (`3.37%` of the test set), concentrated in visually overlapping pierid taxa rather than architectural capacity bottlenecks:
* **Clouded Sulphur (*Colias philodice*):** F1-score of `0.8095` (ResNet-50) and `0.8372` (MobileNetV2), driven by pale-form (*alba*) females resembling *Cabbage White* (*Pieris rapae*) and *Sleepy Orange* (*Abaeis nicippe*).
* **Large Marble (*Euchloe ausonides*):** F1-score of `0.8205` (ResNet-50) and `0.8108` (MobileNetV2), driven by intricate green-and-white ventral hindwing marbling overlapping with sibling taxon *Eastern Dapple White* (*Euchloe olympia*, ResNet-50 F1: `0.8182`) at `224 × 224` resolution.

---

## Reproduction Instructions

Large dataset archives (`.zip`) and trained model weights (`.keras`) are excluded from this repository. To reproduce the experiments in Google Colab:

1. Open `01_MobileNetV2_Training.ipynb` or `02_ResNet50_Training.ipynb` in **Google Colab** and select a **GPU runtime** (*Runtime → Change runtime type → T4 GPU*).
2. Enter your `KAGGLE_USERNAME` and `KAGGLE_KEY` in the setup cell to download and partition the dataset automatically (`seed=42`).
3. Run all cells in Notebooks `01` and `02` to train and save the Stage 2 `.keras` checkpoints to Google Drive.
4. Run `03_PostHoc_Benchmark_Verification.ipynb` pointing to the saved checkpoints to reproduce the classification report, Paired McNemar's test, and GPU latency/VRAM profiling.

---

## Citation

If you reference this code or benchmark in academic work, please cite:

```bibtex
@mastersthesis{lee2026butterfly,
  author  = {Lee, Re Xuan},
  title   = {Automated Butterfly and Moth Classification Using Deep Learning: A Comparative Benchmark Analysis},
  school  = {Faculty of Computer Science \& Information Technology, Universiti Malaya},
  year    = {2026},
  address = {Kuala Lumpur, Malaysia}
}
