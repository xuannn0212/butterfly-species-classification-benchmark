# Butterfly Species Classification: MobileNetV2 vs. ResNet50 Benchmark

A comparative deep learning benchmark evaluating lightweight (**MobileNetV2**) and deep residual (**ResNet50**) convolutional neural networks on fine-grained **100-class butterfly species classification** using a two-stage transfer learning pipeline and paired statistical verification.

---

## Repository Structure

| File | Description |
| :--- | :--- |
| `P2_MobileNetV2_FinalVersion.ipynb` | Data pipeline, two-stage transfer learning, and evaluation for MobileNetV2. |
| `P2_ResNet50_Benchmark_FinalVersion.ipynb` | Data pipeline, two-stage transfer learning, and evaluation for ResNet50. |
| `P2_Model_Comparison_and_Verification.ipynb` | Unified evaluation of saved model checkpoints, per-class metrics, and McNemar's statistical significance test. |

---

## Dataset & Split

* **Source:** Kaggle — [Butterfly & Moths Image Classification 100 Species](https://www.kaggle.com/datasets/gpiosenka/butterfly-images40-species) (`butterfly-images40-species`)
* **Classes:** 100 butterfly species
* **Input Resolution:** `[224 × 224 × 3]`

| Split | Image Count | Proportion |
| :--- | :---: | :---: |
| **Training** | `[X,XXX]` | `[XX%]` |
| **Validation** | `[X,XXX]` | `[XX%]` |
| **Test** | `[X,XXX]` | `[XX%]` |
| **Total** | **`[XX,XXX]`** | **`100%`** |

---

## Training Methodology

Both architectures were trained under identical preprocessing and data split conditions using a two-stage transfer learning strategy:

1. **Stage 1 — Feature Extraction:** Initialized with ImageNet-pretrained weights; base convolutional layers were frozen while training the custom classification head (`[XX]` epochs, learning rate `[1e-3]`).
2. **Stage 2 — Fine-Tuning:** Top convolutional blocks were unfrozen and fine-tuned at a lower learning rate (`[XX]` epochs, learning rate `[1e-5]`) to adapt representations to fine-grained wing patterns, saving the best validation checkpoints (`P2_MobileNetV2_Tuned_Model.keras` and `resnet50_stage2_best.keras`).

---

## Benchmark Results

| Metric | MobileNetV2 | ResNet50 |
| :--- | :---: | :---: |
| **Test Accuracy** | `[XX.XX%]` | `[XX.XX%]` |
| **Macro Precision** | `[0.XXXX]` | `[0.XXXX]` |
| **Macro Recall** | `[0.XXXX]` | `[0.XXXX]` |
| **Macro F1-Score** | `[0.XXXX]` | `[0.XXXX]` |
| **Checkpoint Size** | `[XX.XX MB]` | `272.65 MB` |

### Statistical Significance (McNemar's Test)
* **Test Statistic ($\chi^2$):** `[X.XXXX]`
* **p-value:** `[0.XXXX]`
* **Conclusion:** `[Summarize whether the performance difference between ResNet50 and MobileNetV2 is statistically significant at α = 0.05]`

---

## Reproduction Instructions

Large dataset archives (`.zip`) and trained model weights (`.keras`) are excluded from this repository. To reproduce the experiments in Google Colab:

1. Open `01_MobileNetV2_Training.ipynb` or `02_ResNet50_Training.ipynb` in **Google Colab** and select a **GPU runtime** (*Runtime → Change runtime type → T4 GPU*).
2. In the Kaggle authentication cell, enter your `KAGGLE_USERNAME` and `KAGGLE_KEY` to download and extract the dataset automatically.
3. Run all cells in Notebooks `01` and `02` to train and save the `.keras` model checkpoints to your Google Drive.
4. Run `03_PostHoc_Benchmark_Verification.ipynb` pointing to the saved checkpoints to reproduce the classification report and McNemar's test.
