# Project 2: Machine Learning and Deep Learning for Cell-Based Diagnosis

**Contributors:** Minie Jung, Kunaphas Kongkitimanon, Wan-Ju Chang

This repository contains two diagnostic classification tasks on biomedical data:

| Task | Problem | Data type | Methods | Test performance |
|------|---------|-----------|---------|------------------|
| 1 | Benign vs. malignant breast tumor | Tabular (30 nuclear features) | Statistical feature selection + Random Forest / linear SVM | Accuracy 0.97 (RF), 0.93 (SVM) |
| 2 | Malaria-parasitized vs. uninfected blood cell | Images (64×64 RGB) | Convolutional neural network (Keras) | Accuracy 0.97, macro F1 0.97 |

---

## Table of Contents

1. [Scientific Background](#scientific-background)
2. [Repository Structure](#repository-structure)
3. [Task 1: Tumor Diagnosis with Traditional Machine Learning](#task-1-tumor-diagnosis-with-traditional-machine-learning)
4. [Task 2: Malaria Cell Detection with Deep Learning](#task-2-malaria-cell-detection-with-deep-learning)
5. [Discussion](#discussion)
6. [Getting Started](#getting-started)
7. [References](#references)

---

## Scientific Background

### Breast tumor diagnosis (Task 1)

Breast tumors are either **benign** (non-cancerous; abnormal growth that does not invade surrounding tissue) or **malignant** (cancerous; damages surrounding tissue and is life-threatening). Street et al., *"Nuclear Feature Extraction for Breast Tumor Diagnosis"*, isolate each nucleus from a fine-needle-aspirate image using an active contour ("snake") model and quantify nuclear size, shape and texture. The resulting features form the Wisconsin Diagnostic Breast Cancer (WDBC) dataset used here.

### Malaria detection (Task 2)

Malaria is a mosquito-borne infectious disease caused by *Plasmodium* parasites transmitted by female *Anopheles* mosquitoes [1]. Diagnosis relies on manual microscopic examination of blood smears, in which an expert classifies and counts parasitized and uninfected cells. This process scales poorly where expertise is scarce, which makes automated, image-based detection with deep learning an attractive alternative.

---

## Repository Structure

```
.
├── Tumor_Diagnosis_with_ML.ipynb   # Task 1: feature selection, Random Forest, SVM
├── Project2_CNN.ipynb              # Task 2: CNN for malaria cell classification
├── Project2_report.pdf             # Full project report
└── README.md
```

---

## Task 1: Tumor Diagnosis with Traditional Machine Learning

**Notebook:** `Tumor_Diagnosis_with_ML.ipynb`

### Data

The [WDBC dataset](https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data) contains 569 samples (357 benign, 212 malignant). Each sample has an ID, a diagnosis label (`M` / `B`) and ten nuclear characteristics, each reported as **mean**, **standard error (se)** and **worst** value, giving 30 numeric features:

`radius`, `texture`, `perimeter`, `area`, `smoothness`, `compactness`, `concavity`, `concave points`, `symmetry`, `fractal dimension`

The ID column is dropped before analysis.

### Feature selection pipeline

The goal is to reduce 30 features to a small, informative, non-redundant subset using only descriptive statistics.

1. **Class separability scoring.** Each feature is ranked (1 = best) on three criteria, and the three ranks are summed into a total score:
   - *Histogram overlap*: the overlap area between the malignant and benign distributions (30 bins); smaller overlap means better separation.
   - *Outliers*: the number of outliers per feature; fewer is better.
   - *Effect size* (Cohen's d): values above 0.8 indicate clearly different groups. Features below this threshold (e.g. `smoothness_mean`, `symmetry_mean`, `fractal_dimension_mean`, `texture_se`, `smoothness_se`, `compactness_se`, `concavity_se`, `symmetry_se`, `fractal_dimension_se`, `fractal_dimension_worst`) are weak discriminators.

<p align="center">
  <img src="images/task1_histograms.png" width="640" alt="Figure 1. Histograms of malignant vs. benign distributions. Overlap is small for perimeter_worst, partial for radius_se and large for texture_se."><br>
  <em>Figure 1. Histograms of malignant vs. benign distributions. Overlap is small for perimeter_worst, partial for radius_se and large for texture_se.</em>
</p>

<p align="center">
  <img src="images/task1_outliers.png" width="760" alt="Figure 2. Outlier comparison between benign (B) and malignant (M) tumors for perimeter_worst, texture_se and radius_se."><br>
  <em>Figure 2. Outlier comparison between benign (B) and malignant (M) tumors for perimeter_worst, texture_se and radius_se.</em>
</p>
2. **Variance filter.** Features with (near-)zero variance carry no discriminative information and are removed.
3. **Redundancy filter.** Pairwise correlation and covariance are computed. For the highest-ranked features (`perimeter_worst`, `area_worst`, `area_mean`), features that are strongly correlated or covarying with them are removed, so that only one representative of each redundant group is kept.

<p align="center">
  <img src="images/task1_correlation_heatmap.png" width="520" alt="Figure 3. Pairwise correlation map of the 30 features."><br>
  <em>Figure 3. Pairwise correlation map of the 30 features.</em>
</p>

<p align="center">
  <img src="images/task1_feature_ranking.png" width="760" alt="Figure 4. Ranking of the 30 features by total score (lower is better)."><br>
  <em>Figure 4. Ranking of the 30 features by total score (lower is better).</em>
</p>

**Selected features (5):**

| Rank | Feature |
|------|---------|
| 1 | `perimeter_worst` |
| 2 | `area_worst` |
| 3 | `area_mean` |
| 4 | `texture_worst` |
| 5 | `area_se` |

### Classifiers

- **Random Forest**: an ensemble of decision trees trained on random subsets of data and features, with predictions averaged across trees (`n_estimators=10`).
- **Support Vector Machine**: finds the maximum-margin hyperplane between classes (`kernel="linear"`).

Evaluation uses an 80/20 train/test split (`test_size=0.2`, `random_state=0`).

### Results

| Model | Accuracy | Confusion matrix (rows = true, cols = predicted; order B, M) |
|-------|----------|----------------------------------------------------------|
| Random Forest | **0.97** | B: 65 / 2, M: 1 / 46 |
| Linear SVM | 0.93 | B: 62 / 5, M: 3 / 44 |

<p align="center">
  <img src="images/task1_rf_svm_results.png" width="560" alt="Figure 5. Accuracy and confusion matrices of Random Forest (left) and linear SVM (right)."><br>
  <em>Figure 5. Accuracy and confusion matrices of Random Forest (left) and linear SVM (right).</em>
</p>

Random Forest outperforms the linear SVM on the selected features. A likely explanation is that Random Forest is robust to outliers, whereas the SVM is sensitive to them. Outliers were used as a feature-ranking criterion but were deliberately not removed from the data.

---

## Task 2: Malaria Cell Detection with Deep Learning

**Notebook:** `Project2_CNN.ipynb`

### Data

The [NIH/NLM malaria cell image dataset](https://lhncbc.nlm.nih.gov/publication/pub9932) [3] contains **27,558** segmented single-cell images, evenly split between *parasitized* and *uninfected* cells. Infected cells typically show darker stained parasite regions that are absent in healthy cells; the CNN is trained to learn these patterns.

<p align="center">
  <img src="images/task2_sample_cells.png" width="320" alt="Figure 6. Example parasitized (malaria) and uninfected (healthy) cell images."><br>
  <em>Figure 6. Example parasitized (malaria) and uninfected (healthy) cell images.</em>
</p>

The dataset ships as two class folders. A custom script re-organises it into `training/`, `validation/` and `testing/` folders, each with one sub-folder per class:

```
cell_images/
├── training/    {parasitized, uninfected}
├── validation/  {parasitized, uninfected}
└── testing/     {parasitized, uninfected}
```

### Preprocessing

Images are loaded with Keras `ImageDataGenerator` [4] and `flow_from_directory`, which derives class labels from folder names. All images are resized to **64×64×3** and rescaled to [0, 1]. The training set is augmented on the fly; validation and test images are only rescaled.

| Augmentation | Setting |
|--------------|---------|
| Rotation | ±20° |
| Zoom | 0.05 |
| Width / height shift | 0.05 |
| Shear | 0.05 |
| Horizontal flip | Yes |

### Model architecture

| Block | Layers |
|-------|--------|
| Feature extraction | 3 × [`Conv2D` (3×3, ReLU) → `MaxPooling2D` (2×2)] with 32, 64 and 128 filters |
| Classifier | `Flatten` → `Dense(128, ReLU)` → `Dropout(0.3)` → `Dense(128, ReLU)` → `Dropout(0.3)` → `Dense(2, sigmoid)` |

<p align="center">
  <img src="images/task2_cnn_architecture.png" width="260" alt="Figure 7. CNN architecture with layer output shapes."><br>
  <em>Figure 7. CNN architecture with layer output shapes.</em>
</p>

### Training configuration

| Setting | Value |
|---------|-------|
| Optimizer | Adam |
| Loss | Binary cross-entropy |
| Epochs | 50 |
| Batch size | 32 |
| Checkpointing | `ModelCheckpoint` saves the weights with the best validation accuracy |
| Hardware | Google Colab (TPU), ~212 s per epoch |

### Results

| Split | Accuracy |
|-------|----------|
| Training (epoch 50) | 96.73% |
| Validation (epoch 50) | 96.39% |
| **Test (best checkpoint, n = 5,512)** | **97%** |

Test-set classification report:

| Class | Precision | Recall | F1-score | Support |
|-------|-----------|--------|----------|---------|
| parasitized | 0.98 | 0.96 | 0.97 | 2,726 |
| uninfected | 0.96 | 0.98 | 0.97 | 2,786 |
| **macro avg** | 0.97 | 0.97 | 0.97 | 5,512 |

<p align="center">
  <img src="images/task2_classification_report.png" width="480" alt="Figure 8. Classification report on the test set."><br>
  <em>Figure 8. Classification report on the test set.</em>
</p>

Training and validation loss/accuracy curves converge together, indicating no marked over- or under-fitting, and the high test F1-score suggests the model generalises well to unseen cells.

<p align="center">
  <img src="images/task2_training_curves.png" width="500" alt="Figure 9. Training and validation loss/accuracy over 50 epochs."><br>
  <em>Figure 9. Training and validation loss/accuracy over 50 epochs.</em>
</p>

---

## Discussion

**Traditional ML vs. deep learning.** In Task 1, the input is structured, hand-engineered features. Their quality drives performance, so substantial preprocessing and feature selection is required and the algorithm needs this guidance. In Task 2, the CNN learns hierarchical representations directly from raw pixels, so no manual feature design is necessary. The trade-off is greater data and compute demands.

**Why this is a typical data science project.** The project covers the full workflow: exploring and filtering noisy data with statistics, selecting features, training and comparing models, and extending the same goal to image data with deep learning.

**Limitations and possible extensions**
- Task 1 reports a single train/test split on 114 test samples; cross-validation would give more reliable estimates. Random Forest uses only 10 trees and neither model is hyper-parameter tuned.
- Task 2 reports results from a single run; the stochastic training process means repeated runs would be needed to quantify variance.
- Neither task is externally validated, so results should not be interpreted as clinical performance.

---

## Getting Started

### Requirements

- Python 3.x
- Task 1: `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`
- Task 2: `tensorflow` / `keras`, `imutils`, `scikit-learn`, `matplotlib`, `numpy`

### Task 1

1. Download [`wdbc.data`](https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data) and place it next to the notebook (the notebook reads `wdbc.data`).
2. Open `Tumor_Diagnosis_with_ML.ipynb` in Jupyter or Google Colab and run all cells.

### Task 2

1. Download the [malaria cell image dataset](https://lhncbc.nlm.nih.gov/publication/pub9932) and split it into `training/`, `validation/` and `testing/` folders as shown above.
2. Open `Project2_CNN.ipynb` in Google Colab (a GPU/TPU runtime is recommended).
3. Update `BASE_PATH` and the checkpoint `filepath` in the notebook to your own locations (the notebook mounts Google Drive by default).
4. Run all cells to train, evaluate and plot the results.

---

## References

1. Murphy, S. C. et al. Malaria diagnostics in clinical trials. *The American Journal of Tropical Medicine and Hygiene* 89(5), 824–839 (2013).
2. Street, W. N., Wolberg, W. H., Mangasarian, O. L. Nuclear feature extraction for breast tumor diagnosis. *IS&T/SPIE International Symposium on Electronic Imaging* (1993).
3. Malaria cell image dataset, U.S. National Library of Medicine. <https://lhncbc.nlm.nih.gov/publication/pub9932>
4. Keras image preprocessing. <https://keras.io/preprocessing/image/>
5. scikit-learn `classification_report`. <https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html>
