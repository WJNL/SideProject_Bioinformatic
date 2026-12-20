# Statistical Feature Selection for Breast Tumor Classification and a Convolutional Neural Network for Malaria Cell Detection

**Minie Jung, Kunaphas Kongkitimanon, Wan-Ju Chang**

```
.
├── Task1_Tumor_Diagnosis_with_ML.ipynb   # Task 1: feature selection, Random Forest, SVM
├── Task2_CNN.ipynb                       # Task 2: CNN for malaria cell classification
├── images/                               # Figures used in this README
└── README.md
```

---

## Abstract

Automated analysis of cell-level data can support diagnosis when expert examination is slow or unavailable. We study two such problems. In the first, we reduce the 30 nuclear features of the Wisconsin Diagnostic Breast Cancer (WDBC) dataset to five using a combination of histogram overlap, outlier counts, effect size, variance, correlation and covariance, and classify tumors as benign or malignant with a Random Forest and a linear support vector machine (SVM). On a held-out test set, the Random Forest reaches an accuracy of 0.97 and the SVM 0.93. In the second, we train a convolutional neural network (CNN) on 27,558 single-cell images to distinguish malaria-parasitized from uninfected blood cells, reaching 97% accuracy and a macro-averaged F1-score of 0.97 on 5,512 unseen test images.

**Keywords:** breast cancer, malaria, feature selection, Random Forest, support vector machine, convolutional neural network

---

## 1. Introduction

Breast tumors are either benign or malignant. Benign tumors are non-cancerous and grow abnormally without spreading to surrounding tissue, whereas malignant tumors are cancerous and life-threatening because they damage the tissue around them. Street et al. [2] proposed to distinguish the two by computing features from cell nuclei: each nucleus is isolated from a fine-needle-aspirate image with an active contour ("snake") model, and its size, shape and texture are quantified. This produces a compact, tabular representation of each sample, on which classical machine learning can be applied once informative and non-redundant features have been chosen.

Malaria is a mosquito-borne infectious disease caused by *Plasmodium* parasites, which are transmitted by the bites of infected female *Anopheles* mosquitoes [1]. Its diagnosis relies on manual examination of blood smears, in which an expert classifies and counts parasitized and uninfected cells. This procedure scales poorly where expertise is scarce, which motivates automated image-based detection with deep learning.

The two tasks differ in the form of their input. In Task 1, hand-engineered features are provided and the main challenge is to select among them. In Task 2, the input is raw pixels and the model must learn its own representation. By treating both within one project, we compare the two approaches directly (Section 4).

---

## 2. Materials and Methods

### 2.1 Task 1: tabular data and feature selection

**Data.** We use the [WDBC dataset](https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data), which describes 569 tumors (357 benign, 212 malignant). Ten nuclear characteristics (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry and fractal dimension) are each reported as a mean, a standard error (se) and a worst value, giving 30 numeric features. The sample ID is discarded.

**Feature scoring.** Each feature is scored by three criteria that quantify how well it separates the two classes, and the 30 features are ranked 1 to 30 under each:

1. *Histogram overlap.* We build 30-bin histograms of the feature separately for malignant and benign samples and compute the overlap area between them. Features with less overlap rank higher (Figure 1).
2. *Outliers.* Outliers are counted for each class using the 1.5 × IQR rule and summed. Features with fewer outliers rank higher.
3. *Effect size.* We compute Cohen's d between the two classes,

$$d = \frac{\bar{x}_M - \bar{x}_B}{s_p}, \qquad s_p^2 = \frac{n_B s_B^2 + n_M s_M^2}{n_B + n_M},$$

where $\bar{x}$, $s^2$ and $n$ are the mean, variance and sample size of the malignant (M) and benign (B) groups. Following Cohen, $d \geq 0.8$ is considered a large effect. Ten features fall below this threshold: `smoothness_mean`, `symmetry_mean`, `fractal_dimension_mean`, `texture_se`, `smoothness_se`, `compactness_se`, `concavity_se`, `symmetry_se`, `fractal_dimension_se` and `fractal_dimension_worst`.

The three ranks are summed into a total score that orders the features.

<p align="center">
  <img src="images/task1_histograms.png" width="620" alt="Class-conditional histograms for three features"><br>
  <em><b>Figure 1.</b> Class-conditional histograms of (a) <code>radius_se</code>, (b) <code>perimeter_worst</code> and (c) <code>texture_se</code>. The overlap between malignant (red) and benign (green) is small for (a), partial for (b) and almost complete for (c), so (c) is the least useful for classification.</em>
</p>

**Redundancy removal.** Features with zero variance (after rounding) in both classes are removed, because they cannot discriminate between classes. We then compute pairwise Pearson correlation and covariance between features. For the top-ranked features `perimeter_worst`, `area_worst` and `area_mean`, any feature that is strongly correlated or covarying with them is removed, so that one representative remains per group of redundant features. For example, `perimeter_mean` is removed because it is highly correlated with `radius_mean`, and the covariance with `area_mean` is used analogously. Five features remain: `perimeter_worst`, `area_worst`, `area_mean`, `texture_worst` and `area_se`.

### 2.2 Task 1: classifiers

We train two classifiers on the five selected features. The **Random Forest** builds an ensemble of decision trees on random subsets of the data and averages their predictions; split points are chosen at random rather than optimally (10 trees). The **SVM** finds the hyperplane that maximises the margin between the two classes and predicts new samples from the side on which they fall (linear kernel). The data are split 80/20 into training and test sets (`random_state=0`), and models are compared by test accuracy and confusion matrix. Outliers were used only for ranking and were not removed from the data.

### 2.3 Task 2: image data

**Data.** The malaria dataset of the U.S. National Library of Medicine [3] contains 27,558 segmented single-cell images, evenly divided between parasitized and uninfected cells (Figure 2). Infected cells show visible parasite regions that are absent in healthy cells. The dataset is distributed as two class folders, so a script reorganises it into `training/`, `validation/` and `testing/` folders with one sub-folder per class, from which labels are read directly.

<p align="center">
  <img src="images/task2_sample_cells.png" width="300" alt="Example parasitized and uninfected cells"><br>
  <em><b>Figure 2.</b> Example cell images, labelled "malaria" (parasitized) or "healthy" (uninfected).</em>
</p>

**Preprocessing and augmentation.** Images are resized to 64 × 64 pixels (RGB) and rescaled to [0, 1]. The training images are additionally augmented on the fly with Keras `ImageDataGenerator` [4]: rotation up to 20°, zoom, shear and width/height shifts of 0.05, and horizontal flips. Validation and test images are rescaled only.

**Network.** The CNN (Figure 3) consists of three convolutional blocks, each a 3 × 3 convolution with ReLU activation (32, 64 and 128 filters) followed by 2 × 2 max pooling. A flatten layer converts the resulting feature maps into a vector, which is passed through two fully connected layers of 128 ReLU units, each followed by dropout (rate 0.3) to reduce over-fitting, and a final two-unit sigmoid output layer for the two-class problem.

**Training.** The network is trained with the Adam optimizer and binary cross-entropy loss for 50 epochs with a batch size of 32 on a Google Colab TPU (about 212 s per epoch). The weights with the highest validation accuracy are kept as a checkpoint. Performance on the held-out test set is reported with scikit-learn's `classification_report` [5], and training and validation loss and accuracy are recorded for every epoch.

<p align="center">
  <img src="images/task2_cnn_architecture.png" width="240" alt="CNN architecture"><br>
  <em><b>Figure 3.</b> CNN architecture with layer output shapes.</em>
</p>

---

## 3. Results

### 3.1 Task 1: tumor classification

Table 1 shows test-set performance. The Random Forest misclassifies three of 114 test samples (two benign tumors predicted malignant and one malignant tumor predicted benign), the SVM eight (five and three, respectively).

**Table 1.** Test-set results for Task 1 (rows: true class; columns: predicted class).

| Model | Accuracy | B → B | B → M | M → B | M → M |
|-------|----------|-------|-------|-------|-------|
| Random Forest | **0.97** | 65 | 2 | 1 | 46 |
| Linear SVM | 0.93 | 62 | 5 | 3 | 44 |

### 3.2 Task 2: malaria cell classification

After 50 epochs the network reaches 96.73% accuracy on the training data and 96.39% on the validation data. On the 5,512 test images, evaluated with the best checkpoint, it reaches an accuracy of 0.97 and a macro-averaged F1-score of 0.97 (Table 2). Training and validation curves converge together and stay close for the remaining epochs (Figure 4), so there is no sign of over- or under-fitting, and the test result indicates that the model generalises to unseen cells.

**Table 2.** Test-set classification report for Task 2.

| Class | Precision | Recall | F1-score | Support |
|-------|-----------|--------|----------|---------|
| Parasitized | 0.98 | 0.96 | 0.97 | 2,726 |
| Uninfected | 0.96 | 0.98 | 0.97 | 2,786 |
| Macro average | 0.97 | 0.97 | 0.97 | 5,512 |

<p align="center">
  <img src="images/task2_training_curves.png" width="480" alt="Training and validation loss and accuracy"><br>
  <em><b>Figure 4.</b> Training and validation loss and accuracy over 50 epochs.</em>
</p>

---

## 4. Discussion

**Feature selection and classifier choice.** Five features, chosen with simple descriptive statistics, are sufficient for 97% test accuracy with a Random Forest. The selected set is dominated by size-related measures (perimeter, area), which are among the features with the largest effect sizes, plus one texture feature that adds complementary information. The Random Forest outperformed the linear SVM. We suggest two explanations. First, Random Forests are insensitive to outliers, whereas SVMs are sensitive to them, and we retained outliers in the data. Second, an ensemble of trees can model non-linear interactions among features that a linear kernel cannot. We did not test these explanations, for example by removing outliers or trying non-linear kernels.

**Traditional machine learning versus deep learning.** In Task 1, performance depends on the quality of manually engineered features, so most of the effort lies in data processing and feature selection, and the algorithm needs this guidance. In Task 2, the CNN learns hierarchical representations directly from pixels and needs no manual feature design, at the cost of more data and computation. Both tasks follow the same data science workflow of preparing data, selecting or learning a representation, training, and evaluating on unseen data.

**Limitations.** Task 1 is evaluated on a single split with 114 test samples, so the difference between the two classifiers rests on a few samples; cross-validation would give more reliable estimates. Neither the Random Forest (10 trees) nor the SVM was tuned. Task 2 reports a single training run. Neither task has external validation, so the results should not be interpreted as clinical performance.

---

## 5. Conclusion

Statistical feature selection reduced 30 nuclear features to five without a large loss of accuracy, and a Random Forest on these features classified breast tumors with 97% test accuracy, ahead of a linear SVM (93%). A three-block CNN trained on augmented cell images detected malaria with 97% accuracy and F1-score on unseen data. Future work includes cross-validation and hyper-parameter tuning for Task 1, and comparison with transfer learning and external datasets for Task 2.

---

## Reproducibility

**Requirements:** Python 3; `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn` (Task 1); `tensorflow`/`keras`, `imutils`, `scikit-learn`, `matplotlib`, `numpy` (Task 2).

**Task 1.** Download [`wdbc.data`](https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data), place it next to `Task1_Tumor_Diagnosis_with_ML.ipynb`, and run all cells in Jupyter or Google Colab.

**Task 2.** Download the [malaria cell image dataset](https://lhncbc.nlm.nih.gov/publication/pub9932) and split it into `training/`, `validation/` and `testing/` folders with one sub-folder per class (`parasitized`, `uninfected`). Open `Task2_CNN.ipynb` in Google Colab with a GPU/TPU runtime, set `BASE_PATH` and the checkpoint `filepath` to your own locations (the notebook mounts Google Drive by default), and run all cells.

---

## References

1. Murphy, S. C. et al. Malaria diagnostics in clinical trials. *The American Journal of Tropical Medicine and Hygiene* **89**(5), 824–839 (2013).
2. Street, W. N., Wolberg, W. H. and Mangasarian, O. L. Nuclear feature extraction for breast tumor diagnosis. *IS&T/SPIE International Symposium on Electronic Imaging* (1993).
3. Malaria cell image dataset. U.S. National Library of Medicine. <https://lhncbc.nlm.nih.gov/publication/pub9932>
4. Keras image preprocessing. <https://keras.io/preprocessing/image/>
5. scikit-learn `classification_report`. <https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html>
