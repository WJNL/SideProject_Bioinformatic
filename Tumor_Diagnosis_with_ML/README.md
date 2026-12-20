# Project 2: Tumor Diagnosis with Machine Learning and Malaria Detection with Deep Learning

**Authors:** Minie Jung, Kunaphas Kongkitimanon, Wan-Ju Chang

---

## Abstract

This project addresses two biomedical classification problems. In **Task 1**, we select informative features from the Wisconsin Diagnostic Breast Cancer (WDBC) dataset using descriptive statistics and use them to classify tumors as benign or malignant with Random Forest and Support Vector Machine (SVM) classifiers. In **Task 2**, we train a convolutional neural network (CNN) to distinguish malaria-parasitized from uninfected blood cells in microscopy images.

| Task | Problem | Data | Methods | Test performance |
|------|---------|------|---------|------------------|
| 1 | Benign vs. malignant breast tumor | 30 tabular nuclear features | Statistical feature selection, Random Forest, linear SVM | Accuracy **0.97** (RF), **0.93** (SVM) |
| 2 | Parasitized vs. uninfected blood cell | 27,558 cell images (64×64 RGB) | 3-block CNN (Keras) | Accuracy **0.97**, macro F1 **0.97** |

## Repository Structure

```
.
├── Task1_Tumor_Diagnosis_with_ML.ipynb   # Task 1: feature selection, Random Forest, SVM
├── Task2_CNN.ipynb                       # Task 2: CNN for malaria cell classification
├── images/                               # Figures used in this README
└── README.md
```

## Table of Contents

1. [Scientific Background](#scientific-background)
2. [Task 1: Traditional Machine Learning](#task-1-traditional-machine-learning)
3. [Task 2: Deep Learning](#task-2-deep-learning)
4. [Discussion](#discussion)
5. [Getting Started](#getting-started)
6. [References](#references)

---

## Scientific Background

### Task 1: Breast tumor diagnosis

Breast tumors are either **benign** or **malignant**. Benign tumors are non-cancerous and grow abnormally, but they do not spread to surrounding tissue. Malignant tumors are cancerous and life-threatening because they damage surrounding tissue. In *"Nuclear Feature Extraction for Breast Tumor Diagnosis"*, Street et al. [2] extract features from a set of cells to build a system that distinguishes benign from malignant tumors. To compute the features, each nucleus is isolated from the image with a snake (active contour) model, and nuclear size, shape and texture are analysed.

### Task 2: Malaria detection

Malaria is a deadly, infectious, mosquito-borne disease caused by *Plasmodium* parasites, which are transmitted by the bites of infected female *Anopheles* mosquitoes [1]. Manual examination of blood smears requires an expert to classify and count parasitized and uninfected cells. This process may not scale well, especially in regions where such expertise is hard to find. Malaria detection can therefore benefit from automation with deep learning.

---

## Task 1: Traditional Machine Learning

**Notebook:** [`Task1_Tumor_Diagnosis_with_ML.ipynb`](Task1_Tumor_Diagnosis_with_ML.ipynb)

### Data description

The [WDBC dataset](https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data) contains 569 samples (357 benign, 212 malignant) with 32 attributes: an ID, the diagnosis (`M` = malignant, `B` = benign) and ten nuclear characteristics. Each characteristic is reported as the **mean**, the **standard error (se)** and the **worst** value, giving 30 numeric features. The ID column is dropped before analysis.

| Column | Feature (mean / se / worst) |
|--------|-----------------------------|
| 3 / 13 / 23 | radius |
| 4 / 14 / 24 | texture |
| 5 / 15 / 25 | perimeter |
| 6 / 16 / 26 | area |
| 7 / 17 / 27 | smoothness |
| 8 / 18 / 28 | compactness |
| 9 / 19 / 29 | concavity |
| 10 / 20 / 30 | concave points |
| 11 / 21 / 31 | symmetry |
| 12 / 22 / 32 | fractal dimension |

### Summary of the data statistics

The aim is to reduce the 30 features to a small, informative and non-redundant subset using descriptive statistics.

#### Histogram

Histograms of each feature, split by diagnosis, show how well the two classes separate. The smaller the overlap between the malignant and benign distributions, the easier the feature is to classify with. For example, `radius_se` overlaps little, `perimeter_worst` overlaps partially, and `texture_se` overlaps almost completely.

<p align="center">
  <img src="images/task1_histograms.png" width="640" alt="Histograms of malignant vs. benign distributions"><br>
  <em>Figure 1. Histograms of malignant vs. benign distributions for (a) radius_se, (b) perimeter_worst and (c) texture_se.</em>
</p>

#### Outliers

The number of outliers is counted for each feature. Features with fewer outliers, such as `perimeter_worst`, are more helpful for classification.

<p align="center">
  <img src="images/task1_outliers.png" width="760" alt="Outlier comparison between benign and malignant tumors"><br>
  <em>Figure 2. Outlier comparison between benign (B) and malignant (M) tumors for perimeter_worst, texture_se and radius_se.</em>
</p>

#### Effect size

Effect size (Cohen's d) measures how different the two groups are. A value larger than 0.8 means the groups differ clearly. Features below this threshold are hard to classify with: `smoothness_mean`, `symmetry_mean`, `fractal_dimension_mean`, `texture_se`, `smoothness_se`, `compactness_se`, `concavity_se`, `symmetry_se`, `fractal_dimension_se` and `fractal_dimension_worst`.

<p align="center">
  <img src="images/task1_effect_size.png" width="460" alt="Effect size of each feature"><br>
  <em>Figure 3. Effect size of each feature.</em>
</p>

#### Variance

Variance measures how far the data spread around their mean. A (near-)zero variance means that a feature has the same or very similar values in all samples and therefore does not help classification.

<p align="center">
  <img src="images/task1_variance.png" width="460" alt="Variance of each feature"><br>
  <em>Figure 4. Variance of each feature.</em>
</p>

#### Correlation

Correlation measures how linearly related two features are, from −1 (negatively correlated) through 0 (uncorrelated) to 1 (positively correlated). If two features are highly correlated, one of them can be removed. For example, `perimeter_mean` is highly correlated with `radius_mean`.

<p align="center">
  <img src="images/task1_correlation_heatmap.png" width="520" alt="Pairwise correlation map"><br>
  <em>Figure 5. Pairwise correlation map of the 30 features.</em>
</p>

#### Covariance

Covariance shows how much two features change together. If the covariance between two features is large, the features are identical or very similar. For example, features with a high covariance with `area_mean` can be removed.

<p align="center">
  <img src="images/task1_covariance.png" width="300" alt="Feature pairs with highest covariance"><br>
  <em>Figure 6. Feature pairs with the highest covariance.</em>
</p>

### Best features and how they were determined

The five selected features are `perimeter_worst`, `area_worst`, `area_mean`, `texture_worst` and `area_se`. They were determined as follows:

1. **Score each feature.** All 30 features are ranked separately by histogram overlap (smaller overlap area is better), outlier count (fewer outliers are better) and effect size (larger is better).
2. **Combine the ranks.** The three ranks are summed into a total score, which gives an overall ranking from first to 30th.
3. **Variance filter.** Features with zero variance are deleted.
4. **Correlation and covariance filter.** Features with high correlation or covariance with the top-ranked features (`perimeter_worst`, `area_worst`, `area_mean`) are deleted, keeping one representative of each redundant group. Five features remain.

<p align="center">
  <img src="images/task1_feature_ranking.png" width="760" alt="Ranking of features by total score"><br>
  <em>Figure 7. Ranking of the 30 features by total score (lower is better).</em>
</p>

### Classifiers

- **Random Forest.** A random forest builds multiple decision trees on the training data and averages their predictions to reduce the loss. Instead of searching for the optimal cut point, it splits on randomly chosen features and cut points (`n_estimators=10`).
- **Support Vector Machine.** An SVM finds the hyperplane that maximises the margin between the classes, and a new sample is predicted from the side of the space it is mapped to. We use a linear kernel (`kernel="linear"`).

Both models are trained on the five selected features with an 80/20 train/test split (`test_size=0.2`, `random_state=0`).

### Results

| Model | Accuracy | Confusion matrix (rows = true, columns = predicted; order B, M) |
|-------|----------|------------------------------------------------------------------|
| Random Forest | **0.97** | B: 65 / 2, M: 1 / 46 |
| Linear SVM | 0.93 | B: 62 / 5, M: 3 / 44 |

<p align="center">
  <img src="images/task1_rf_svm_results.png" width="560" alt="Accuracy and confusion matrices of Random Forest and SVM"><br>
  <em>Figure 8. Accuracy and confusion matrices of Random Forest (left) and linear SVM (right).</em>
</p>

### Comparison of the two methods

Random Forest achieves higher accuracy than the SVM. Random forests handle multivariable problems well and are not sensitive to outliers, whereas SVMs are. Outliers were used to rank the features but were deliberately not removed from the data, which is a plausible reason for the lower SVM accuracy.

---

## Task 2: Deep Learning

**Notebook:** [`Task2_CNN.ipynb`](Task2_CNN.ipynb)

### Data description

The malaria cell image dataset from the U.S. National Library of Medicine [3] contains **27,558** cell images, with equal numbers of parasitized and uninfected cells. Infected cells show visible differences from healthy cells (typically darker stained parasite regions), and the deep learning model is trained to find these patterns.

<p align="center">
  <img src="images/task2_sample_cells.png" width="320" alt="Example parasitized and uninfected cells"><br>
  <em>Figure 9. Example parasitized (malaria) and uninfected (healthy) cell images.</em>
</p>

### Method

#### Data preprocessing

**Splitting data.** The original dataset contains only two class folders, so a custom Python script creates `training`, `validation` and `testing` sets, each with one sub-folder per class.

<p align="center">
  <img src="images/task2_folder_structure.png" width="420" alt="Original and new folder structure"><br>
  <em>Figure 10. Original (left) and new (right) folder structure for training, validation and testing.</em>
</p>

**Image augmentation.** Images are loaded with Keras `ImageDataGenerator` [4], which applies random transformations to the training images to produce new, altered versions. All images are resized to 64×64 and rescaled to [0, 1]. Validation and test images are rescaled only.

| Augmentation | Setting |
|--------------|---------|
| Rotation | ±20° |
| Zoom | 0.05 |
| Width / height shift | 0.05 |
| Shear | 0.05 |
| Horizontal flip | Yes |

**Flow from directory.** `flow_from_directory` infers the class of each image from the name of the folder it is stored in.

#### Model

- **Convolutional layers.** Three convolutional layers with 3×3 windows (32, 64 and 128 filters), each followed by 2×2 max pooling for spatial reduction. ReLU is used as the activation function.
- **Flatten layer.** Between the convolutional and fully connected layers, a flatten layer transforms the two-dimensional feature maps into a vector that can be fed into the fully connected classifier.
- **Fully connected layers.** Two dense layers (128 units, ReLU), each followed by dropout (0.3) to reduce over-fitting, and a final 2-unit sigmoid output layer for the two-class problem.

The model is compiled with the Adam optimizer and binary cross-entropy loss, and trained for **50 epochs** with a **batch size of 32**. A `ModelCheckpoint` callback keeps the weights with the best validation accuracy. Each epoch took approximately 212 seconds on a Colab TPU.

<p align="center">
  <img src="images/task2_cnn_architecture.png" width="260" alt="CNN architecture"><br>
  <em>Figure 11. CNN architecture with layer output shapes.</em>
</p>

#### Evaluation

The prediction generator returns predictions on the test set, from which the confusion matrix is computed. A formatted classification report is produced with scikit-learn's `classification_report` [5], and training loss and accuracy are plotted per epoch.

### Results

After the 50th epoch, the model reaches:

- **96.73%** accuracy on the training data
- **96.39%** accuracy on the validation data

The best checkpoint is saved and evaluated on unseen test data.

<p align="center">
  <img src="images/task2_training_log.png" width="760" alt="Training log of the last epochs"><br>
  <em>Figure 12. Training log of the final epochs.</em>
</p>

| Class | Precision | Recall | F1-score | Support |
|-------|-----------|--------|----------|---------|
| parasitized | 0.98 | 0.96 | 0.97 | 2,726 |
| uninfected | 0.96 | 0.98 | 0.97 | 2,786 |
| **accuracy** | | | **0.97** | 5,512 |
| macro avg | 0.97 | 0.97 | 0.97 | 5,512 |
| weighted avg | 0.97 | 0.97 | 0.97 | 5,512 |

<p align="center">
  <img src="images/task2_classification_report.png" width="480" alt="Classification report on the test set"><br>
  <em>Figure 13. Classification report on the test set.</em>
</p>

The model reaches 97% accuracy and a 97% F1-score on the test data, which suggests that it generalises well to unseen data. The training curves show high accuracy and low loss, with training and validation curves close together, so the model shows no signs of over- or under-fitting.

<p align="center">
  <img src="images/task2_training_curves.png" width="500" alt="Training and validation loss and accuracy"><br>
  <em>Figure 14. Training and validation loss/accuracy over 50 epochs.</em>
</p>

---

## Discussion

**Main difference between the two approaches.** In traditional machine learning, the input is structured data from which an algorithm can learn, and the data must be processed (here, feature selection) before training. The models become better at their function, but they still need guidance. In deep learning, algorithms are organised in layers of an artificial neural network, each layer providing a different representation. The network can learn from structured or unstructured data, such as images, and decide by itself which features matter, without manual feature design.

**Why this is a typical data science project.** In Task 1 we learn how to filter useful information from messy data by combining several statistics and then apply it to model training. Suitable feature selection helps both Random Forest and SVM to distinguish malignant from benign tumors and improves accuracy. In Task 2 we learn to process image data and use deep learning to read images and extract meaning from them. Both tasks match the aim of data science: obtaining meaningful information from data using mathematics, computing and statistics.

**Limitations.** Task 1 reports a single train/test split (114 test samples) and no hyper-parameter tuning; cross-validation would give more reliable estimates. Task 2 reports a single training run. Neither task is externally validated, so the results do not represent clinical performance.

---

## Getting Started

### Requirements

- Python 3
- Task 1: `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`
- Task 2: `tensorflow` / `keras`, `imutils`, `scikit-learn`, `matplotlib`, `numpy`

### Task 1

1. Download [`wdbc.data`](https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data) and place it next to the notebook (the notebook reads `wdbc.data`).
2. Open `Task1_Tumor_Diagnosis_with_ML.ipynb` in Jupyter or Google Colab and run all cells.

### Task 2

1. Download the [malaria cell image dataset](https://lhncbc.nlm.nih.gov/publication/pub9932) and split it into `training/`, `validation/` and `testing/` folders as shown in Figure 10.
2. Open `Task2_CNN.ipynb` in Google Colab (a GPU/TPU runtime is recommended).
3. Set `BASE_PATH` and the checkpoint `filepath` in the notebook to your own locations (the notebook mounts Google Drive by default).
4. Run all cells to train, evaluate and plot the results.

---

## References

1. Murphy, S. C. et al. Malaria diagnostics in clinical trials. *The American Journal of Tropical Medicine and Hygiene* 89(5), 824–839 (2013).
2. Street, W. N., Wolberg, W. H., Mangasarian, O. L. Nuclear feature extraction for breast tumor diagnosis. *IS&T/SPIE International Symposium on Electronic Imaging* (1993).
3. Malaria cell image dataset, U.S. National Library of Medicine. <https://lhncbc.nlm.nih.gov/publication/pub9932>
4. Keras image preprocessing. <https://keras.io/preprocessing/image/>
5. scikit-learn `classification_report`. <https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html>
