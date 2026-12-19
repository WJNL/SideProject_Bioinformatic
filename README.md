# Bioinformatics & Biomedical Data Science Side Projects

This repository contains three academic and personal projects exploring machine learning and computational analysis of biomedical data. The projects cover structured biomedical data, cell-image classification, and single-cell RNA-seq.

> **Project context:** The breast cancer/malaria and heart disease projects were completed as course projects. The PBMC single-cell classification project is an independent side project.

## Projects

### 1. Breast Cancer Classification & Malaria Cell Image Detection
**Team Course Project | Traditional Machine Learning and Deep Learning**

This project explored two biomedical classification tasks: distinguishing benign from malignant breast tumours using structured numerical features, and identifying parasitized versus uninfected cells from microscopy images.

**Breast cancer classification**
- Dataset: Breast Cancer Wisconsin dataset, containing 30 numerical nucleus features alongside diagnosis labels.
- Explored feature distributions using histograms, outlier analysis, and effect size.
- Ranked features and reduced redundancy by considering variance, correlation, and covariance.
- Selected five features: `perimeter_worst`, `area_worst`, `area_mean`, `texture_worst`, and `area_se`.
- Compared Random Forest and linear Support Vector Machine (SVM).

| Model | Accuracy |
|---|---:|
| Random Forest | 97% |
| Linear SVM | 93% |

**Malaria cell image classification**
- Dataset: 27,558 balanced cell images from the U.S. National Library of Medicine (NLM).
- Organised images into training, validation, and test sets using a custom Python script.
- Applied image augmentation with Keras `ImageDataGenerator`, including rotation, shearing, translation, and zoom; resized images to 64 × 64 pixels.
- Trained a CNN with convolutional and max-pooling layers, fully connected layers, dropout, and a sigmoid output.
- Training setup: 50 epochs, batch size 32, binary cross-entropy, Google Colab TPU.

**Reported test result:** 97% accuracy and 97% F1-score.

Dataset reference: [NLM Malaria Cell Image Dataset](https://lhncbc.nlm.nih.gov/publication/pub9932)

---

### 2. Heart Disease Prediction
**Team Course Project | Classical Machine Learning**

Compared classification methods for heart disease prediction using the UCI Heart Disease dataset.

- Compared five classifiers: Logistic Regression, Support Vector Machine (SVM), K-Nearest Neighbours (KNN), Decision Tree, and Random Forest.
- Investigated how data preprocessing and the inclusion of additional datasets affected model performance.
- Focused on model comparison and understanding the impact of data preparation on classification results.

Dataset reference: [UCI Machine Learning Repository](https://archive.ics.uci.edu/)

---

### 3. Single-Cell RNA-seq Cell-Type Classification
**Personal Project | Classical Machine Learning and Biologically Informed Features**

Investigated how feature representation affects cell-type classification performance, comparing gene-level expression features with pathway-level features informed by biological knowledge.

**Research questions**
- How effectively can classical machine learning models classify cell types using gene-level scRNA-seq features?
- How does pathway-based feature representation affect classification performance compared with gene-level features?

**Dataset**
- Processed PBMC 3k dataset from the `scanpy` package.
- 2,638 cells, 1,838 genes, and eight annotated cell types.
- Used the provider-processed dataset; preprocessing and quality control were not independently performed in this project.
- Applied a stratified train/test split and cross-validation for model selection.

**Methods**
- Compared Logistic Regression, Random Forest, SVM, and XGBoost using gene-level features.
- Tuned Logistic Regression and selected 997 genes for the final gene-level model.
- Constructed 30 pathway-level features from immune-related Reactome pathways using mean standardised expression of matched genes.
- Compared gene-level and pathway-level performance, and explored feature-count controls using 30-gene and 30-principal-component (PC) representations.
- Used macro F1 as a primary metric due to class imbalance.

**Reported held-out test results**

| Feature representation / model | Accuracy | Macro F1 |
|---|---:|---:|
| Gene-level Logistic Regression (997 genes) | 0.943 | 0.925 |
| Reactome pathway scores (30 pathways) | 0.778 | 0.697 |

Gene-level features performed better in this classification task. The pathway-level experiment was an initial exploration of biologically informed feature construction and its potential trade-offs. Pathway scores represent summarised gene expression and should not be interpreted as direct measurements of pathway activity.

**Notebook and detailed analysis:** `Single_cell_ML_project_clean.ipynb` (if included in this repository).

---

## Skills and Tools

- **Programming & data analysis:** Python, pandas, NumPy
- **Classical machine learning:** scikit-learn, Logistic Regression, Random Forest, SVM, KNN, Decision Tree, XGBoost
- **Deep learning & image analysis:** CNN, Keras, image augmentation
- **Bioinformatics:** scRNA-seq data analysis, cell-type classification, pathway-based feature construction, Reactome
- **Exploratory analysis & evaluation:** feature analysis, cross-validation, confusion matrices, accuracy, F1-score, macro F1
- **Computational tools:** Notebook workflows, Google Colab TPU

## Notes

These projects were conducted for academic learning and exploration. Reported metrics are project-specific results and should not be interpreted as clinical validation or evidence of deployment-ready diagnostic models.
