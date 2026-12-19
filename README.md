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
**Course Project | Classical Machine Learning**

Compared classification methods for heart disease prediction using the UCI Heart Disease dataset.

- Compared five classifiers: Logistic Regression, Support Vector Machine (SVM), K-Nearest Neighbours (KNN), Decision Tree, and Random Forest.
- Investigated how data preprocessing and the inclusion of additional datasets affected model performance.
- Focused on model comparison and understanding the impact of data preparation on classification results.

Dataset reference: [UCI Machine Learning Repository](https://archive.ics.uci.edu/)

---

### 3. Single-Cell RNA-seq Cell-Type Classification
**Personal Project | Classical Machine Learning and Biologically Informed Features**

Investigated how feature representation affects cell-type classification, comparing gene-level expression features with pathway-level features informed by biological knowledge.

**Research questions**
- How effectively can classical machine learning models classify cell types using gene-level scRNA-seq features?
- What changes in classification performance when gene expression is represented by biological pathway scores instead of individual genes?

**Dataset**
- Processed PBMC 3k dataset from the `scanpy` package.
- 2,638 cells, 1,838 genes, and eight cell types.
- Used the provider-processed dataset; quality control, normalisation, log transformation, highly variable gene selection, and scaling were not independently performed.
- Applied an 80/20 stratified train/test split and 5-fold cross-validation on the training set for model tuning.
- The dataset is from a single donor, and cells from the same donor were present in both training and test sets.

**Methods**
- Compared Logistic Regression, Random Forest, and SVM using gene-level expression features; also tried XGBoost with default settings.
- Used ANOVA F-test feature selection to retain the 1,000 most informative genes, followed by correlation-based redundancy reduction to obtain 997 genes.
- Tuned Logistic Regression and evaluated the gene-level model using macro F1, accounting for class imbalance.
- Constructed 30 immune-related Reactome pathway features using the average standardised expression of available genes in each pathway, and trained Logistic Regression on these scores.
- Compared pathway-level performance with 30-gene and 30-principal-component (PC) controls to investigate whether the performance gap was explained by feature count alone.
- Examined CD4/CD8 misclassification patterns and gene contributions to individual model predictions.

**Reported held-out test results**

| Feature representation / model | Accuracy | Macro F1 |
|---|---:|---:|
| Gene-level Logistic Regression (997 genes) | 0.943 | 0.925 |
| 30-gene Logistic Regression control | — | 0.926 |
| 30-PC Logistic Regression control | — | 0.940 |
| Reactome pathway Logistic Regression (30 pathways) | 0.782 | 0.698 |

Gene-level features and the 30-gene / 30-PC controls performed substantially better than the pathway-score model. The controls suggest that the lower feature count alone does not explain the performance gap. Potential factors include averaging genes within pathways, incomplete gene coverage in the processed dataset, and pathway selection; these were not individually tested. Pathway scores summarise gene expression and should not be interpreted as direct measurements of pathway activity.

**Limitations**
- The dataset contains cells from one donor, so performance on independent donors was not evaluated.
- Cell-type labels are based on graph-derived clusters, and the project did not independently validate these labels.
- Rare cell types have very few test samples, making their individual scores unstable.
- The analysis used processed data rather than a raw-count preprocessing pipeline.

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
