# Bioinformatics & Machine Learning Side Projects

This repository contains three machine-learning projects completed through coursework and independent exploration. They cover biomedical classification using structured clinical data, image-based cell classification, and single-cell gene- and pathway-level feature representations.

## Projects

### 1. Breast Cancer Classification & Malaria Cell Image Detection
**Team Course Project**

- **Breast cancer classification:** Explored the Breast Cancer Wisconsin dataset, performed statistical analysis and feature ranking on 30 numeric nucleus features, and selected five features after considering variance, correlation, covariance, and discriminatory power. Compared Random Forest and linear SVM, achieving 97% and 93% accuracy, respectively.
- **Malaria cell image classification:** Worked with 27,558 balanced parasitized and uninfected cell images. Applied image augmentation and resizing, and implemented a CNN-based classifier, achieving 97% test accuracy and a 97% test F1-score.

### 2. Heart Disease Prediction
**Course Project**

Compared five classifiers—Logistic Regression, SVM, K-Nearest Neighbours, Decision Tree, and Random Forest—on the UCI heart disease dataset. Investigated how data preprocessing and the inclusion of additional datasets affected model performance.

### 3. Single-Cell RNA-seq Cell-Type Classification: Genes vs. Biological Pathways
**Personal Project**

Used classical machine learning to classify eight PBMC cell types from the processed PBMC 3k scRNA-seq dataset (2,638 cells, 1,838 highly variable genes), comparing gene-level expression features with Reactome pathway scores.

- **Gene-level models:** Applied ANOVA F-test feature selection and correlation-based redundancy filtering, retaining 997 genes. Compared Logistic Regression, SVM, and Random Forest; tuned Logistic Regression achieved 94.3% test accuracy and 0.925 test macro F1.
- **Pathway-level model:** Represented cells using 30 immune-related Reactome pathway scores based on average standardised expression. Logistic Regression achieved 0.782 test accuracy and 0.698 test macro F1.
- **Feature-count controls:** Compared the pathway model with 30-gene and 30-principal-component controls, which achieved test macro F1 scores of 0.926 and 0.940. This suggested that the pathway model's performance gap was not explained by feature count alone.
- **Model error analysis:** Examined CD4/CD8 T-cell misclassification and analysed gene contributions to Logistic Regression decisions, distinguishing model-level explanations from biological causation.

**Key takeaway:** Biological pathway-based features did not automatically improve classification performance or interpretability in this experiment. The results motivated further exploration of approaches that incorporate biological structure directly into model design.

**Limitations:** The analysis used one processed PBMC dataset from a single donor, with no independent-donor validation. Pathway scores were simple averages and pathway gene coverage was limited; results should therefore be treated as an exploratory comparison rather than evidence of generalisable cell-type prediction.

## Tools & Libraries

- Python
- scikit-learn
- Scanpy
- pandas, NumPy
- Network / statistical and plotting tools as used in the individual notebooks

## Repository Contents

Each project’s notebook, code, and supporting materials are organised in its respective project folder. Please refer to the project files for implementation details.
