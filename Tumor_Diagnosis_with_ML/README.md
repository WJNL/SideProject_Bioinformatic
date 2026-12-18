# Project 2 _ Tumor diagnosis

Contributor: Minie Jung, Kunaphas Kongkitimanon, Wan-Ju Chang 

## The goal of the project

* Classifying benign tumor and malignant tumor in breath cancer cell with machine learning

## Scientific background
There are two types of breast tumors. Benign tumors are non-cancerous and grow abnormally, but they do not spread to surrounding tissue. Malignant tumors are cancerous and life threatening because they damage surrounding tissues.
In a paper “Nuclear Feature Extraction For Breast Tumor Diagnosis” by W. Nick Street et al., the authors extract features from a set of cells to create a system for distinguishing diagnosis of breast tumors, benign or malignant. To compute features, they isolated each cell from image using snake model, and analyzed nuclear size, shape and texture.

## Machine learning methods
* Support Vector Machines
* Random Forest

## Data description
This database contains 32 attributes. For each feature, except ID and diagnosis, there are mean value, worst value and standard error(se).
Attribute Information :
1. ID
2. diagnosis : malignant, benign
3, 13, 23. radius mean, se, worst
4, 14, 24. texture mean, se, worst
5, 15, 25. perimeter mean, se, worst
6, 16, 26. area mean, se, worst
7, 17, 27. smoothness mean, se, worst
8, 18, 28. compactness mean, se, worst
9, 19, 29. concavity mean, se, worst
10, 20, 30. concave points mean, se, worst
11, 21, 31. symmetry mean, se, worst
12, 22, 32. fractal dimension mean, se, worst

Original Data: https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data


## How to run 

1. Upload the code ("Tumor_Diagnosis_with_ML.ipynb") to colab
2. Upload desired datasets (wbcd.data) to colab 
3. Run the analysis.
4. Happy analyzing!!



