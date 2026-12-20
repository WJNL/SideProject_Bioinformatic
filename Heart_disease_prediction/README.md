# Comparing Five Classifiers and Preprocessing Strategies for Heart Disease Prediction on the UCI Heart Disease Data

**Minie Jung, Kunaphas Kongkitimanon, Wan-Ju Chang**

```
.
├── Heart_disease_prediction.ipynb   # Preprocessing, five classifiers, evaluation
├── images/                          # Figures used in this README
└── README.md
```

---

## Abstract

We compare five classifiers (multinomial logistic regression, support vector machine, k-nearest neighbors, decision tree and random forest) for predicting the presence of heart disease from the UCI Heart Disease data, and examine how preprocessing and evaluation choices affect their performance. Missing values are imputed, categorical variables one-hot encoded, outliers removed with an Elliptic Envelope, and features optionally normalized. Under 10-fold cross-validation, accuracies lie between about 0.55 and 0.61. The best single result is an accuracy of 67%, obtained with multinomial logistic regression on the Cleveland data without cross-validation. Normalization mainly benefits the distance-based KNN classifier.

**Keywords:** heart disease, multiclass classification, missing-value imputation, outlier detection, normalization, cross-validation

---

## 1. Introduction

Predicting the presence of heart disease from routine clinical measurements is a standard application of supervised learning in medicine. We use the heart disease database of the UCI Machine Learning Repository [4]. Although it comprises 76 attributes, all published experiments use a subset of 14, which we adopt. The target is an integer from 0 (no presence) to 4, so the task is five-class classification.

Our aims are to train five classifiers on this data, compare their results, and examine the advantages and disadvantages of different data-processing methods and of using more data, since suitable preprocessing may improve classifier performance.

---

## 2. Materials and Methods

### 2.1 Data

We use two versions of the database: the Cleveland subset (`processed.cleveland.data`, 303 patients) and the merged data from all collection sites (`processed.merged.data`). The 13 predictors are age, sex, chest pain type (`cp`, 4 values), resting blood pressure (`trestbps`), serum cholesterol (`chol`, mg/dl), fasting blood sugar above 120 mg/dl (`fbs`), resting electrocardiographic results (`restecg`, values 0 to 2), maximum heart rate achieved (`thalach`), exercise-induced angina (`exang`), ST depression induced by exercise relative to rest (`oldpeak`), the slope of the peak exercise ST segment (`slope`), the number of major vessels colored by fluoroscopy (`ca`, 0 to 3) and thalassemia status (`thal`: 3 = normal, 6 = fixed defect, 7 = reversible defect).

### 2.2 Preprocessing

**Missing values.** In the Cleveland data only `ca` (4 values, 1.3%) and `thal` (2 values, 0.7%) are incomplete, whereas the merged data contain considerably more missing values. We apply univariate imputation [2]: the median for `thal` and the mean for the other features, rounded to the precision of the original data.

**Encoding.** Features coded by integers but without numeric meaning (`cp`, `restecg`, `slope`, `thal`) could be treated as continuous by a model, so we one-hot encode them (e.g. `[0, 1]` becomes `[[1, 0], [0, 1]]`), which gives 22 input features.

**Outliers.** We fit an Elliptic Envelope [1], which models the data as a multivariate Gaussian, describes them with an ellipsoid and flags points far from it as outliers (contamination 0.1). On the Cleveland data this removes 31 of 303 samples.

**Normalization.** Features differ in scale, which matters for distance- and margin-based methods. In the normalized setting, `age`, `trestbps`, `chol`, `thalach` and `oldpeak` are mean-centered and divided by their range. We evaluate every model both with and without this step.

### 2.3 Classifiers

Table 1 lists the classifiers and settings. Hyper-parameters were chosen by limited manual testing: *k* = 3 for KNN and a maximum depth of 4 for the decision tree gave the best results among the values tried. The random forest was left at its defaults, since averaging over trees already limits over-fitting.

**Table 1.** Classifiers and their settings.

| Classifier | Principle | Settings |
|------------|-----------|----------|
| Multinomial logistic regression (MLR) [3] | Linear model that estimates the probability of each class from a linear combination of the features | `multi_class="multinomial"`, `solver="newton-cg"` |
| Support vector machine (SVM) | Maximum-margin separating hyperplane | RBF kernel, suited to classes that are not linearly separable |
| K-nearest neighbors (KNN) | Majority label of the *k* closest training samples | *k* = 3 |
| Decision tree (DT) | Sequence of feature-based decision rules chosen by an attribute selection measure | Entropy criterion, maximum depth 4 |
| Random forest (RF) | Average of many randomized decision trees | Defaults (Gini impurity) |

### 2.4 Evaluation

We evaluate in two ways. First, **10-fold cross-validation** with shuffled data, from which the mean accuracy, weighted F1-score, precision and recall across folds are reported. Second, a **hold-out evaluation** with an 80/20 train/test split (`random_state=0`), reporting accuracy and the 5 × 5 confusion matrix. We varied three factors independently: dataset (Cleveland or merged), normalization (with or without) and validation scheme (with or without cross-validation).

---

## 3. Results

Under 10-fold cross-validation, all five classifiers perform similarly, with accuracies of about 0.55 to 0.61 (Figure 1). Multinomial logistic regression achieves the highest F1-score, while the decision tree is lowest on accuracy and F1. Because the F1-score is a weighted combination of precision and recall, we rely on it more than on accuracy alone.

<p align="center">
  <img src="images/performance_metrics.png" width="540" alt="Accuracy, F1, precision and recall of each method"><br>
  <em><b>Figure 1.</b> Accuracy, F1-score, precision and recall of the five classifiers under 10-fold cross-validation.</em>
</p>

The effect of the processing choices is shown in Figure 2. For most classifiers, normalization does not change accuracy significantly. The exception is KNN, which improves after normalization under cross-validation, as expected for a method that depends on distances between samples. Without cross-validation, normalization makes no visible difference on the Cleveland data. On the merged data without normalization, the SVM and KNN fall noticeably below the other methods. The best result overall, an accuracy of **67%**, was obtained with multinomial logistic regression on the Cleveland data without cross-validation.

<p align="center">
  <img src="images/accuracy_by_setting.png" width="720" alt="Accuracy for different datasets and settings"><br>
  <em><b>Figure 2.</b> Accuracy of LR, SVM, KNN, DT and RF on the Cleveland and merged datasets, with and without normalization (columns) and with and without 10-fold cross-validation (rows). Error bars show the standard deviation across folds.</em>
</p>

---

## 4. Discussion

**Classifier comparison.** No classifier clearly dominates. The differences between methods are small compared with the fold-to-fold variation (the error bars in Figure 2 reach about 0.2 for some methods on the Cleveland data), and the hold-out test set is small, so the ranking should be read cautiously. Each method has characteristic strengths and weaknesses. Logistic regression gives probabilistic outputs and can be regularized, but underperforms with complex, non-linear decision boundaries. SVMs can model non-linear boundaries and resist over-fitting, but are memory-intensive, difficult to tune because of the kernel choice, and scale poorly to larger datasets. KNN needs no training and accepts new data easily, but degrades with many dimensions or large datasets and fails without feature scaling. Decision trees are interpretable and tolerate missing values, but small data changes can alter their structure. Random forests handle many input variables and provide feature-importance estimates, but are hard to interpret. That logistic regression, the simplest of the five, performs best is consistent with a small dataset in which more flexible models have little to gain.

**Effect of preprocessing.** The sensitivity of KNN to normalization illustrates that preprocessing should be matched to the algorithm. The larger share of missing values in the merged data makes imputation more influential there, and in our experiments more data did not translate into better accuracy.

**Limitations.** Accuracy is modest for a five-class problem, with a small Cleveland test set. The cross-validation folds are shuffled without a fixed seed, so repeated runs give slightly different scores. Hyper-parameters were tuned manually and only for KNN and the decision tree.

**Future work.** Automatic hyper-parameter search (for example over kernels), avoiding the dummy-variable trap in the one-hot encoding, and methods that respect the ordered nature of the target, such as ordinal logistic regression, may improve performance and fit the data better than a nominal multiclass model.

---

## 5. Conclusion

Five standard classifiers reach similar accuracy on the UCI heart disease data, with multinomial logistic regression performing best (67% without cross-validation). Preprocessing matters mainly for KNN, which benefits from normalization. Reliable conclusions about the ranking of methods would require a larger sample, repeated cross-validation and systematic tuning.

---

## Reproducibility

**Requirements:** Python 3; `numpy`, `pandas`, `scikit-learn`, `seaborn`, `matplotlib`; `pydotplus` and Graphviz for the decision-tree plot.

1. Download `processed.cleveland.data` and `processed.merged.data` from the [UCI Heart Disease repository](https://archive.ics.uci.edu/ml/datasets/Heart+Disease) and place them next to the notebook (or upload them to Google Colab).
2. Open `Heart_disease_prediction.ipynb` and set the file path in the loading cell to the Cleveland or merged file.
3. Run the preprocessing cells, then the splitting cell for the setting you want: without normalization or with normalization.
4. Run the model-building and evaluation cells, with and/or without k-fold cross-validation.

---

## References

1. Elliptic Envelope. scikit-learn: Novelty and outlier detection. <https://scikit-learn.org/stable/modules/outlier_detection.html>
2. Imputation of missing values. scikit-learn. <https://scikit-learn.org/stable/modules/impute.html>
3. Multinomial logistic regression. Wikipedia. <https://en.wikipedia.org/wiki/Multinomial_logistic_regression>
4. UCI Heart Disease dataset. <https://archive.ics.uci.edu/ml/datasets/Heart+Disease>
