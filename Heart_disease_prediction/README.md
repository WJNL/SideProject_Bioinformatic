# Project 1 _ Heart disease prediction

contributor: Minie Jung, Kunaphas Kongkitimanon, Wan-Ju Chang

## The goal of the project

Based on the available heart disease dataset from UCI machine learning,
we develop models by training five different classifiers to predict the presence 
of heart disease in the patient. We also compare and analyze the results of heart disease prediction. Moreover, we also conduct further analysis to see the advantages and disadvantages of using various data processing methods and more datasets. In addition, cooperating with preprocessing can aid to improve the procession of classifiers.

## Machine learning methods
* Multinomial Logistic Regression
* Support Vector Machines 
* K-Nearest Neighbor
* Decision Trees
* Random Forest

## Data description
This database contains 76 attributes, but all published experiments refer to using a subset of 14 of them.
Attribute Information:
1. age
2. sex
3. chest pain type (4 values)
4. resting blood pressure
5. serum cholesterol in mg/dl
6. fasting blood sugar > 120 mg/dl
7. resting electrocardiographic results (values 0,1,2)
8. maximum heart rate achieved
9. exercise-induced angina
10. oldpeak = ST depression induced by exercise relative to rest
11. the slope of the peak exercise ST segment
12. number of major vessels (0-3) colored by fluoroscopy
13. thal: 3 = normal; 6 = fixed defect; 7 = reversible defect 14. target: integer valued from 0 (no presence) to 4

## How to run 
1. Upload the code ("Heart_disease_prediction.ipynb") to colab
2. Upload desired datasets ("process.merged.data" and "process.cleveland.data") to colab 
3. Change the file path to process.merged.data or process.cleveland.data to perform analysis
4. Run the analysis separately according to your needs. (Take care of data split. There are two option : without normalization, with normalization)
5. Happy analyzing!!


