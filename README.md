## Overview
This project investigates the paper "impact of data preprocessing techniques on machine learning models for income prediction". It uses the UCI adult dataset. the dataset is used for binary classification of annual income for people that make >50K and <=50K.

## Dataset

The Adults dataset is sources directly from the UCI Machine Learning Repository using `ucimlrepo`. It contains 48,842 records and 14 features that are listed below.

## Dataset Features
| Feature | Data Type | Description |
|---|---|---|
| age | Integer | Age of the individual |
| workclass | Categorical | Type of employment |
| fnlwgt | Integer | Final sampling weight assigned to the individual |
| education | Categorical | Highest level of education completed |
| education-num | Integer | Numerical representation of education level |
| marital-status | Categorical | Marital status of the individual |
| occupation | Categorical | Type of occupation |
| relationship | Categorical | Relationship within the household |
| race | Categorical | Racial classification |
| sex | Binary | Recorded sex of the individual |
| capital-gain | Integer | Income from capital gains |
| capital-loss | Integer | Losses from capital investments |
| hours-per-week | Integer | Number of hours worked per week |
| native-country | Categorical | Country of origin |
| income | Binary (Target) | Annual income classification (<=50K or >50K) |
### Dataset Sources

* [Adult Dataset](https://archive.ics.uci.edu/dataset/2/adult)
* [ucimlrepo](https://github.com/uci-ml-repo/ucimlrepo)
*   Dataset DOI: [https://doi.org/10.24432/C5XW20](https://doi.org/10.24432/C5XW20)



```
from ucimlrepo import fetch_ucirepo

# fetch dataset
adult = fetch_ucirepo(id=2)

# data (as pandas dataframes)
X = adult.data.features
y = adult.data.targets

# metadata
print(adult.metadata)

# variable information
print(adult.variables)

```

The dataset is directly accessed using this code. this way of access is directly from the website python import.

## Dependencies

The version list below are the latest stable version that are need for the program to run.

| Library | Version | Purpose |
|---|---|---|
| PySpark | 4.3.0 | Distributed data processing |
| ucimlrepo | 0.0.7 | Dataset retrieval |
| Pandas | 3.1.1 | Data manipulation and analysis |
| NumPy | 2.5.5 | Numerical computations |
| Matplotlib | 3.11.2 | Data visualization |
| Seaborn | 0.13.2 | Statistical data visualization |
| Scikit-learn | 1.9.1 | Data preprocessing, model training, and evaluation |
| SciPy | 1.18.1 | Statistical significance testing |

## Installation

Below is the Bash and the python installation
```
!pip install -q pyspark

!pip install ucimlrepo
```

### Python Imports

```
from ucimlrepo import fetch_ucirepo
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import RobustScaler, OneHotEncoder, PowerTransformer, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
&nbsp;&nbsp;&nbsp;&nbsp;accuracy_score, precision_score, recall_score, f1_score,
&nbsp;&nbsp;&nbsp;&nbsp;roc_auc_score, log_loss, roc_curve, auc,
&nbsp;&nbsp;&nbsp;&nbsp;precision_recall_curve, average_precision_score
)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import VarianceThreshold
from scipy.stats import ttest_rel, wilcoxon
```
## Data Preprocessing

Below are all the import tools used through the preprocessing on the baseline and the optimized experiments.

| Preprocessing Technique | Implementation | Purpose |
|---|---|---|
| Missing Value Imputation | `SimpleImputer` | Replaces missing numerical and categorical values |
| One-Hot Encoding | `OneHotEncoder` | Converts categorical features into binary numerical representations |
| Standard Scaling | `StandardScaler` | Standardizes numerical features to zero mean and unit variance |
| Robust Scaling | `RobustScaler` | Scales numerical features using the median and interquartile range, reducing the influence of outliers |
| Power Transformation | `PowerTransformer` | Reduces skewness and stabilizes variance in numerical features |
| Variance Threshold | `VarianceThreshold` | Removes features with variance below a specified threshold |
| Column Transformation | `ColumnTransformer` | Applies different preprocessing techniques to numerical and categorical features |
| Preprocessing Pipeline | `Pipeline` | Combines preprocessing and model training into a workflow protected against data leakage|


## train and validation

below is the two technique that are used for splitting and validating the data are the data is cleaned.

| Preprocessing Technique | Implementation | Purpose |
|---|---|---|
| Train-Test Split | `train_test_split` | Divides the dataset into training and testing subsets |
| Stratified K-Fold Cross-Validation | `StratifiedKFold` | Maintains class proportions across cross-validation folds |

## The Models

Below are the four models that are being used within the project. They are consistent with the reference paper.

*   Logistic Regression (`LogisticRegression`)
*   Linear Support Vector Classifier (`LinearSVC`)
*   Random Forest Classifier (`RandomForestClassifier`)
*   Histogram-based Gradient Boosting (`HistGradientBoostingClassifier`)

## Statistical Metrics

Below are the two techniques used to evaluate the optimization with this project.

* `ttest_rel`: Paired t-test is used to compare two matching metrics in both the baseline and optimized models.
* `wilcoxon`: wilcoxon signed-rank test is used to show the difference in the baseline and the optimized models.

## Dataset reference
Becker, B., & Kohavi, R. (1996). Adult [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20
