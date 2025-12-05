import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneOut, GridSearchCV
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import ElasticNetCV
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor, VotingRegressor, BaggingRegressor
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import pandas as pd
from sklearn.model_selection import cross_val_score, KFold
from sklearn.model_selection import train_test_split, KFold, cross_val_score, cross_val_predict, cross_validate, learning_curve
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler, MaxAbsScaler
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score, roc_curve, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
import seaborn as sns
import os
import  skopt
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_squared_log_error, r2_score, explained_variance_score
from xgboost import XGBRegressor
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from yellowbrick.regressor import cooks_distance, CooksDistance
########################################################################################
########################################################################################
output_directory = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training'
data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')
#data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_control.txt',sep='\s+')
feature_data_1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
group1 = pd.concat([data_group1, feature_data_1])

data_group2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T1.txt',sep='\s+')
#data_group2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_patient_T1.txtt',sep='\s+')
feature_data_2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')
data1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')
#data_group2.insert(0,"Condition",1)
group2 = pd.concat([data_group2, feature_data_2])

data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T2.txt',sep='\s+')
#data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_patient_T2.txtt',sep='\s+')
feature_data_3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T2_Metadata.txt',sep='\s+')
group4 = pd.concat([data_group3, feature_data_3], axis=0)
data1 = data_group2.join(feature_data_2, lsuffix='_data_group2', rsuffix='_feature_data_2')
#data1 = pd.concat([group1,group2])
#data1 = pd.concat([data_group2, feature_data_2], axis= 0)
print (data1)
len(data1)

#data1 = pd.concat([group1,group2])
constant = 0.000006

data = data1.fillna(constant)
data
#data = np.log10(data.replace(0,constant))
data = data.replace(0, constant)
#data = group2.fillna(constant)
#print(data)
X = data.drop('BMI', axis=1)
features = X.columns   # ['feature_names']
#print(features)
#y = data['Condition']
y = data['BMI']
'''
# Handling Outliers using IQR method
Q1 = X.quantile(0.25)
Q3 = X.quantile(0.75)
IQR = Q3 - Q1
X = X[~((X < (Q1 - 1.5 * IQR)) | (X > (Q3 + 1.5 * IQR))).any(axis=1)]
y = y[X.index]
# Scaling using Robust Scaler
scaler = RobustScaler()
X_scaled = scaler.fit_transform(X)
# 2. Data Splitting using LOOCV
loo = LeaveOneOut()
# ElasticNet
elastic_net = ElasticNetCV(l1_ratio=[.1, .5, .7, .9, .95, .99, 1], cv=loo)
elastic_net.fit(X_scaled, y)
# SVM with RBF Kernel
parameters_svm = {'C': [0.1, 1, 10, 100], 'gamma': [0.01, 0.1, 1, 10]}
svr = SVR(kernel='rbf')
grid_search_svm = GridSearchCV(svr, parameters_svm, cv=loo, scoring='neg_mean_squared_error')
#grid_search_svm = GridSearchCV(svr, parameters_svm, cv=loo)
grid_search_svm.fit(X_scaled, y)
# Random Forest
parameters_rf = {'n_estimators': [10, 50, 100], 'max_depth': [None, 5, 10]}
rf = RandomForestRegressor()
grid_search_rf = GridSearchCV(rf, parameters_rf, cv=loo)
grid_search_rf.fit(X_scaled, y)
# XGBoost
parameters_xgb = {
    'learning_rate': [0.01, 0.05, 0.1],
    'n_estimators': [50, 100, 150],
    'max_depth': [3, 5, 7]
}
xgb_model = xgb.XGBRegressor()
grid_search_xgb = GridSearchCV(xgb_model, parameters_xgb, cv=loo)
grid_search_xgb.fit(X_scaled, y)

# Evaluate the models using the best_score_ attribute of GridSearchCV
print("ElasticNet Best Score: ", elastic_net.score(X_scaled, y))
print("SVM Best Score: ", grid_search_svm.best_score_)
print("Random Forest Best Score: ", grid_search_rf.best_score_)
print("XGBoost Best Score: ", grid_search_xgb.best_score_)
'''

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.preprocessing import RobustScaler, PolynomialFeatures
from sklearn.linear_model import Ridge, Lasso, ElasticNet, BayesianRidge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error

# Assuming df is your DataFrame
# df = pd.read_csv('your_data.csv')
# X = df.drop('target_column', axis=1)
# y = df['target_column']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scaling
scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Cross-validation scheme
kf = KFold(n_splits=5, shuffle=True, random_state=42)

# Define models
models = {
    "Ridge": Ridge(),
    "Lasso": Lasso(),
    "ElasticNet": ElasticNet(max_iter=50000, tol=1e-6),
    "BayesianRidge": BayesianRidge(),
    "KNN": KNeighborsRegressor(),
    "SVM Linear": SVR(kernel="linear"),
    "SVM RBF": SVR(kernel="rbf"),
    "Random Forest": RandomForestRegressor(),
    "Polynomial Regression": make_pipeline(PolynomialFeatures(), Ridge())
}

# Hyperparameters (expanded for granularity)
params = {
    "Ridge": {"alpha": [0.0001, 0.001, 0.01, 0.1, 1, 10, 100]},
    "Lasso": {"alpha": [0.0001, 0.001, 0.01, 0.1, 1, 10, 100]},
    "ElasticNet": {
        "alpha": [0.0001, 0.001, 0.01, 0.1, 1, 10],
        "l1_ratio": np.linspace(0.1, 1, 10)
    },
    "BayesianRidge": {},
    "KNN": {"n_neighbors": range(1, 15)},
    "SVM Linear": {"C": [0.01, 0.1, 1, 10], "epsilon": [0.01, 0.1, 0.5, 1]},
    "SVM RBF": {"C": [0.01, 0.1, 1, 10], "gamma": [0.01, 0.1, 1], "epsilon": [0.01, 0.1, 0.5, 1]},
    "Random Forest": {
        "n_estimators": [50, 100, 200],
        "max_depth": [None, 10, 20, 30],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4]
    },
    "Polynomial Regression": {
        "polynomialfeatures__degree": [2, 3, 4],
        "ridge__alpha": [0.01, 0.1, 1, 10, 100]
    }
}

# Train and evaluate models
results = {}
for name, model in models.items():
    grid = GridSearchCV(model, params[name], cv=kf, scoring="neg_mean_squared_error")
    grid.fit(X_train_scaled, y_train)

    y_pred = grid.predict(X_test_scaled)
    mse = mean_squared_error(y_test, y_pred)
    r2_score_ = r2_score(y_test, y_pred)
    explained_variance_score_ = explained_variance_score(y_test, y_pred)

    results[name] = {
        "Best Params": grid.best_params_,
        "MSE": mse,
        'Rsquare': r2_score_,
        'explained_Variance': explained_variance_score_
    }
for name, result in results.items():
    print(f"Model: {name}")
    print(f"Best Parameters: {result['Best Params']}")
    print(f"Test MSE: {result['MSE']}\n")
    print(f"explained variance: {result['Rsquare']}\n")
    print(f"Rsqaure : {result['explained_Variance']}\n")


