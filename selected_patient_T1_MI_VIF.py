import skopt
from sklearn.linear_model import BayesianRidge
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_regression
from sklearn.metrics import mean_squared_error, explained_variance_score, r2_score, mean_absolute_error, median_absolute_error
import numpy as np
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.model_selection import KFold, learning_curve
from sklearn.preprocessing import StandardScaler, RobustScaler, PowerTransformer
from sklearn.neighbors import KNeighborsRegressor, NearestNeighbors
from sklearn.metrics import r2_score, mean_squared_error, explained_variance_score
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import BayesianRidge
from sklearn.feature_selection import RFE
from sklearn.metrics import mean_squared_error
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.datasets import load_diabetes
from sklearn.model_selection import KFold, GridSearchCV, cross_val_score
from sklearn.linear_model import BayesianRidge
from sklearn.feature_selection import RFECV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import BayesianRidge
from sklearn.model_selection import KFold
from sklearn.feature_selection import RFECV
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import BaggingRegressor
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.metrics import mean_squared_error, explained_variance_score, r2_score, mean_absolute_error, median_absolute_error
from sklearn.preprocessing import PowerTransformer
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import ElasticNet
from skopt import BayesSearchCV
data_group2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T1.txt',sep='\s+')
#data_group2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_patient_T1.txtt',sep='\s+')
feature_data_2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')
data2_ = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')
#data_group2.insert(0,"Condition",1)
onecolumn = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/one_column_patient1.csv', sep ='\s+')
data2 = pd.concat([onecolumn, feature_data_2], axis='columns')
data11 = pd.concat([data2,  data_group2], axis= 'columns')

selected_features= pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Patient_T1_MI_kfold.txt', sep ='\s+')
selected_predictors = pd.concat([data11[selected_features.iloc[:,0]], data11['BMI']], axis='columns')
data2_

constant = 0.0000009
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
imputer = IterativeImputer(random_state=0)
data11_imputed = imputer.fit_transform(data11)
data11_ = pd.DataFrame(data11_imputed, columns=data11.columns)
#data = np.log(data11_.replace(0,constant))
dataas = (data11_.replace(0,constant))


list_of_feature = []
X = dataas.drop(['BMI'], axis= 1)
y = dataas['BMI']
feature_names = X.columns
outer_scores = []
mse_scores = []
explained_var_scores = []
rsquare_score = []
rmse_scores = []
mae_scores = []
medae_scores = []

kf = KFold(n_splits=10, shuffle=True, random_state=42)
param_dist = {'tol': [1e-3,1e-1], 'max_iter': [300,1000], 'lambda_2': [1e-4,10,100,500,800,2000], 'lambda_1': [0.00001,10,100,500,800,2000], 'compute_score': [True], 'alpha_2': [1e-4,10,100,500,800,2000], 'alpha_1': [1e-4,10,100,500,800,2000]}
from sklearn.pipeline import Pipeline
fold_results = []
for train_index, test_index in kf.split(X):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]
    # Scale the target variable for training set and keep the transformer
    y_scaler = StandardScaler()
    y_train_scaled = y_scaler.fit_transform(y_train.values.reshape(-1, 1)).ravel()
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('br', BayesianRidge())
    ])
    param_dist_pipeline = {'br__' + key: value for key, value in param_dist.items()}
    random_search = BayesSearchCV(
        pipeline,
        search_spaces=param_dist_pipeline,
        n_iter=10,
        scoring='neg_mean_squared_error',
        refit=True,
        cv=10,
        n_jobs=-1,
        random_state=42
    )
    random_search.fit(X_train, y_train_scaled)
    y_pred_train_scaled = random_search.predict(X_train)
    y_pred_train_original = y_scaler.inverse_transform(y_pred_train_scaled.reshape(-1, 1)).ravel()
    # Transform y_test using the transformer fitted on y_train
    y_test_scaled = y_scaler.transform(y_test.values.reshape(-1, 1)).ravel()
    y_pred_test_scaled = random_search.predict(X_test)
    y_pred_test_original = y_scaler.inverse_transform(y_pred_test_scaled.reshape(-1, 1)).ravel()
    results = {
        "best_params": random_search.best_params_,
        "train_r2_scaled": r2_score(y_train_scaled, y_pred_train_scaled),
        "train_r2_original": r2_score(y_train, y_pred_train_original),
        "train_mse_scaled": mean_squared_error(y_train_scaled, y_pred_train_scaled),
        "train_mse_original": mean_squared_error(y_train, y_pred_train_original),
        "train_ev_scaled": explained_variance_score(y_train_scaled, y_pred_train_scaled),
        "train_ev_original": explained_variance_score(y_train, y_pred_train_original),
        "test_r2_scaled": r2_score(y_test_scaled, y_pred_test_scaled),
        "test_r2_original": r2_score(y_test, y_pred_test_original),
        "test_mse_scaled": mean_squared_error(y_test_scaled, y_pred_test_scaled),
        "test_mse_original": mean_squared_error(y_test, y_pred_test_original),
        "test_ev_scaled": explained_variance_score(y_test_scaled, y_pred_test_scaled),
        "test_ev_original": explained_variance_score(y_test, y_pred_test_original),
    }
    fold_results.append(results)
# Print the results after loop
for idx, fold in enumerate(fold_results, 1):
    print(f"Fold {idx}")
    print("Best Parameters:", fold["best_params"])
    print("Train R^2 (scaled):", fold["train_r2_scaled"])
    print("Train R^2 (original):", fold["train_r2_original"])
    print("Train MSE (scaled):", fold["train_mse_scaled"])
    print("Train MSE (original):", fold["train_mse_original"])
    print("Train Exp. Variance (scaled):", fold["train_ev_scaled"])
    print("Train Exp. Variance (original):", fold["train_ev_original"])
    print("Test R^2 (scaled):", fold["test_r2_scaled"])
    print("Test R^2 (original):", fold["test_r2_original"])
    print("Test MSE (scaled):", fold["test_mse_scaled"])
    print("Test MSE (original):", fold["test_mse_original"])
    print("Test Exp. Varaince (scaled):", fold["test_ev_scaled"])
    print("Test Exp. Variance (original):", fold["test_ev_original"])
    print("\n")

# 1. Compute the mean values
mean_train_r2_scaled = np.mean([fold["train_r2_scaled"] for fold in fold_results])
mean_train_r2_original = np.mean([fold["train_r2_original"] for fold in fold_results])
mean_train_mse_scaled = np.mean([fold["train_mse_scaled"] for fold in fold_results])
mean_train_mse_original = np.mean([fold["train_mse_original"] for fold in fold_results])
mean_train_ev_scaled = np.mean([fold["train_ev_scaled"] for fold in fold_results])
mean_train_ev_original = np.mean([fold["train_ev_original"] for fold in fold_results])
mean_test_r2_scaled = np.mean([fold["test_r2_scaled"] for fold in fold_results])
mean_test_r2_original = np.mean([fold["test_r2_original"] for fold in fold_results])
mean_test_mse_scaled = np.mean([fold["test_mse_scaled"] for fold in fold_results])
mean_test_mse_original = np.mean([fold["test_mse_original"] for fold in fold_results])
mean_test_ev_scaled = np.mean([fold["test_ev_scaled"] for fold in fold_results])
mean_test_ev_original = np.mean([fold["test_ev_original"] for fold in fold_results])

# 2. Display the mean values
print("##### Mean Results Across All Folds #####")
print("Train R^2 (scaled):", mean_train_r2_scaled)
print("Train R^2 (original):", mean_train_r2_original)
print("Train MSE (scaled):", mean_train_mse_scaled)
print("Train MSE (original):", mean_train_mse_original)
print("Train Exp. Variance (scaled):", mean_train_ev_scaled)
print("Train Exp. Variance (original):", mean_train_ev_original)
print("Test R^2 (scaled):", mean_test_r2_scaled)
print("Test R^2 (original):", mean_test_r2_original)
print("Test MSE (scaled):", mean_test_mse_scaled)
print("Test MSE (original):", mean_test_mse_original)
print("Test Exp. Variance (scaled):", mean_test_ev_scaled)
print("Test Exp. Variance (original):", mean_test_ev_original)


##########################


constant = 0.0000009
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
imputer = IterativeImputer(random_state=0)
data11_imputed = imputer.fit_transform(selected_predictors)
data11_ = pd.DataFrame(data11_imputed, columns=selected_predictors.columns)
#data = np.log(data11_.replace(0,constant))
#data_cleaned = selected_predictors.fillna(constant)
dataas = (data11_.replace(0,constant))


dataas

X = dataas.drop('BMI',axis=1)
y = dataas['BMI']

from sklearn.model_selection import train_test_split
#kf = KFold(n_splits=10, shuffle=True, random_state=42)
param_dist = {'tol': [1e-3,1e-2,1e-1], 'max_iter': [300,1000], 'lambda_2': [1e-3,1e-2,10,100,1000,2000,3000], 'lambda_1': [1e-3,1e-2,10,100,1000,2000,3000], 'alpha_2': [1e-3,1e-2,10,100,1000,2000,3000], 'alpha_1': [1e-3,1e-2,10,100,1000,2000,3000]}
from sklearn.pipeline import Pipeline
fold_results = []
X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=20, random_state=42)
y_scaler = StandardScaler()
y_train_scaled = y_scaler.fit_transform(y_train.values.reshape(-1, 1)).ravel()
pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('br', BayesianRidge(compute_score=True))
    ])
param_dist_pipeline = {'br__' + key: value for key, value in param_dist.items()}
random_search = BayesSearchCV(
        pipeline,
        search_spaces=param_dist_pipeline,
        n_iter=50,
        scoring='neg_mean_squared_error',
        refit=True,
        cv=5,
        n_jobs=-1,
        random_state=42
    )
random_search.fit(X_train, y_train)
cv_results = random_search.cv_results_ # this attributes to the GrdidSearch results
y_pred_train_scaled = random_search.predict(X_train)
y_pred_test_scaled = random_search.predict(X_test)

y_pred_train_original = y_scaler.inverse_transform(y_pred_train_scaled.reshape(-1, 1)).ravel()
y_pred_test_original = y_scaler.inverse_transform(y_pred_test_scaled.reshape(-1, 1)).ravel()

y_test_scaled = y_scaler.transform(y_test.values.reshape(-1, 1)).ravel()

results_are = {
    "best_params": random_search.best_params_,
    "train_r2_original": r2_score(y_train, y_pred_train_original),
    "test_r2_original": r2_score(y_test, y_pred_test_original),
    "train_ev_original": explained_variance_score(y_train, y_pred_train_original),
    "test_ev_original": explained_variance_score(y_test, y_pred_test_original)
}
results_are

results = {
        "best_params": random_search.best_params_,
        "train_r2_scaled": r2_score(y_train_scaled, y_pred_train_scaled),
        "train_r2_original": r2_score(y_train, y_pred_train_original),
        "train_mse_scaled": mean_squared_error(y_train_scaled, y_pred_train_scaled),
        "train_mse_original": mean_squared_error(y_train, y_pred_train_original),
        "train_ev_scaled": explained_variance_score(y_train_scaled, y_pred_train_scaled),
        "train_ev_original": explained_variance_score(y_train, y_pred_train_original),
        "test_r2_scaled": r2_score(y_test_scaled, y_pred_test_scaled),
        "test_r2_original": r2_score(y_test, y_pred_test_original),
        "test_mse_scaled": mean_squared_error(y_test_scaled, y_pred_test_scaled),
        "test_mse_original": mean_squared_error(y_test, y_pred_test_original),
        "test_ev_scaled": explained_variance_score(y_test_scaled, y_pred_test_scaled),
        "test_ev_original": explained_variance_score(y_test, y_pred_test_original),
}
fold_results.append(results)
# Print the results after loop
for idx, fold in enumerate(fold_results, 1):
    print(f"Fold {idx}")
    print("Best Parameters:", fold["best_params"])
    print("Train R^2 (scaled):", fold["train_r2_scaled"])
    print("Train R^2 (original):", fold["train_r2_original"])
    print("Train MSE (scaled):", fold["train_mse_scaled"])
    print("Train MSE (original):", fold["train_mse_original"])
    print("Train Exp. Variance (scaled):", fold["train_ev_scaled"])
    print("Train Exp. Variance (original):", fold["train_ev_original"])
    print("Test R^2 (scaled):", fold["test_r2_scaled"])
    print("Test R^2 (original):", fold["test_r2_original"])
    print("Test MSE (scaled):", fold["test_mse_scaled"])
    print("Test MSE (original):", fold["test_mse_original"])
    print("Test Exp. Varaince (scaled):", fold["test_ev_scaled"])
    print("Test Exp. Variance (original):", fold["test_ev_original"])
    print("\n")

# 1. Compute the mean values
mean_train_r2_scaled = np.mean([fold["train_r2_scaled"] for fold in fold_results])
mean_train_r2_original = np.mean([fold["train_r2_original"] for fold in fold_results])
mean_train_mse_scaled = np.mean([fold["train_mse_scaled"] for fold in fold_results])
mean_train_mse_original = np.mean([fold["train_mse_original"] for fold in fold_results])
mean_train_ev_scaled = np.mean([fold["train_ev_scaled"] for fold in fold_results])
mean_train_ev_original = np.mean([fold["train_ev_original"] for fold in fold_results])
mean_test_r2_scaled = np.mean([fold["test_r2_scaled"] for fold in fold_results])
mean_test_r2_original = np.mean([fold["test_r2_original"] for fold in fold_results])
mean_test_mse_scaled = np.mean([fold["test_mse_scaled"] for fold in fold_results])
mean_test_mse_original = np.mean([fold["test_mse_original"] for fold in fold_results])
mean_test_ev_scaled = np.mean([fold["test_ev_scaled"] for fold in fold_results])
mean_test_ev_original = np.mean([fold["test_ev_original"] for fold in fold_results])

# 2. Display the mean values
print("##### Mean Results Across All Folds #####")
print("Train R^2 (scaled):", mean_train_r2_scaled)
print("Train R^2 (original):", mean_train_r2_original)
print("Train MSE (scaled):", mean_train_mse_scaled)
print("Train MSE (original):", mean_train_mse_original)
print("Train Exp. Variance (scaled):", mean_train_ev_scaled)
print("Train Exp. Variance (original):", mean_train_ev_original)
print("Test R^2 (scaled):", mean_test_r2_scaled)
print("Test R^2 (original):", mean_test_r2_original)
print("Test MSE (scaled):", mean_test_mse_scaled)
print("Test MSE (original):", mean_test_mse_original)
print("Test Exp. Variance (scaled):", mean_test_ev_scaled)
print("Test Exp. Variance (original):", mean_test_ev_original)
