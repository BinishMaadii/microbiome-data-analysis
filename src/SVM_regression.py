import numpy as np
import matplotlib.pyplot as plt
import skopt
from sklearn import datasets
from sklearn.model_selection import StratifiedKFold, GridSearchCV, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score, explained_variance_score
from sklearn.datasets import fetch_california_housing
import pandas as pd
import matplotlib
#matplotlib.use('TkAgg')  # Use the TkAgg backend (or any other suitable backend)


data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')
#data = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')
#data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_control.txt',sep='\s+')
feature_data_1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
data = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')


#housing = fetch_california_housing()
# Load a sample dataset (you can replace this with your own data)
#data = datasets.load_boston()

#data1 = pd.concat([data_group1, feature_data_1], axis= 0)
#data1 = pd.concat([group1,group2])
constant = 1e-10
data = data.fillna(constant)
data = data.replace(0, constant)
log_data = np.log(data)


X = log_data.drop("BMI", axis= 1)
y  = log_data['BMI']
#data = feature_data_1.replace(0,constant)
#data = group2.fillna(constant)
#data
#print(data)
scaler = StandardScaler()
data_Scaled = scaler.fit_transform(data)
data_df = pd.DataFrame(data_Scaled, columns=data.columns)


X = data_df.drop('BMI', axis=1)
features = X.columns   # ['feature_names']
#print(features)
#y = data['Condition']
y = data_df['BMI']
#X, y = housing.data, housing.target

# Standardize the features (important for SVM)
#scaler = StandardScaler()
#X = scaler.fit_transform(X)
# Define the SVM regression model

# Initialize StratifiedKFold for cross-validation
kf = KFold(n_splits=30, shuffle=True, random_state=42)
#grid_search = GridSearchCV(svr, param_grid, cv=kf, scoring='neg_mean_squared_error', verbose=1)
mse_scores = []
r2_scores = []
explained_variance = []
for ids, (train_index, test_index), in enumerate(kf.split(X, y)):
    #print(train_index, test_index)
    #X_train, X_test = X[train_index], X[test_index]
    #y_train, y_test = y[train_index], y[test_index]
    X_train, X_test = X.iloc[train_index, :], X.iloc[test_index, :]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]
    svr = SVR()
    # Define hyperparameters to search
    param_grid = {
        'kernel': ['linear', 'poly', 'rbf'],
        'C': [0.001, 0.01, 0.1, 1, 10],
        'epsilon': [0.0001, 0.001, 0.1, 0.2, 0.3],
        'shrinking': [True, False],
        'tol': [1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]
    }
    grid_search = skopt.BayesSearchCV(svr, param_grid, cv=kf, scoring='neg_mean_absolute_error', verbose=1)
    grid_search.fit(X, y)
    best_params = grid_search.best_params_
    best_svr = grid_search.best_estimator_
    #X_train, X_test, y_train, y_test = X.iloc[train_index, :], X.iloc[test_index, :], y.iloc[train_index], y.iloc[test_index]
    #print(X_train)
    best_svr.fit(X_train, y_train)
    y_pred = best_svr.predict(X_test)
    mse_scores.append(mean_squared_error(y_test, y_pred))
    r2_scores.append(r2_score(y_test, y_pred))
    explained_variance.append(explained_variance_score(y_test,y_pred))
    print("Best Hyperparameters:", best_params)
    print("fold numerber ", ids)
    print("mse score", mean_squared_error(y_test, y_pred))
    print("r square", r2_score(y_test, y_pred))
    print("explained variance", explained_variance_score(y_test,y_pred))


print("Mean Squared Error (MSE) Scores:", np.mean(mse_scores))
print("R-squared (R2) Scores:", np.mean(r2_scores))
print("explained variance", np.mean(explained_variance))


# Plot the predicted vs. actual values for the last fold (you can customize this)
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Actual vs. Predicted Values (SVM Regression)")
plt.show()


#####################

import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import StratifiedKFold, GridSearchCV, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score, explained_variance_score
from sklearn.datasets import fetch_california_housing
import pandas as pd
import matplotlib
#matplotlib.use('TkAgg')  # Use the TkAgg backend (or any other suitable backend)


data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')
#data = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')
#data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_control.txt',sep='\s+')
feature_data_1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
data = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
#housing = fetch_california_housing()
# Load a sample dataset (you can replace this with your own data)
#data = datasets.load_boston()
#data1 = pd.concat([data_group1, feature_data_1], axis= 0)
#data1 = pd.concat([group1,group2])
constant = 1e-10
data = data.replace(0,constant)
data
data = np.log10(data)
#data = feature_data_1.replace(0,constant)
#data = group2.fillna(constant)
data
#print(data)
X = data.drop('BMI', axis=1)
features = X.columns   # ['feature_names']
#print(features)
#y = data['Condition']
y = data['BMI']

import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.linear_model import ElasticNetCV
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
from sklearn.metrics import mean_squared_error, r2_score

# Define your X and y data here
# X, y = ...

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Elastic Net Regression
print("Elastic Net Regression")
elastic_net = ElasticNetCV(alphas=[0.001, 0.01, 0.1, 1, 10], l1_ratio=[0.1, 0.5, 0.7, 0.9])
elastic_net.fit(X_train, y_train)
elastic_net_alpha = elastic_net.alpha_
elastic_net_l1_ratio = elastic_net.l1_ratio_
y_pred_elastic_net = elastic_net.predict(X_test)

# Support Vector Regression (SVR)
print("Support Vector Regression")
param_grid_svr = {
    'kernel': ['linear', 'poly', 'rbf'],
    'C': [0.001, 0.01, 0.1, 1, 10],
    'epsilon': [0.01, 0.1, 0.2, 0.3]
}
svr = SVR()
grid_search_svr = GridSearchCV(svr, param_grid=param_grid_svr, cv=5, scoring='neg_mean_squared_error', verbose=3)
grid_search_svr.fit(X_train, y_train)
best_svr = grid_search_svr.best_estimator_
y_pred_svr = best_svr.predict(X_test)

# Gaussian Process Regression (GPR)
print("Gaussian Process Regression")
kernel = C(1.0, (1e-3, 1e3)) * RBF(1.0, (1e-2, 1e2)) + WhiteKernel(noise_level=1e-5, noise_level_bounds=(1e-10, 1e-3))
gpr = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10)
gpr.fit(X_train, y_train)
y_pred_gpr, sigma = gpr.predict(X_test, return_std=True)

# Evaluate the models
def evaluate_model(y_true, y_pred, model_name):
    mse = mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"{model_name} - Mean Squared Error: {mse:.4f}, R-squared: {r2:.4f}")

evaluate_model(y_test, y_pred_elastic_net, "Elastic Net")
evaluate_model(y_test, y_pred_svr, "SVR")
evaluate_model(y_test, y_pred_gpr, "Gaussian Process")

# Plot the results
plt.figure(figsize=(12, 6))
plt.scatter(y_test, y_pred_elastic_net, label="Elastic Net", alpha=0.6)
plt.scatter(y_test, y_pred_svr, label="SVR", alpha=0.6)
plt.scatter(y_test, y_pred_gpr, label="Gaussian Process", alpha=0.6)
plt.xlabel("True Values")
plt.ylabel("Predictions")
plt.title("Model Performance Comparison")
plt.legend()
plt.show()
