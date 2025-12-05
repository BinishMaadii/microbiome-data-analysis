from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GridSearchCV
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import skopt
from sklearn import datasets
from sklearn.model_selection import StratifiedKFold, GridSearchCV, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, explained_variance_score
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import RFECV
from sklearn.metrics import mean_squared_error, explained_variance_score, r2_score, mean_absolute_error, median_absolute_error
from sklearn.linear_model import BayesianRidge
from sklearn.kernel_ridge import KernelRidge
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.decomposition import PCA


data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')
#data = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')
#data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_control.txt',sep='\s+')
feature_data_1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
data = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
constant = 1e-10
data = data.fillna(constant)
data = data.replace(0, constant)
data_df = data

data_df
#log_data = np.log(data)
#scaler = StandardScaler()
#data_Scaled = scaler.fit_transform(data)
#data_df = pd.DataFrame(data_Scaled, columns=data.columns)
X = data_df.drop('BMI', axis=1)
features = X.columns
y = data_df['BMI']
# Assuming X and y are already defined

mse_scores = []
explained_var_scores = []
outer_scores = []
rmse_scores = []
mae_scores = []
medae_scores = []

def calculate_vif(X):
    vif = pd.DataFrame()
    vif["Variables"] = X.columns
    vif["VIF"] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
    return vif


kf = KFold(n_splits=10, shuffle=True, random_state=42)
for train_index, test_index in kf.split(X):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y[train_index], y[test_index]


    # Drop features with high correlation
    correlation_matrix = X_train.corr().abs()
    upper = correlation_matrix.where(np.triu(np.ones(correlation_matrix.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] > 0.3)]
    X_train = X_train.drop(X_train[to_drop], axis=1)
    X_test = X_test.drop(X_test[to_drop], axis=1)


    # Scale the data
    scaler_X = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler_X.fit_transform(X_train), columns=X_train.columns)
    X_test_scaled = pd.DataFrame(scaler_X.transform(X_test), columns=X_test.columns)

    scaler_y = StandardScaler()
    y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1))
    y_test_scaled = scaler_y.transform(y_test.values.reshape(-1, 1))

    pca = PCA(n_components=0.98)  # Keep 95% of the variance
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)

    # Iteratively Remove features with high VIF
    '''
    max_vif_threshold = 3
    while True:
        vifs = calculate_vif(X_train_scaled)
        max_vif = vifs["VIF"].max()
        if max_vif > max_vif_threshold:
            remove = vifs.sort_values("VIF", ascending=False)["Variables"].iloc[0]
            X_train_scaled = X_train_scaled.drop(columns=[remove])
            X_test_scaled = X_test_scaled.drop(columns=[remove])
        else:
            break

    
    # Compute VIF after dropping multicollinear features
    vif_data = pd.DataFrame()
    vif_data["feature"] = X_train_scaled.columns
    vif_data["VIF"] = [variance_inflation_factor(X_train_scaled.values, i) for i in range(X_train_scaled.shape[1])]
    print("selected features", vif_data["feature"].tolist(), " their VIF", vif_data["VIF"])
    '''

    # Apply RFE with cross-validation
    estimator = KernelRidge()
    param_grid = {
        'alpha': [0.001, 0.1, 0.5, 1, 2, 5, 10, 50, 100, 200, 500, 600, 700, 800, 900, 1000],
        'kernel': ['rbf', 'laplacian', 'sigmoid'],  # linear, polynomial
        'gamma': [0.1, 1, 2],
    }

    grid = GridSearchCV(estimator, param_grid, cv=5, n_jobs=-1)
    #grid.fit(X_train_scaled, y_train_scaled)
    grid.fit(X_train_pca, y_train_scaled)
    best_estimator = grid.best_estimator_

    #y_pred = best_estimator.predict(X_test_scaled)
    y_pred = best_estimator.predict(X_test_pca)

    '''
    # Scale the data
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)

    y_train_scaled = scaler.fit_transform(y_train.values.reshape(-1,1))
    y_test_scaled = scaler.transform(y_test.values.reshape(-1,1))

    # Compute VIF
    vif_data = pd.DataFrame()
    vif_data["feature"] = X_train_scaled.columns
    vif_data["VIF"] = [variance_inflation_factor(X_train_scaled.values, i) for i in range(X_train_scaled.shape[1])]
    #print("multicollinearity", vif_data["VIF"])
    selected_features = vif_data[vif_data["VIF"] < 3]["feature"].tolist()
    print("selected features", selected_features, " their VIF" ,vif_data["VIF"])

    X_train_selected = X_train_scaled[selected_features]
    X_test_selected = X_test_scaled[selected_features]

    # Apply RFE with cross-validation
    estimator = KernelRidge()
    #selector = RFECV(estimator, step=1, cv=5)
    #selector.fit(X_train_selected, y_train)
    #selected_features_rfe = np.array(selected_features)[selector.support_].tolist()
    # Hyperparameter tuning for KernelRidge
    param_grid = {
        'alpha': [0.001,0.1, 0.5, 1, 2, 5, 10, 50, 100, 200, 500, 600, 700, 800, 900, 1000],
        'kernel': ['linear', 'rbf', 'laplacian', 'sigmoid'], # "polynomial" # Relevant for polynomial kernel
        'gamma': [None, 0.1, 1, 2],  # Kernel coefficient for rbf, poly and sigmoid
    }

    grid = GridSearchCV(estimator, param_grid, cv=5, n_jobs=-1)
    grid.fit(X_train_selected, y_train_scaled)
    best_estimator = grid.best_estimator_

    X_test_final = X_test_selected
    y_pred = best_estimator.predict(X_test_final)
    '''

    # Calculate metrics
    mse = mean_squared_error(y_test_scaled, y_pred)
    explained_var = explained_variance_score(y_test_scaled, y_pred)
    r2 = r2_score(y_test_scaled, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test_scaled, y_pred)
    medae = median_absolute_error(y_test_scaled, y_pred)

    # Store the metrics
    mse_scores.append(mse)
    explained_var_scores.append(explained_var)
    outer_scores.append(r2)
    rmse_scores.append(rmse)
    mae_scores.append(mae)
    medae_scores.append(medae)

    print(f"Fold {len(outer_scores)}:")
    print(f"R^2 Score: {r2}")
    print(f"Mean Squared Error: {mse}")
    print(f"Explained Variance: {explained_var}")
    print("-" * 50)

# You can then analyze or display the overall scores, for example:
print(f"Average R^2 Score: {np.mean(outer_scores)}")

# Define the model and parameters
kr = KernelRidge()
parameters = {
    'alpha': [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100],
    'kernel': ['linear', 'polynomial', 'rbf', 'laplacian', 'sigmoid'],
    'degree': [2, 3, 4],  # Relevant for polynomial kernel
    'gamma': [None, 0.1, 1, 2],  # Kernel coefficient for rbf, poly and sigmoid
}
clf = GridSearchCV(kr, parameters, cv=5)
clf.fit(X, y)  # Assuming target is your target variable
from sklearn.model_selection import cross_val_score
best_kr = clf.best_estimator_
scores = cross_val_score(best_kr, X, y, cv=5)

print("Cross-validation scores:", scores)
print("Average CV Score:", np.mean(scores))

vif_data = pd.DataFrame()
vif_data["feature"] = X_train_scaled.columns
vif_data["VIF"] = [variance_inflation_factor(X_train_scaled.values, i) for i in range(X_train_scaled.shape[1])]
selected_features = vif_data[vif_data["VIF"] < 5]["feature"].tolist()  # for control less than 5
print(selected_features, 'selected by VIF', "The VIF", vif_data['VIF'])
X_train_selected = X_train_scaled[selected_features]
X_test_selected = X_test_scaled[selected_features]
