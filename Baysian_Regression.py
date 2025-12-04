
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
import skopt

import rrcf
output_directory = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training'
data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')
feature_data_1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
onecolumn = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/one_column_control.csv', sep ='\s+')
data11 = pd.concat([onecolumn, feature_data_1], axis='columns')
#data11 = pd.concat([data1,data_group1], axis= 'columns')

constant = 0.0000009
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
imputer = IterativeImputer(random_state=0)
data11_imputed = imputer.fit_transform(data11)
data11_ = pd.DataFrame(data11_imputed, columns=data11.columns)
#data = np.log(data11_.replace(0,constant))
dataa = (data11_.replace(0,constant))

#power = PowerTransformer(method='yeo-johnson', standardize=True)
power  = StandardScaler()
data = pd.DataFrame(power.fit_transform(dataa), columns=dataa.columns)
#X = data.drop('BMI', axis= 1)
#y = data['BMI']


# Define the columns that need to be transformed (excluding 'BMI')
columns_to_transform = dataa.drop('BMI', axis=1).columns.tolist()
# Create a transformer for the features
#feature_transformer = StandardScaler()
#feature_transformer = PowerTransformer(method='yeo-johnson', standardize=True)
feature_transformer = StandardScaler()
# Using the consistent column order for transformations
X = pd.DataFrame(feature_transformer.fit_transform(dataa[columns_to_transform]), columns=columns_to_transform)
# Create a transformer for the target
#target_transformer = PowerTransformer(method='yeo-johnson', standardize=True)#
target_transformer = StandardScaler()
#target_transformer = StandardScaler()
y = target_transformer.fit_transform(dataa[['BMI']]).ravel()  # Using .ravel() to get it in 1D



import numpy as np
from scipy.cluster.hierarchy import dendrogram, linkage
import matplotlib.pyplot as plt

# Calculate the distance matrix (e.g., based on correlation)
distance_matrix = 1 - np.corrcoef(X, rowvar=False)

# Perform hierarchical clustering
linked = linkage(distance_matrix, 'single')  # 'single' linkage ensures that we merge the closest pairs first

# Plot the dendrogram
plt.figure(figsize=(10, 7))
dendrogram(linked)
plt.show()



df = pd.DataFrame(X)
# Calculate the correlation matrix
correlation_matrix = df.corr()
# Calculate the distance matrix based on the correlation
distance_matrix = 1 - correlation_matrix
# Prepare a results dataframe
results = []
for i in correlation_matrix.columns:
    for j in correlation_matrix.columns:
        results.append({
            'Feature Pair': f"{i} - {j}",
            'Correlation': correlation_matrix.at[i, j],
            'Distance': distance_matrix.at[i, j]
        })
results_df = pd.DataFrame(results)
print(results_df)




import seaborn as sns
import matplotlib.pyplot as plt
plt = sns.pairplot(data)
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/nohue_Standard_scalar_transformation_control_plots.pdf")


feature_names = X.columns
outer_scores = []
mse_scores = []
explained_var_scores = []
rsquare_score = []
rmse_scores = []
mae_scores = []
medae_scores = []
all_best_params = []
all_best_scores =[]

from sklearn.model_selection import cross_val_score, ParameterGrid
kf = KFold(n_splits=10, shuffle=True, random_state=42)

for train_index, test_index in kf.split(X):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y[train_index], y[test_index]
    X_train_scaled = X_train
    X_test_scaled = X_test
    # Data scaling
    #scaler = RobustScaler()
    #X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    #X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)
    # Feature selection based on VIF

    #vif_data = pd.DataFrame()
    #vif_data["feature"] = X_train_scaled.columns
    #vif_data["VIF"] = [variance_inflation_factor(X_train_scaled.values, i) for i in range(X_train_scaled.shape[1])]
    #selected_features = vif_data[vif_data["VIF"] < 7]["feature"].tolist()

    #print(selected_features)
    #print(vif_data)
    # Further feature selection with RFECV
    estimator = BayesianRidge()
    selector = RFECV(estimator, step=1, cv=kf)
    selector.fit(X_train_scaled[selected_features], y_train)
    #selected_features_rfe = np.array(selected_features)[selector.support_].tolist()
    selected_features_rfe = np.where(selector.support_)[0]
    #selector.fit(X_train_scaled, y_train)
    #selected_features_rfe = np.array(selected_features)[selector.support_].tolist()

    #print ("selected parameters", selected_features_rfe)
    # Grid search using Bayesian optimization
    param_grid = {
        'alpha_1': [ 1e-6, 1e-5, 1e-4, 1e-3,1e-2, 1e-1], # 1e-6
        'alpha_2': [ 1e-6, 1e-5, 1e-4, 1e-3,1e-2, 1e-1], # 1e-6
        'lambda_1': [ 1e-6, 1e-5, 1e-4, 1e-3,1e-2, 1e-1], # 1e-6
        'lambda_2': [ 1e-6, 1e-5, 1e-4, 1e-3,1e-2, 1e-1], # 1e-6
        'max_iter': [400, 500, 600, 700, 800, 900], # default 300
        'tol': [1.e-3, 1.e-5, 1.e-4] # default 1e-3
    }
    '''
    param_grid = {
        'alpha_1': [ 1e-2, 1e-1, 1, 10, 100, 200, 300, 400],
        'alpha_2': [ 1e-2, 1e-1, 10, 100,200, 300, 400],
        'lambda_1': [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 10, 100, 200, 300, 400],
        'lambda_2': [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 10, 100, 200, 300, 400],
        'max_iter': [700, 800, 900, 1000],
        'tol': [1.e-2, 1.e-3, 1.e-5, 1.e-4]
    }
    '''
    '''
    # Iterate through all combinations of hyperparameters
    for params in ParameterGrid(param_grid):
        model = BayesianRidge(**params)
        scores = cross_val_score(model, X, y, cv=10, scoring='precision') #precision  #explained_variance
        print(scores)
        mse_scores = -scores
        mean_mse = mse_scores.mean()
        std_mse = mse_scores.std()
        # Calculate R^2
        r2_scores = cross_val_score(model, X, y, cv=10, scoring='r2')
        mean_r2 = r2_scores.mean()
        std_r2 = r2_scores.std()

        print(f"Parameters: {params}")
        #print(f"Average MSE over 10 folds: {mean_mse}")
        #print(f"Standard Deviation of MSE over 10 folds: {std_mse}")
        #print("-" * 50)
        print(f"Average R^2 over 10 folds: {mean_r2}")
        print(f"Standard Deviation of R^2 over 10 folds: {std_r2}")
        print("-" * 50)
        '''
    grid_search = skopt.BayesSearchCV(estimator, param_grid, cv=kf, n_iter=10, scoring='neg_mean_squared_error', random_state=42, return_train_score=True)
    grid_search.fit(X_train_scaled[selected_features_rfe], y_train)
    all_best_params.append(grid_search.best_params_)
    all_best_scores.append(grid_search.best_score_)
    print("all best params", grid_search.best_params_)
    best_estimator = grid_search.best_estimator_
    X_test_final = X_test_scaled[selected_features_rfe]
    X_train_final = X_train_scaled[selected_features_rfe]
    y_pred = best_estimator.predict(X_test_final)
    # Inverse-transform the predictions and actual y values
    y_pred_original = target_transformer.inverse_transform(y_pred.reshape(-1, 1)).ravel()
    y_test_original = target_transformer.inverse_transform(y_test.reshape(-1, 1)).ravel()
    # Calculating the MSE in the original space
    mse_original = mean_squared_error(y_test_original, y_pred_original)
    rsquare_original = r2_score(y_test_original, y_pred_original)
    explained_varaince_original = explained_variance_score(y_test_original, y_pred_original)
    mse_transformed = mean_squared_error(y_test, y_pred)
    rsquare_transformed = r2_score(y_test, y_pred)
    explained_varaince_transformed = explained_variance_score(y_test, y_pred)
    print("*" * 50)
    print("*" * 50)
    print(f"Mean Squared Error on Test set (Original Space): {mse_original}")
    print(f"R Squared on Test set (Original Space): {rsquare_original}")
    print(f"explained_varaince_original Test set (Original Space): {explained_varaince_original}")
    print(f"Mean Squared Error on Test set transformed Space): {mse_transformed}")
    print(f"R Squared on Test set (Transformed Space): {rsquare_transformed}")
    print(f"explained_varaince_original Test set (Transformed Space): {explained_varaince_transformed}")
    print("*" * 50)
    # For the training set:
    y_train_pred = best_estimator.predict(X_train_final)
    y_train_pred_original = target_transformer.inverse_transform(y_train_pred.reshape(-1, 1)).ravel()
    y_train_original = target_transformer.inverse_transform(y_train.reshape(-1, 1)).ravel()
    rsquare_train_original = r2_score(y_train_original, y_train_pred_original)
    exaplained_train_original = explained_variance_score(y_train_original, y_train_pred_original)
    print(f"R Squared for Training set (Original Space): {rsquare_train_original}")
    print(f"Explained variance for Training set (Original Space): {exaplained_train_original}")








    # Calculating metrics
    mse = mean_squared_error(y_test, y_pred)
    explained_var = explained_variance_score(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    medae = median_absolute_error(y_test, y_pred)
    y_std = np.sqrt(1/best_estimator.alpha_)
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
    print(f'Uncertainty in standard deviation : {y_std}')
    print("-" * 50)




kf = KFold(n_splits=5, shuffle=True, random_state=42) # I had 10 splits that gave me one model for controls  with best option. 20 is not fine, 15 is also good
scores = []
for train_index, test_index in kf.split(X):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y[train_index], y[test_index]
    # Scale the training data and transform the test data
    #scaler = StandardScaler()
    scaler = RobustScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)
    # Compute VIF
    vif_data = pd.DataFrame()
    vif_data["feature"] = X_train_scaled.columns
    vif_data["VIF"] = [variance_inflation_factor(X_train_scaled.values, i) for i in range(X_train_scaled.shape[1])]
    selected_features = vif_data[vif_data["VIF"] < 7]["feature"].tolist()
    print(selected_features, 'selected by VIF')
    X_train_selected = X_train_scaled[selected_features]
    X_test_selected = X_test_scaled[selected_features]

    # Apply RFE with cross-validation
    estimator = BayesianRidge()
    selector = RFECV(estimator, step=1, cv=5)
    print(selector, "RFECV estimator")
    selector.fit(X_train_scaled[selected_features], y_train)
    selected_features_rfe = np.array(selected_features)[selector.support_].tolist()
    param_grid = {
        'alpha_1': [ 1e-6, 1e-5, 1e-4, 1e-3,1e-2, 1e-1, 1, 10, 100], # 1e-6
        'alpha_2': [ 1e-6, 1e-5, 1e-4, 1e-3,1e-2, 1e-1, 10, 100], # 1e-6
        'lambda_1': [ 1e-6, 1e-5, 1e-4, 1e-3,1e-2, 1e-1, 10, 100], # 1e-6
        'lambda_2': [ 1e-6, 1e-5, 1e-4, 1e-3,1e-2, 1e-1, 10, 100], # 1e-6
        'max_iter': [400], # default 300
        'tol': [1.e-3, 1.e-5, 1.e-4] # default 1e-3
    }
    print(" Printing for the grid search")
    #grid = GridSearchCV(estimator, param_grid, cv=5, n_jobs=-1)
    #model = XGBRegressor()
    grid_search = skopt.BayesSearchCV(estimator, param_grid, cv=kf, n_iter=10, scoring='neg_mean_squared_error', random_state=42 ,return_train_score=True)
    #grid_search.fit(X_train_transformed, y_train_transformed)
    grid_search.fit(X_train, y_train)
    # Store the results
    all_best_params.append(grid_search.best_params_)
    print("best parameters  ", grid_search.best_params_)
    all_best_scores.append(grid_search.best_score_)
    best_xgb = grid_search.best_estimator_
    y_pred = best_xgb.predict(X_test)

    grid_search.fit(X_train_scaled[selected_features_rfe], y_train)
    print(" Printing for the cross validation")
    best_estimator = grid_search.best_estimator_
    print("best estimators ", best_estimator, '\n')
    X_test_final = X_test_scaled[selected_features_rfe]
    print(X_test_final, "selected features are", selected_features_rfe)
    y_pred = best_estimator.predict(X_test_final)
    y_std = np.sqrt(1/best_estimator.alpha_)
    # Calculate metrics
    mse = mean_squared_error(y_test, y_pred)
    explained_var = explained_variance_score(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    # Store the metrics
    mse_scores.append(mse)
    explained_var_scores.append(explained_var)
    outer_scores.append(r2)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    medae = median_absolute_error(y_test, y_pred)
    rmse_scores.append(rmse)
    mae_scores.append(mae)
    medae_scores.append(medae)
    print(f"Fold {len(outer_scores)}:")
    print(f"R^2 Score: {r2}")
    print(f"Mean Squared Error: {mse}")
    print(f"Explained Variance: {explained_var}")
    print(f'Uncertainty in standard deviation : {y_std}')
    print("-" * 50)