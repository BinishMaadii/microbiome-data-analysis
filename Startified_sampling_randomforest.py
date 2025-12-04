
from sklearn.model_selection import KFold
from sklearn.feature_selection import RFECV
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import BaggingRegressor
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.metrics import mean_squared_error, explained_variance_score, r2_score, mean_absolute_error, median_absolute_error
from sklearn.preprocessing import PowerTransformer

from sklearn.linear_model import BayesianRidge
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_regression
from sklearn.metrics import mean_squared_error, explained_variance_score, r2_score, mean_absolute_error, median_absolute_error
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
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import BayesianRidge
from sklearn.feature_selection import RFECV
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import mean_squared_error, explained_variance_score, r2_score, mean_absolute_error, median_absolute_error
from sklearn.model_selection import GridSearchCV
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.ensemble import RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import RobustScaler, PowerTransformer
from sklearn.feature_selection import RFECV
from sklearn.metrics import mean_squared_error, explained_variance_score, r2_score, mean_absolute_error, median_absolute_error
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from statsmodels.stats.outliers_influence import variance_inflation_factor



import rrcf
output_directory = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training'
data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')
#data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_control.txt',sep='\s+')
feature_data_1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
#data1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
onecolumn = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/one_column_control.csv', sep ='\s+')
#data1 = onecolumn.join(feature_data_1, lsuffix='_onecolumn', rsuffix='_feature_data_1')
#data11 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')
#data11['BMI']= feature_data_1['BMI']
#data11
data1 = pd.concat([onecolumn, feature_data_1], axis='columns')
data11 = pd.concat([data1,data_group1], axis= 'columns')



outer_scores = []
mse_scores = []
explained_var_scores = []
rsquare_score = []
rmse_scores = []
mae_scores = []
medae_scores = []

constant = 0.0000009

imputer = IterativeImputer(random_state=0)
data11_imputed = imputer.fit_transform(data11)
data11_ = pd.DataFrame(data11_imputed, columns=data11.columns)

dataa = (data11_.replace(0,constant))
power = PowerTransformer(method='yeo-johnson', standardize=True)
data = pd.DataFrame(power.fit_transform(dataa), columns=dataa.columns)
data= data.drop(66)

data

X = data.drop('BMI', axis= 1)
y = data['BMI']

# Convert the regression target to bins for stratification
bins = np.linspace(y.min(), y.max(), 5)
y_binned = np.digitize(y, bins)
# Compute VIF on the entire dataset
vif_data = pd.DataFrame()
vif_data["feature"] = X.columns
vif_data["VIF"] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
selected_features = vif_data[vif_data["VIF"] < 7]["feature"].tolist()
X_selected = X[selected_features]



# Apply RFE with cross-validation on the entire dataset
estimator = RandomForestRegressor(random_state=42)
selector = RFECV(estimator, step=1, cv=5)
selector.fit(X_selected, y)
selected_features_rfe = np.array(selected_features)[selector.support_].tolist()
print(selected_features_rfe)
len(selected_features_rfe)
X_final_selected = X[selected_features_rfe]
X_final_selected

# Now start the StratifiedKFold process
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

mse_scores = []
explained_var_scores = []
outer_scores = []
rmse_scores = []
mae_scores = []
medae_scores = []
from sklearn.model_selection import RandomizedSearchCV
for train_index, test_index in skf.split(X_final_selected, y_binned):
    X_train, X_test = X_final_selected.iloc[train_index], X_final_selected.iloc[test_index]
    y_train, y_test = y[train_index], y[test_index]

    # Hyperparameters for RandomForestRegressor
    param_grid = {
        'bootstrap': [True, False],
        'n_estimators': np.arange(10, 201, 20),
        'max_depth': np.arange(1, 21, 2),
        'min_samples_split': np.arange(2, 6),
        'min_samples_leaf': np.arange(1, 4),
        "max_features": np.arange(1, 21,2),
        'warm_start': [True, False],
        'ccp_alpha': np.linspace(0, 2, 10)
    }
    random_search = RandomizedSearchCV(estimator, param_distributions=param_grid, n_iter=100,
                                       cv=5, n_jobs=-1, scoring='neg_mean_squared_error')
    random_search.fit(X_train, y_train)
    #grid = GridSearchCV(estimator, param_grid, cv=5, scoring='neg_mean_squared_error')
    #grid.fit(X_train, y_train)
    #best_estimator = grid.best_estimator_
    best_estimator = random_search.best_estimator_
    best_para = random_search.best_params_
    print(best_estimator, '\n')
    print(best_para)

    y_pred = best_estimator.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    explained_var = explained_variance_score(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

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
    print("-" * 50)

# Print overall average metrics
print(f"Average MSE: {np.mean(mse_scores)}")
print(f"Average Explained Variance: {np.mean(explained_var_scores)}")
print(f"Average R2 Score: {np.mean(outer_scores)}")
print(f"Average RMSE: {np.mean(rmse_scores)}")
print(f"Average MAE: {np.mean(mae_scores)}")
print(f"Average MedAE: {np.mean(medae_scores)}")







import rrcf
output_directory = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training'
data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')
#data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_control.txt',sep='\s+')
feature_data_1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
#data1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
onecolumn = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/one_column_control.csv', sep ='\s+')
#data1 = onecolumn.join(feature_data_1, lsuffix='_onecolumn', rsuffix='_feature_data_1')
#data11 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')
#data11['BMI']= feature_data_1['BMI']
#data11
data1 = pd.concat([onecolumn, feature_data_1], axis='columns')
data11 = pd.concat([data1,data_group1], axis= 'columns')



constant = 0.0000009

imputer = IterativeImputer(random_state=0)
data11_imputed = imputer.fit_transform(data11)
data11_ = pd.DataFrame(data11_imputed, columns=data11.columns)

dataa = (data11_.replace(0,constant))


power = PowerTransformer(method='yeo-johnson', standardize=True)
data = pd.DataFrame(power.fit_transform(dataa), columns=dataa.columns)

scaler = StandardScaler()
data = pd.DataFrame(power.fit_transform(dataa), columns=dataa.columns)

data= data.drop(66)
X = data.drop('BMI', axis= 1)
y = data['BMI']
# Convert the regression target to bins for stratification

bins = np.linspace(y.min(), y.max(), 5)
y_binned = np.digitize(y, bins)
# Compute VIF on the entire dataset
vif_data = pd.DataFrame()
vif_data["feature"] = X.columns
vif_data["VIF"] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
vif_data
selected_features = vif_data[vif_data["VIF"] < 200]["feature"].tolist()
X_selected = X[selected_features]
from sklearn.linear_model import ElasticNet
# Feature Selection
estimator = ElasticNet(random_state=42)
selector = RFECV(estimator, step=1, cv=5)
selector.fit(X_selected, y)
selected_features_rfe = np.array(selected_features)[selector.support_].tolist()
print(selected_features_rfe)
X_final_selected = X[selected_features_rfe]

# StratifiedKFold process initialization
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

mse_scores = []
explained_var_scores = []
outer_scores = []
rmse_scores = []
mae_scores = []
medae_scores = []

# Hyperparameters for ElasticNet
param_grid = {
    'alpha': np.linspace(0.01, 1, 10),
    'l1_ratio': np.linspace(0, 1, 10),
    'fit_intercept': [True, False],
    'normalize': [True, False],
    'precompute': [True, False],
    'warm_start': [True, False],
    'positive': [True, False],
    'selection': ['cyclic', 'random']
}

for train_index, test_index in skf.split(X_final_selected, y_binned):
    X_train, X_test = X_final_selected.iloc[train_index], X_final_selected.iloc[test_index]
    y_train, y_test = y[train_index], y[test_index]

    random_search = RandomizedSearchCV(estimator, param_distributions=param_grid, n_iter=100,
                                       cv=5, n_jobs=-1, scoring='neg_mean_squared_error')
    random_search.fit(X_train, y_train)
    best_estimator = random_search.best_estimator_
    best_para = random_search.best_params_
    print(best_estimator, '\n')
    print(best_para)

    y_pred = best_estimator.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    explained_var = explained_variance_score(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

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
    print("-" * 50)
















# Convert the regression target to bins for stratification
bins = np.linspace(y.min(), y.max(), 10)
y_binned = np.digitize(y, bins)

# Initialize StratifiedKFold
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

feature_names = X.columns
mse_scores = []
explained_var_scores = []
outer_scores = []
rmse_scores = []
mae_scores = []
medae_scores = []

for train_index, test_index in skf.split(X, y_binned):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y[train_index], y[test_index]

    #scaler = RobustScaler()
    #X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    #X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)

    # Compute VIF
    #vif_data = pd.DataFrame()
    #vif_data["feature"] = X_train_scaled.columns
    #vif_data["VIF"] = [variance_inflation_factor(X_train_scaled.values, i) for i in range(X_train_scaled.shape[1])]
    #selected_features = vif_data[vif_data["VIF"] < 7]["feature"].tolist()

    # Compute VIF
    #vif_data = pd.DataFrame()
    #vif_data["feature"] = X_train.columns
    #vif_data["VIF"] = [variance_inflation_factor(X_train.values, i) for i in range(X_train.shape[1])]
    #selected_features = vif_data[vif_data["VIF"] < 7]["feature"].tolist()

    #X_train_selected = X_train[selected_features]
    #X_test_selected = X_test[selected_features]

    # Apply RFE with cross-validation
    estimator = RandomForestRegressor(random_state=42)
    #selector = RFECV(estimator, step=1, cv=5)
    selector.fit(X_train, y_train)
    selected_features_rfe = np.array(selected_features)[selector.support_].tolist()

    # Hyperparameters for RandomForestRegressor
    param_grid = {
        'bootstrap': [True, False],
        'n_estimators': np.arange(10, 201),
        'max_depth': np.arange(1, 21),
        'min_samples_split': np.arange(2, 6),
        'min_samples_leaf': np.arange(1,4),
        "max_features" : np.arange(1,21),
        'warm_start': [True, False],
        'ccp_alpha': np.linspace(0, 2, 20)
    }
    grid = GridSearchCV(estimator, param_grid, cv=5, n_jobs=-1, scoring='neg_mean_squared_error')
    grid.fit(X_train_selected[selected_features_rfe], y_train)
    best_estimator = grid.best_estimator_
    print("best estimators are ", best_estimator)

    X_test_final = X_test_selected[selected_features_rfe]
    y_pred = best_estimator.predict(X_test_final)

    mse = mean_squared_error(y_test, y_pred)
    explained_var = explained_variance_score(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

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
    print("-" * 50)

# Print overall average metrics
print(f"Average MSE: {np.mean(mse_scores)}")
print(f"Average Explained Variance: {np.mean(explained_var_scores)}")
print(f"Average R2 Score: {np.mean(outer_scores)}")
print(f"Average RMSE: {np.mean(rmse_scores)}")
print(f"Average MAE: {np.mean(mae_scores)}")
print(f"Average MedAE: {np.mean(medae_scores)}")







'''
# Convert the regression target to bins for stratification
bins = np.linspace(y.min(), y.max(), 7)
y_binned = np.digitize(y, bins)

# Initialize StratifiedKFold
skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
scores = []

mse_scores = []
explained_var_scores = []
outer_scores = []
rmse_scores = []
mae_scores = []
medae_scores = []

for train_index, test_index in skf.split(X, y_binned):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y[train_index], y[test_index]

    scaler = RobustScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)

    # Compute VIF
    vif_data = pd.DataFrame()
    vif_data["feature"] = X_train_scaled.columns
    vif_data["VIF"] = [variance_inflation_factor(X_train_scaled.values, i) for i in range(X_train_scaled.shape[1])]
    selected_features = vif_data[vif_data["VIF"] < 7]["feature"].tolist()

    X_train_selected = X_train_scaled[selected_features]
    X_test_selected = X_test_scaled[selected_features]

    # Apply RFE with cross-validation
    estimator = BayesianRidge()
    selector = RFECV(estimator, step=1, cv=5)
    selector.fit(X_train_selected, y_train)
    selected_features_rfe = np.array(selected_features)[selector.support_].tolist()

    param_grid = {
        'alpha_1': [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
        'alpha_2': [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
        'lambda_1': [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
        'lambda_2': [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
        'max_iter': [400],
        'tol': [1.e-3, 1.e-5, 1.e-4]
    }

    grid = GridSearchCV(estimator, param_grid, cv=5, n_jobs=-1)
    grid.fit(X_train_selected[selected_features_rfe], y_train)
    best_estimator = grid.best_estimator_

    X_test_final = X_test_selected[selected_features_rfe]
    y_pred = best_estimator.predict(X_test_final)
    y_std = np.sqrt(1 / best_estimator.alpha_)

    mse = mean_squared_error(y_test, y_pred)
    explained_var = explained_variance_score(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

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

# Print overall average metrics
print(f"Average MSE: {np.mean(mse_scores)}")
print(f"Average Explained Variance: {np.mean(explained_var_scores)}")
print(f"Average R2 Score: {np.mean(outer_scores)}")
print(f"Average RMSE: {np.mean(rmse_scores)}")
print(f"Average MAE: {np.mean(mae_scores)}")
print(f"Average MedAE: {np.mean(medae_scores)}")


'''



from sklearn.metrics import mean_squared_error, explained_variance_score, r2_score, mean_absolute_error, median_absolute_error
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm


# 1. Generate Sample Data
np.random.seed(0)
X = np.sort(np.random.rand(50))
y = np.piecewise(X, [X < 0.5, X >= 0.5], [lambda X: 3*X + 1, lambda X: -2*X + 3])
y += np.random.normal(0, 0.1, 50)  # Adding some noise

# 2. Fit Segmented Regression Model
# Determine breakpoint
breakpoint = 0.5

# Segment 1
X1 = X[X < breakpoint]
y1 = y[X < breakpoint]
X1 = sm.add_constant(X1)
model1 = sm.OLS(y1, X1).fit()

# Segment 2
X2 = X[X >= breakpoint]
y2 = y[X >= breakpoint]
X2 = sm.add_constant(X2)
model2 = sm.OLS(y2, X2).fit()

# 3. Evaluate the Overall Model
y_pred = np.concatenate([model1.predict(X1), model2.predict(X2)])
mse = np.mean((y - y_pred)**2)
rsqaure  = r2_score(y, y_pred)

print(f"Mean Squared Error: {mse}", "rsquare", rsqaure)

# Plotting for visualization
plt.scatter(X, y, color='black')
plt.plot(X[X < breakpoint], model1.predict(X1), color='blue', label='Segment 1')
plt.plot(X[X >= breakpoint], model2.predict(X2), color='red', label='Segment 2')
plt.xlabel('X')
plt.ylabel('y')
plt.legend()
plt.show()
