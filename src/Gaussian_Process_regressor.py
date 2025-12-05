import numpy as np
import matplotlib.pyplot as plt
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
# 1. Generate synthetic data
rng = np.random.default_rng(seed=42)
X = np.sort(5 * rng.random(20))[:, np.newaxis]
y = np.sin(X).ravel() + 0.5 * (0.5 - rng.random(X.shape[0]))  # noise
# 2. Model Training
# Kernel = Constant term * RBF term (common choice for regression tasks)
kernel = C(1.0, (1e-3, 1e3)) * RBF(1.0, (1e-2, 1e2))
gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10)
gp.fit(X, y)
# 3. Prediction and Visualization
X_test = np.linspace(0, 5, 1000)[:, np.newaxis]
y_pred, sigma = gp.predict(X_test, return_std=True)
plt.figure(figsize=(10, 5))
plt.plot(X, y, 'r.', markersize=10, label='Observations')
plt.plot(X_test, y_pred, 'k', lw=1, label='Prediction')
plt.fill_between(X_test.ravel(), y_pred - 1.96*sigma, y_pred + 1.96*sigma, alpha=0.2, label='95% confidence interval')
plt.xlabel('Input')
plt.ylabel('Output')
plt.title('Gaussian Process Regression')
plt.legend()
plt.show()



###### Bayesian Regressor Model ############

from sklearn.linear_model import BayesianRidge
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_regression
from sklearn.metrics import mean_squared_error, explained_variance_score, r2_score
import numpy as np
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler, RobustScaler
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


data_group2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T1.txt',sep='\s+')
#data_group2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_patient_T1.txtt',sep='\s+')
feature_data_2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')
data2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')
#data_group2.insert(0,"Condition",1)
onecolumn = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/one_column_patient1.csv', sep ='\s+')
data2 = pd.concat([onecolumn, feature_data_2], axis='columns')
data11 = pd.concat([data2,  data_group2], axis= 'columns')


#data11 = pd.concat([data_group2, feature_data_2, onecolumn], axis='columns')

data11

data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T2.txt',sep='\s+')
#data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_patient_T2.txtt',sep='\s+')
feature_data_3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T2_Metadata.txt',sep='\s+')
onecolumn = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/one_column_patient2.csv', sep ='\s+')
#group4 = pd.concat([data_group3, feature_data_3], axis=0)
data2 = pd.concat([onecolumn, feature_data_3], axis='columns')
data11 = pd.concat([data2,  data_group3], axis= 'columns')




constant = 0.0000009
data1 = data11.fillna(constant)
#data = np.log10(data1.replace(0, constant))
data = data1.replace(0,constant)
X = data.drop('BMI', axis= 1)
y = data['BMI']


feature_names = X.columns
outer_scores = []
mse_scores = []
explained_var_scores = []
rsquare_score = []

kf = KFold(n_splits=5, shuffle=True, random_state=42) # I had 10 splits that gave me one model for controls  with best option. 20 is not fine, 15 is also good

scores = []
for train_index, test_index in kf.split(X):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y[train_index], y[test_index]
    # Scale the training data and transform the test data
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)
    # Compute VIF
    vif_data = pd.DataFrame()
    vif_data["feature"] = X_train_scaled.columns
    vif_data["VIF"] = [variance_inflation_factor(X_train_scaled.values, i) for i in range(X_train_scaled.shape[1])]
    selected_features = vif_data[vif_data["VIF"] < 4]["feature"].tolist()
    print(selected_features, 'selected by VIF')
    X_train_selected = X_train_scaled[selected_features]
    X_test_selected = X_test_scaled[selected_features]

    # Apply RFE with cross-validation
    estimator = BayesianRidge()
    selector = RFECV(estimator, step=1, cv=5)
    print(selector, "RFECV estimator")
    selector.fit(X_train_scaled[selected_features], y_train)
    selected_features_rfe = np.array(selected_features)[selector.support_].tolist()
    #selector.fit(X_train_selected, y_train)
    #selected_features_rfe = X_train_selected.columns[selector.support_].tolist()
    #X_train_final = X_train_selected[selected_features_rfe]
    #X_test_final = X_test_selected[selected_features_rfe]
    # Hyperparameter tuning
    param_grid = {
        'alpha_1': [1e-6, 1e-5, 1e-4],
        'alpha_2': [1e-6, 1e-5, 1e-4],
        'lambda_1': [1e-6, 1e-5, 1e-4],
        'lambda_2': [1e-6, 1e-5, 1e-4]
    }
    grid = GridSearchCV(estimator, param_grid, cv=5)
    grid.fit(X_train_scaled[selected_features_rfe], y_train)
    best_estimator = grid.best_estimator_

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

    print(f"Fold {len(outer_scores)}:")
    print(f"R^2 Score: {r2}")
    print(f"Mean Squared Error: {mse}")
    print(f"Explained Variance: {explained_var}")
    print(f'Uncertainty in standard deviation : {y_std}')
    print("-" * 50)
    # Evaluate the model on the test set and store the result
    #score = best_estimator.score(X_test, y_test)  # R^2 score
    #outer_scores.append(score)
#print(f"Average R^2 score over all folds: {np.mean(outer_scores)}")
#print(f"Average MSE over all folds: {np.mean(mse_scores)}")
print(f"Average R^2 score over all folds: {np.mean(outer_scores)} ± {np.std(outer_scores) / np.sqrt(kf.get_n_splits())}")
print(f"Average MSE over all folds: {np.mean(mse_scores)} ± {np.std(mse_scores) / np.sqrt(kf.get_n_splits())}")
print(f"Average Explained Variance over all folds: {np.mean(explained_var_scores)} ± {np.std(explained_var_scores) / np.sqrt(kf.get_n_splits())}")


########## Boot-Strapping ##############

def bootstrap_resample(X, y, n=None):
    if n == None:
        n = len(X)
    resample_idx = np.random.choice(len(X), size=n, replace=True)
    X_resampled = X.iloc[resample_idx]
    y_resampled = y.iloc[resample_idx]
    return X_resampled, y_resampled
# KFold
kf = KFold(n_splits=10, shuffle=True, random_state=42)

mse_scores = []
explained_var_scores = []
rsquare_score = []

for train_index, test_index in kf.split(X):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y[train_index], y[test_index]
    # Bootstrap the training data
    X_train, y_train = bootstrap_resample(X_train, y_train)
    # Scale data
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Compute VIF for feature selection
    vif_data = pd.DataFrame()
    vif_data["feature"] = X.columns
    vif_data["VIF"] = [variance_inflation_factor(X_train, i) for i in range(X_train.shape[1])]
    print(vif_data['VIF'])
    selected_features = vif_data[vif_data["VIF"] < 5]["feature"].tolist()
    #print(vif_data[vif_data["VIF"]])

    # RFE feature selection
    estimator = BayesianRidge()
    selector = RFECV(estimator, step=1, cv=5)
    selector.fit(X_train, y_train)
    X_train = selector.transform(X_train)
    X_test = selector.transform(X_test)

    # Hyperparameter tuning
    param_grid = {
        'alpha_1': [1e-6, 1e-5, 1e-4],
        'alpha_2': [1e-6, 1e-5, 1e-4],
        'lambda_1': [1e-6, 1e-5, 1e-4],
        'lambda_2': [1e-6, 1e-5, 1e-4]
    }
    grid = GridSearchCV(estimator, param_grid, cv=5)
    grid.fit(X_train, y_train)
    best_estimator = grid.best_estimator_

    # Prediction & Metrics
    y_pred = best_estimator.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    explained_var = explained_variance_score(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    mse_scores.append(mse)
    explained_var_scores.append(explained_var)
    rsquare_score.append(r2)

    print(f"Fold {len(rsquare_score)}:")
    print(f"R^2 Score: {r2}")
    print(f"Mean Squared Error: {mse}")
    print(f"Explained Variance: {explained_var}")
    print("-" * 50)




#########   2nd BootStrapping   ##############

len(X)
X
##### For patient T2  ############

features_to_extract = [
    "serotonin",
    "dopamine",
    "hydroxytryptophan",
    "Akkermansia",
    "Alistipes",
    "Barnesiella",
    "Collinsella",
    "Dialister",
    "Erysipelatoclostridium",
    "Lachnoclostridium",
    "Parabacteroides",
    "Prevotella",
    "Ruminococcus"
]

features = X.columns
X = X[X[features].isin(features_to_extract)]
print(X)
X = X[features_to_extract]
X

X
##########   2nd model performance
from sklearn.preprocessing import PowerTransformer

def bootstrap_resample(X, y, n=None):
    if n == None:
        n = len(X)
    resample_idx = np.random.choice(len(X), size=n, replace=True)
    X_resampled = X.iloc[resample_idx]
    y_resampled = y.iloc[resample_idx]
    return X_resampled, y_resampled

def calculate_vif(X):
    vif_data = pd.DataFrame()
    vif_data["feature"] = X.columns
    vif_data["VIF"] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
    return vif_data
# KFold
kf = KFold(n_splits=10, shuffle=True, random_state=42)
mse_scores = []
explained_var_scores = []
rsquare_score = []
for train_index, test_index in kf.split(X):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y[train_index], y[test_index]
    # Bootstrap the training data
    X_train, y_train = bootstrap_resample(X_train, y_train)
    # Scale data
    #scaler = StandardScaler()
    #scaler = RobustScaler()
    #X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns)
    #X_test = pd.DataFrame(scaler.transform(X_test), columns=X.columns)
    # Power transform
    power = PowerTransformer(method='yeo-johnson', standardize=True)
    X_train = pd.DataFrame(power.fit_transform(X_train), columns=X.columns)
    X_test = pd.DataFrame(power.transform(X_test), columns=X.columns)
    # Drop features iteratively based on VIF
    high_vif = True
    while high_vif:
        try:
            vif_data = calculate_vif(X_train)
            max_vif = vif_data["VIF"].max()
            if max_vif > 7.5: # VIF threshold
                remove = vif_data.sort_values("VIF", ascending=False).iloc[0]
                X_train = X_train.drop(remove["feature"], axis=1)
                X_test = X_test.drop(remove["feature"], axis=1)
            else:
                high_vif = False
        except np.linalg.LinAlgError:  # Skip this fold if there's an error calculating the VIF
            continue
    # If after the VIF adjustment, any feature has infinite VIF, we skip this iteration
    if np.isinf(vif_data["VIF"]).any():
        continue
#   while high_vif:
#        vif_data = calculate_vif(X_train)
#        print(vif_data)
#        max_vif = vif_data["VIF"].max()
#        if max_vif > 10:
#            remove = vif_data.sort_values("VIF", ascending=False).iloc[0]
#            X_train = X_train.drop(remove["feature"], axis=1)
#            X_test = X_test.drop(remove["feature"], axis=1)
#        else:
#            high_vif = False
    # RFE feature selection
    estimator = BayesianRidge()
    selector = RFECV(estimator, step=1, cv=5)   # 5 validation test
    selector.fit(X_train, y_train)
    #selected_features = X_train.columns[selector.support_]
    X_train = selector.transform(X_train)
    X_test = selector.transform(X_test)
    # Hyperparameter tuning
    param_grid = {
        'alpha_1': [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
        'alpha_2': [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
        'lambda_1': [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
        'lambda_2': [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
    }
    grid = GridSearchCV(estimator, param_grid, cv=5)
    grid.fit(X_train, y_train)
    best_estimator = grid.best_estimator_
    print("best estimator", best_estimator)

    # Prediction & Metrics
    y_pred = best_estimator.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    explained_var = explained_variance_score(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    mse_scores.append(mse)
    explained_var_scores.append(explained_var)
    rsquare_score.append(r2)

    print(f"Fold {len(rsquare_score)}:")
    print(f"R^2 Score: {r2}")
    print(f"Mean Squared Error: {mse}")
    print(f"Explained Variance: {explained_var}")
    print("-" * 50)




#### Model performance


from sklearn.model_selection import validation_curve

# Define range for the hyperparameter
param_range = np.logspace(-6, -4, 5)

train_scores, test_scores = validation_curve(
    BayesianRidge(), X_train_final, y_train, param_name="alpha_1", param_range=param_range,
    scoring="neg_mean_squared_error", cv=5)

train_scores_mean = np.mean(train_scores, axis=1)
train_scores_std = np.std(train_scores, axis=1)
test_scores_mean = np.mean(test_scores, axis=1)
test_scores_std = np.std(test_scores, axis=1)

plt.figure()
plt.title("Validation Curve with BayesianRidge for alpha_1")
plt.xlabel("alpha_1")
plt.ylabel("Score (Negative MSE)")
plt.ylim(-10, 0)  # Depending on the data, you might need to adjust the y-axis limits
plt.semilogx(param_range, train_scores_mean, label="Training score", color="r")
plt.fill_between(param_range, train_scores_mean - train_scores_std,
                 train_scores_mean + train_scores_std, alpha=0.2, color="r")
plt.semilogx(param_range, test_scores_mean, label="Cross-validation score", color="g")
plt.fill_between(param_range, test_scores_mean - test_scores_std,
                 test_scores_mean + test_scores_std, alpha=0.2, color="g")
plt.legend(loc="best")
plt.show()




# Using coefficients as feature importance
importance = best_estimator.coef_
features = X_train_final.columns

# Sorting features based on importance
sorted_idx = np.argsort(importance)
plt.figure(figsize=(10, 12))
plt.title("Feature Importances (using coefficients)")
plt.barh(range(len(sorted_idx)), importance[sorted_idx], align='center')
plt.yticks(range(len(sorted_idx)), [features[i] for i in sorted_idx])
plt.xlabel('Relative Importance')
plt.show()




######### Simple Ridge regression ##############



import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_squared_error, explained_variance_score, r2_score
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.feature_selection import RFECV


def bootstrap_resample(X, y, n=None):
    if n is None:
        n = len(X)

    resample_idx = np.random.choice(len(X), size=n, replace=True)
    X_resampled = X.iloc[resample_idx]
    y_resampled = y.iloc[resample_idx]
    return X_resampled, y_resampled


def calculate_vif(X):
    vif_data = pd.DataFrame()
    vif_data["feature"] = X.columns
    vif_data["VIF"] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
    return vif_data


data1 = data11.fillna(0.0000009)  # Using the constant you defined earlier
data = data1.replace(0, 0.0000009)
X = data.drop('BMI', axis=1)
y = data['BMI']
kf = KFold(n_splits=5, shuffle=True, random_state=42)
mse_scores = []
explained_var_scores = []
rsquare_score = []

for train_index, test_index in kf.split(X):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y[train_index], y[test_index]
    # Bootstrap resampling
    X_train, y_train = bootstrap_resample(X_train, y_train)
    # Scale data
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Compute VIF and drop features iteratively
    while True:
        vif_data = calculate_vif(pd.DataFrame(X_train, columns=X.columns))
        if vif_data["VIF"].max() > 5:
            remove = vif_data.sort_values("VIF", ascending=False).iloc[0]["feature"]
            X_train = pd.DataFrame(X_train, columns=X.columns).drop(columns=remove)
            X_test = pd.DataFrame(X_test, columns=X.columns).drop(columns=remove)
            X = X.drop(columns=remove)
        else:
            break

    # Ridge Regression with Cross-Validation for alpha tuning
    ridge = RidgeCV(alphas=[1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000], cv=5, store_cv_values=True)
    ridge.fit(X_train, y_train)

    # Prediction & Metrics using the best model
    y_pred = ridge.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    explained_var = explained_variance_score(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    mse_scores.append(mse)
    explained_var_scores.append(explained_var)
    rsquare_score.append(r2)

    print(f"Fold {len(rsquare_score)}:")
    print(f"R^2 Score: {r2}")
    print(f"Mean Squared Error: {mse}")
    print(f"Explained Variance: {explained_var}")
    print("-" * 50)




################ Simplest version of Baysian Ridge Regression ################
'''
# Generate some synthetic data
#X, y = make_regression(n_samples=1000, n_features=10, noise=0.1, random_state=42)
# Split data
X_train_unsacle, X_test_unscale, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_unsacle)
X_test  = scaler.transform(X_test_unscale)
# Bayesian Ridge Regression
model = BayesianRidge()
model.fit(X_train, y_train)
# Predict
y_pred = model.predict(X_test)
# Predictive uncertainty (Standard Deviation)
y_std = np.sqrt(1 / model.alpha_)
# Evaluate the model
mse = mean_squared_error(y_test, y_pred)
explained = explained_variance_score(y_test, y_pred)
rsquare  = r2_score(y_test, y_pred)
print(f"Mean Squared Error: {mse}")
print(f'exaplained variance : {explained}')
print(f'rsquare : {rsquare}')
print(f"Uncertainty (Standard Deviation): {y_std}")

# To visualize how well our model has learned the posterior distributions of the parameters:
import matplotlib.pyplot as plt
plt.figure(figsize=(8, 5))
plt.title("Weights of the model")
plt.bar(np.arange(X_test.shape[1]), model.coef_)
plt.show()
# Assuming model is already trained
coefficients = model.coef_
# Print out feature coefficients
for feature, coef in zip(feature_names, coefficients):
    print(f"{feature}: {coef}")


'''