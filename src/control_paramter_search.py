
mse_scores = []
outer_scores = []
explained_var_scores = []
rmse_scores = []
mae_scores = []
medae_scores = []
kf = KFold(n_splits=20, shuffle=True, random_state=42) # I had 10 (25) splits that gave me one model for controls  with best option. 20 is not fine, 15 is also good
scores = []
for train_index, test_index in kf.split(X):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y[train_index], y[test_index]
    # Scale the training data and transform the test data
    scaler = StandardScaler() # with 25
    #scaler = RobustScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)
    scaler_y = StandardScaler()
    #scaler_y = RobustScaler()
    y_train = scaler_y.fit_transform(y_train.values.reshape(-1, 1))
    y_test = scaler_y.transform(y_test.values.reshape(-1, 1))
    # Compute VIF
    vif_data = pd.DataFrame()
    vif_data["feature"] = X_train_scaled.columns
    vif_data["VIF"] = [variance_inflation_factor(X_train_scaled.values, i) for i in range(X_train_scaled.shape[1])]
    selected_features = vif_data[vif_data["VIF"] < 5]["feature"].tolist() # for control less than 5
    #print(selected_features, 'selected by VIF', "The VIF", vif_data['VIF'])
    X_train_selected = X_train_scaled[selected_features]
    X_test_selected = X_test_scaled[selected_features]
    # Apply RFE with cross-validation
    estimator = BayesianRidge()
    selector = RFECV(estimator, step=1, cv=5)
    #print(selector, "RFECV estimator")
    selector.fit(X_train_scaled[selected_features], y_train)
    selected_features_rfe = np.array(selected_features)[selector.support_].tolist()
    # Hyperparameter tuning
    param_grid = {
        'alpha_1': [ 1e-6, 1e-5, 1e-4, 1e-3,1e-2, 1e-1], # 1e-6
        'alpha_2': [ 1e-6, 1e-5, 1e-4, 1e-3,1e-2, 1e-1], # 1e-6
        'lambda_1': [ 1e-6, 1e-5, 1e-4, 1e-3,1e-2, 1e-1], # 1e-6
        'lambda_2': [ 1e-6, 1e-5, 1e-4, 1e-3,1e-2, 1e-1], # 1e-6
        #'max_iter': [400,500], # default 300
        #'tol': [1e-3,1.e-5, 1.e-4] # default 1e-3
    }
    print(" Printing for the grid search")
    #grid = GridSearchCV(estimator, param_grid, cv=5, n_jobs=-1)
    grid = skopt.BayesSearchCV(estimator, param_grid, cv=5, n_iter=10, scoring='neg_mean_squared_error', random_state=42 ,return_train_score=True)
    #grid.fit(X_train, y_train)
    grid.fit(X_train_scaled[selected_features_rfe], y_train)
    print(" Printing for the cross validation")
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
from skopt import BayesSearchCV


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
data11 = pd.concat([data1, data_group1], axis= 'columns')

constant = 0.0000009
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
imputer = IterativeImputer(random_state=0)
data11_imputed = imputer.fit_transform(data11)
data11_ = pd.DataFrame(data11_imputed, columns=data11.columns)
#data = np.log(data11_.replace(0,constant))
dataas = (data11_.replace(0,constant))

#power = PowerTransformer(method='yeo-johnson', standardize=True) # No I did not power transform it
#data = pd.DataFrame(power.fit_transform(dataa), columns=dataa.columns) # No I did not

list = ['BMI', 'EDE-Q', 'serotonin', 'dopamine', 'kynurenine', 'hydroxytryptophan', 'GABA', 'tyramine', 'Akkermansia', 'Alistipes', 'Anaerostipes', 'Bacteroides', 'Barnesiella', 'Dialister', 'Eubacterium', 'Lachnoclostridium', 'Oscillibacter', 'Parabacteroides', 'Prevotella', 'Ruminiclostridium', 'Ruminococcus']
dataa = dataas[list]

'''
#list_of_mi = ['BMI','Alistipes', 'Erysipelatoclostridium', 'kynurenine','serotonin','Ruminiclostridium','Collinsella','EDE-Q','dopamine','Lachnoclostridium','GABA','Bifidobacterium','Parabacteroides']
list_of_mi = [
    "BMI",
    "Alistipes",
    "Erysipelatoclostridium",
    "kynurenine",
    "serotonin",
    "Ruminiclostridium",
    "Collinsella",
    "EDE-Q",
    "dopamine",
    "Lachnoclostridium",
    "GABA",
    "Bifidobacterium",
    "Parabacteroides"
]
len(list_of_mi)
dataas
data_mi = dataas[list_of_mi]
'''

#X = dataa.drop(['BMI','dopamine'], axis= 1)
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

X_train_unscaled, X_test_unscaled, y_train_unscaled, y_test_unscaled = train_test_split(X,y, test_size=20,random_state=42)
import numpy as np
from sklearn.model_selection import RandomizedSearchCV
import xgboost as xgb

'''
param_dist = {
    'alpha_1': [1e-2, 1e-1, 10, 50,100, 200,300, 400,500], # ,600,700,800,900,1000,1100,1200,1300,1400,1500],
    'alpha_2': [1e-2,1e-1, 10, 50,100, 200,300, 400,500], #,600,700,800,900,1000,1100,1200,1300,1400,1500],
    'lambda_1': [1e-2,1e-1, 10, 50,100, 200,300, 400,500], # ,600,700,800,900,1000,1100,1200,1300,1400,1500],
    'lambda_2': [1e-2,1e-1, 10, 50,100, 200,300, 400,500], #,600,700,800,900,1000,1100,1200,1300,1400,1500],
    'max_iter': np.arange(300, 2000, 20),  # [400, 500, 600, 700, 800, 900, 1000, 1100], # how many times model iterates in order to converge
    'tol': [1.e-1, 1.e-2, 1.e-3],  # I added 1.e-2 at 25 folds this was nice
    'compute_score': [True],
}
'''

#param_dist = {'tol': [1e-06,1e-1], 'max_iter': [680,800], 'lambda_2': [1,10,100], 'lambda_1': [10,50,100], 'compute_score': [True], 'alpha_2': [1e-06,1e-1], 'alpha_1': [0.01,100]}

param_dist = {'tol': [1e-06,1e-1], 'max_iter': [300,800], 'lambda_2': [1e-6,1e-5,1e-4,1e-7], 'lambda_1': [0.00001, 10,50,100], 'compute_score': [True], 'alpha_2': [1e-06,1e-4,1e-3,1e-2,1e-1], 'alpha_1': [1e-6,1e-5]}

'''
param_dist = {
    'alpha_1': [0.001,1, 10, 100, 1200], #[1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 50, 100, 150, 200, 250,
                           #300, 315, 330, 350, 370, 400,500,600,700,800,900,1000,1050,1100,1200,1300],
    'alpha_2': [1e-6, 1,10,100, 1000], #[1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 50, 100, 150, 200, 250,
                           #300, 315, 330, 350, 370, 400,500,600,700,800,900,1000,1050,1100,1200,1300],
    'lambda_1':  [1, 1,10, 100, 1200], #[1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 50, 100, 150, 200, 250,
                            #300, 315, 330, 350, 370, 400,500,600,700,800,900,1000,1050,1100,1200,1300],
    'lambda_2': [ 1e-5, 1, 10, 100, 800 ], #[1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 50, 100, 150, 200, 250,
                            #300, 315, 330, 350, 370, 400,500,600,700,800,900,1000,1050,1100,1200,1300],
    'max_iter': [300,1800],  # [400, 500, 600, 700, 800, 900, 1000, 1100],
    'tol': [1.e-6, 1.e-3, 1.e-2, 1e-1],  # I added 1.e-2 at 25 folds this was nice
    'compute_score': [True],
}
'''
'''
from skopt.space import Integer
param_dist = {
    'alpha_1': [1e-1, 5000],
    'alpha_2': [1e-1, 5000],
    'lambda_1': [1e-1, 5000],
    'lambda_2': [1e-1, 5000],
    'max_iter': [300, 10000],
    'tol': [1e-6,1e-3, 1e-1],
    'compute_score': [True]
}
'''
from sklearn.pipeline import Pipeline
# Define the pipeline
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('br', BayesianRidge())
])
# Adjust param_dist to prefix with 'br__' for BayesianRidge parameters within the pipeline
param_dist_pipeline = {'br__' + key: value for key, value in param_dist.items()}
# Initialize RandomizedSearchCV with pipeline
#scoring_metrics = ['r2', 'neg_mean_squared_error', 'explained_variance']
#random_search = RandomizedSearchCV(
random_search = BayesSearchCV(
    pipeline,
    search_spaces=param_dist_pipeline,
    n_iter=1000,
    scoring='neg_mean_squared_error',
    refit='neg_mean_squared_error',  # Refit the model using R squared
    cv=10,
    n_jobs=-1,
    random_state=42
)
# Apply RandomizedSearchCV on the unscaled data because our pipeline will handle the scaling
random_search.fit(X_train_unscaled, y_train_unscaled)
print("Best Parameters:", random_search.best_params_)
best_model = random_search.best_estimator_
# Initialize the scaler
y_scaler = StandardScaler()
y_train_scaled = y_scaler.fit_transform(y_train_unscaled.to_numpy().reshape(-1, 1)).ravel()
y_test_scaled  = y_scaler.transform(y_test_unscaled.to_numpy().reshape(-1,1)).ravel()

print("#### Train Error Transformed \n")
y_pred = best_model.predict(X_train_unscaled) # just name is unscaled but it is scaled internally
print("R^2 Score transformed Train:", r2_score(y_train_scaled, y_pred))
print("MSE transformed Train :", mean_squared_error(y_train_scaled, y_pred))
print("Explained Variance transformed Train :", explained_variance_score(y_train_scaled, y_pred))

print("#### Train Error Original \n")
y_pred_train_scaled = best_model.predict(X_train_unscaled)
y_pred_train_original = y_scaler.inverse_transform(y_pred_train_scaled.reshape(-1, 1)).ravel()
print("R^2 Score transformed Train Original: ", r2_score(y_train_unscaled, y_pred_train_original))
print("MSE transformed Train Original :", mean_squared_error(y_train_unscaled, y_pred_train_original))
print("Explained Variance transformed Train Original :", explained_variance_score(y_train_unscaled, y_pred_train_original))

'''
# Transform X_train_unscaled using the pipeline up to (and including) the scaler step
pipeline.fit(X_train_unscaled, y_train_unscaled)
X_train_scaled = pipeline.named_steps['scaler'].transform(X_train_unscaled)
X_train_original_space = pipeline.named_steps['scaler'].inverse_transform(X_train_scaled)
y_pred_train_original = best_model.predict(X_train_original_space)
print("R^2 Score transformed Train Original: ", r2_score(y_train_unscaled, y_pred_train_original))
print("MSE transformed Train Original :", mean_squared_error(y_train_unscaled, y_pred_train_original))
print("Explained Variance transformed Train Original :", explained_variance_score(y_train_unscaled, y_pred_train_original))
'''

y_pred_scaled = best_model.predict(X_test_unscaled) # These predictions are in the scaled space
y_pred_original = y_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel() # Inverting the transformation

print("##### Test Error Transformed #### \n")
print("R^2 Score Test Transformed :", r2_score(y_test_scaled, y_pred_scaled))
print("MSE Test transfomred :", mean_squared_error(y_test_scaled, y_pred_scaled))
print("Explained Variance Test transformed :", explained_variance_score(y_test_scaled, y_pred_scaled))

print("##### Test Error original #### \n")
print("R^2 Score Test Original:", r2_score(y_test_unscaled, y_pred_original))
print("MSE Test Original :", mean_squared_error(y_test_unscaled, y_pred_original))
print("Explained Variance Test Original :", explained_variance_score(y_test_unscaled, y_pred_original))

'''
print("Best R^2 Score:", random_search.cv_results_['mean_test_r2'][random_search.best_index_])
print("Best MSE (remember this is negative MSE):", -random_search.cv_results_['mean_test_neg_mean_squared_error'][random_search.best_index_])
print("Best Explained Variance:", random_search.cv_results_['mean_test_explained_variance'][random_search.best_index_])
best_model = random_search.best_estimator_
'''
from joblib import dump
# Save the model to a file
dump(best_model, '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/best_model_control_with_R2_again_basyesRidge_21_51.joblib')
# R^2 scores
'''
mean_test_r2 = random_search.cv_results_['mean_test_r2']
# Get the indices sorted by mean_test_r2 in descending order
sorted_indices = np.argsort(mean_test_r2)[::-1]
# Extract top 10 R^2 scores and corresponding parameters
top_10_r2_scores = mean_test_r2[sorted_indices[:10]]
top_10_params = np.array(random_search.cv_results_['params'])[sorted_indices[:10]]
# Create a DataFrame and save to CSV
df = pd.DataFrame(top_10_params)
df['mean_test_r2'] = top_10_r2_scores
df.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/top_10_models_control_r2_refit.csv', index=False)
###############
# Get the explained variance
mean_test_r2 = random_search.cv_results_['mean_test_explained_variance']
# Get the indices sorted by mean_test_r2 in descending order
sorted_indices = np.argsort(mean_test_r2)[::-1]
# Extract top 10 R^2 scores and corresponding parameters
top_10_r2_scores = mean_test_r2[sorted_indices[:10]]
top_10_params = np.array(random_search.cv_results_['params'])[sorted_indices[:10]]
# Create a DataFrame and save to CSV
df = pd.DataFrame(top_10_params)
df['mean_test_explained_variance'] = top_10_r2_scores
df.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/top_10_models_control_explained_variance_refit.csv', index=False)
###################
# Get the negative mean squared error
mean_test_r2 = -random_search.cv_results_['mean_test_neg_mean_squared_error']
# Get the indices sorted by mean_test_r2 in descending order
sorted_indices = np.argsort(mean_test_r2)[::-1]
# Extract top 10 R^2 scores and corresponding parameters
top_10_r2_scores = mean_test_r2[sorted_indices[:10]]
top_10_params = np.array(random_search.cv_results_['params'])[sorted_indices[:10]]
# Create a DataFrame and save to CSV
df = pd.DataFrame(top_10_params)
df['mean_test_neg_mean_squared_error'] = top_10_r2_scores
df.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/top_10_models_control_neg_mean_squared_error_refit.csv', index=False)
'''


'''
baysianRidge_model = BayesianRidge()
random_search = RandomizedSearchCV(
    baysianRidge_model,
    param_distributions=param_dist,
    n_iter=500000,  # Number of parameter settings that are sampled (change this based on your computational capacity)
    scoring='neg_mean_squared_error',  # or whatever metric you want to use
    cv=10,  # Number of cross-validation folds (adjust based on your dataset size)
    verbose=1,
    n_jobs=-1,  # Use all CPU cores
    random_state=42
)
scaler = StandardScaler()  # with 25
X_train = pd.DataFrame(scaler.fit_transform(X_train_unscaled), columns=X_train_unscaled.columns)
X_test = pd.DataFrame(scaler.transform(X_test_unscaled), columns=X_test_unscaled.columns)
scaler_y = StandardScaler()
y_train = scaler_y.fit_transform(y_train_unscaled.values.reshape(-1, 1)).ravel()
y_test = scaler_y.transform(y_test_unscaled.values.reshape(-1, 1)).ravel()
random_search.fit(X_train, y_train)
print("Best Parameters:", random_search.best_params_)
print("Best Score:", -random_search.best_score_)  # Since we used negative MSE, negate it to get the actual MSE
'''

############################################################################
############   Intermediate Results          ##########################
############################################################################
import matplotlib.pyplot as plt
mean_test_scores = -random_search.cv_results_['mean_test_score']  # Negate if using negative scoring like neg_mean_squared_error
plt.hist(mean_test_scores, bins=20, edgecolor='black')
plt.xlabel('Mean Test Score (MSE, for example)')
plt.ylabel('Number of Models')
plt.title('Distribution of Test Scores Across Evaluated Models')
plt.show()
top_n = 5
sorted_indices = np.argsort(mean_test_scores)[:top_n]
for i in sorted_indices:
    print("Rank:", i+1)
    print("Mean Test Score:", mean_test_scores[i])
    print("Parameters:", random_search.cv_results_['params'][i])
    print("------")
best_model = random_search.best_estimator_
from joblib import dump
# Save the model to a file
dump(best_model, '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/best_model_control_with_r2.joblib')
from joblib import load
# Load the model from the file
loaded_model = load('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/best_model_control_with_r2.joblib')
############################################################################
##############      Cross Validation                ########################
############################################################################
list_of_mi = ['BMI','Alistipes', 'Erysipelatoclostridium', 'kynurenine','serotonin','Ruminiclostridium','Collinsella','EDE-Q','dopamine','Lachnoclostridium','GABA','Bifidobacterium','Parabacteroides']
len(list_of_mi)
dataas
data_mi = dataas[list_of_mi]
X = dataas.drop(['BMI'], axis= 1)
y = dataa['BMI']

from joblib import dump
#Correct way of validating it
from sklearn.model_selection import train_test_split
X_trainval, X_test, y_trainval, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
#scaler = StandardScaler()  # with 25
#X_train = pd.DataFrame(scaler.fit_transform(X_trainval), columns=X_trainval.columns)
#X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)
scaler_y = StandardScaler()  # with 25
y_trainval_scaled = pd.DataFrame(scaler_y.fit_transform(y_trainval.values.reshape(-1,1)))
y_test_scaled = pd.DataFrame(scaler_y.transform(y_test.values.reshape(-1,1)))
# Saving the target scaler right after fitting and transforming
dump(scaler_y, '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/target_scaler_control_with_MSE_3.joblib')
best_model = random_search.best_estimator_
predictions_scaled = best_model.predict(X_test) #(X_test_scaled)
# Inverse transform predictions to original scale
predictions_original = scaler_y.inverse_transform(predictions_scaled.reshape(-1, 1))
mse_scaled = mean_squared_error(y_test_scaled, predictions_scaled) # since  y_test was not scaled in the model
r2_scaled = r2_score(y_test_scaled, predictions_scaled)
expt_scaled = explained_variance_score(y_test_scaled, predictions_scaled)
mse_original = mean_squared_error(y_test, predictions_original)
r2_original = r2_score(y_test, predictions_original)
exp_var_original = explained_variance_score(y_test, predictions_original)
# Print the results
print(f"Mean Squared Error on Test Set (scaled): {mse_scaled}, (original): {mse_original}")
print(f"R^2 Score on Test Set (scaled): {r2_scaled}, (original): {r2_original}")
print(f"Explained Variance on Test Set (scaled): {expt_scaled}, (original): {exp_var_original}")










from sklearn.model_selection import train_test_split
X_trainval, X_test, y_trainval, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()  # with 25
# scaler = RobustScaler()
X_train = pd.DataFrame(scaler.fit_transform(X_trainval), columns=X_trainval.columns)
X_test = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)
scaler_y = StandardScaler()
# scaler_y = RobustScaler()
y_train = scaler_y.fit_transform(y_trainval.values.reshape(-1, 1)).ravel()
y_test = scaler_y.transform(y_test.values.reshape(-1, 1)).ravel()

random_search.fit(X_train, y_train)
best_model = random_search.best_estimator_
predictions = best_model.predict(X_test)
# Now evaluate the performance on the test set
from sklearn.metrics import mean_squared_error, r2_score

y_pred_original = scaler_y.inverse_transform(predictions.reshape(-1,1))
y_test_original = scaler_y.inverse_transform(y_test.reshape(-1,1))
mse_original = mean_squared_error(y_test_original, y_pred_original)
rsquare_original = r2_score(y_test_original, y_pred_original)
exp_var_original = explained_variance_score(y_test_original, y_pred_original)

mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)
expt = explained_variance_score(y_test, predictions)
print(f"Mean Squared Error on Test Set: {mse}", " mse original  =  ", mse_original)
print(f"R^2 Score on Test Set: {r2}" , " rsquare", rsquare_original, "exp_variance original", expt, "exp variance original", exp_var_original)

