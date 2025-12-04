import numpy as np
import skopt
from xgboost import XGBRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error
import pandas as pd
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import PowerTransformer
from sklearn.model_selection import LeaveOneOut
import matplotlib as plt
from sklearn.model_selection import train_test_split, KFold, cross_val_score, cross_val_predict, cross_validate, learning_curve
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler, MaxAbsScaler
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score, roc_curve, confusion_matrix, explained_variance_score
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
dataas = (data11_.replace(0,constant))
from sklearn.model_selection import KFold, cross_val_score

#EDE-Q’, ‘serotonin’, ‘dopamine’, ‘kynurenine’, ‘hydroxytryptophan’, ‘GABA’, ‘tyramine’, ‘Akkermansia’, ‘Alistipes’, ‘Anaerostipes’, ‘Bacteroides’, ‘Barnesiella’, ‘Bifidobacterium’, ‘Dialister’, ‘Erysipelatoclostridium’, ‘Eubacterium’, ‘Lachnoclostridium’, ‘Oscillibacter’, ‘Parabacteroides’, ‘Prevotella’, ‘Ruminiclostridium’, ‘Ruminococcus

#list = ['BMI','EDE-Q', 'serotonin', 'dopamine', 'kynurenine', 'hydroxytryptophan', 'GABA', 'tyramine', 'Akkermansia', 'Alistipes', 'Anaerostipes', 'Bacteroides', 'Barnesiella', 'Bifidobacterium', 'Dialister', 'Erysipelatoclostridium', 'Eubacterium', 'Lachnoclostridium', 'Oscillibacter', 'Parabacteroides', 'Prevotella', 'Ruminiclostridium', 'Ruminococcus']
list = ['BMI', 'EDE-Q', 'serotonin', 'dopamine', 'kynurenine', 'hydroxytryptophan', 'GABA', 'tyramine', 'Akkermansia', 'Alistipes', 'Anaerostipes', 'Bacteroides', 'Barnesiella', 'Dialister', 'Eubacterium', 'Lachnoclostridium', 'Oscillibacter', 'Parabacteroides', 'Prevotella', 'Ruminiclostridium', 'Ruminococcus']
dataa = dataas[list]



'''
# Define the columns that need to be transformed (excluding 'BMI')
columns_to_transform = dataa.drop('BMI', axis=1).columns.tolist()
# Create a transformer for the features
#feature_transformer = StandardScaler()
feature_transformer = PowerTransformer(method='yeo-johnson', standardize=True)
# Using the consistent column order for transformations
X = pd.DataFrame(feature_transformer.fit_transform(dataa[columns_to_transform]), columns=columns_to_transform)
# Create a transformer for the target
target_transformer = PowerTransformer(method='yeo-johnson', standardize=True)#
#target_transformer = StandardScaler()
y = target_transformer.fit_transform(dataa[['BMI']]).ravel()  # Using .ravel() to get it in 1D
'''


X = dataa.drop(['BMI'], axis= 1)
y = dataa['BMI']


'''
from statsmodels.stats.outliers_influence import variance_inflation_factor
vif_data = pd.DataFrame()
vif_data["feature"] = X.columns
vif_data["VIF"] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
vif_data
selected_features = vif_data[vif_data["VIF"] < 5]["feature"].tolist()
#X_selected = X[selected_features]
X = X[selected_features]
predictors = X.columns
'''


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=20, random_state=42)
# Scaling target variable
scaler_y = StandardScaler()
y_train = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).ravel()
y_test = scaler_y.transform(y_test.values.reshape(-1, 1)).ravel()




import numpy as np
from sklearn.model_selection import RandomizedSearchCV
import xgboost as xgb
xgb_dart_param_dist = {
    'n_estimators': [30, 40, 50, 60, 70, 80, 90],
    'max_depth': np.arange(1,5),
    'min_child_weight': np.arange(1,5),
    'learning_rate': np.linspace(0.001, 0.1, 20),
    'subsample': [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    'gamma': np.linspace(0, 5, 20),
    'reg_alpha': [0.0001, 0.001, 0.01, 0.1, 1, 5, 10, 100,500,1000],
    'reg_lambda': [ 0.0001, 0.001, 0.01, 0.1, 1, 5, 10, 100, 500,1000],
    'booster': ['dart'],
    'sample_type': ['weighted'], # one can apply uniform as well
    'normalize_type': ['tree', 'forest'],
    'rate_drop': [0.1, 0.3, 0.5,0.7,0.9],
    'one_drop': [True, False],
    'skip_drop': [0.1, 0.3,0.5,0.7,0.9],
    'eval_metric': ['rmse'],
    'objective': ['reg:squarederror']
}
from sklearn.pipeline import Pipeline
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('xgb', xgb.XGBRegressor())
])
random_search = RandomizedSearchCV(
    pipeline,
    param_distributions={
        'xgb__' + key: value for key, value in xgb_dart_param_dist.items()
    },
    n_iter=100000,
    scoring='neg_mean_squared_error',
    cv=10,
    verbose=1,
    n_jobs=-1,
    random_state=42
)
# Fit the model
random_search.fit(X_train, y_train)
# Print the results
print("Best Parameters:", random_search.best_params_)
print("Best Score:", -random_search.best_score_)

####### Metric Evaluation #######

best_model = random_search.best_estimator_
# Predict on the scaled test set using the best model
X_test_scaled = best_model.named_steps['scaler'].transform(X_test)  # Scale X_test
predictions_scaled = best_model.predict(X_test_scaled)
# Inverse transform predictions to original scale
predictions_original = scaler_y.inverse_transform(predictions_scaled.reshape(-1, 1))
# Calculate metrics
mse_scaled = mean_squared_error(y_test, predictions_scaled)
r2_scaled = r2_score(y_test, predictions_scaled)
expt_scaled = explained_variance_score(y_test, predictions_scaled)
mse_original = mean_squared_error(y_test, predictions_original)
r2_original = r2_score(y_test, predictions_original)
exp_var_original = explained_variance_score(y_test, predictions_original)
# Print the results
print(f"Mean Squared Error on Test Set (scaled): {mse_scaled}, (original): {mse_original}")
print(f"R^2 Score on Test Set (scaled): {r2_scaled}, (original): {r2_original}")
print(f"Explained Variance on Test Set (scaled): {expt_scaled}, (original): {exp_var_original}")




'''
X_trainval, X_test, y_trainval, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Target scaling
scaler_y = StandardScaler()
y_train_scaled = scaler_y.fit_transform(y_trainval.values.reshape(-1, 1)).ravel()
y_test_scaled = scaler_y.transform(y_test.values.reshape(-1, 1)).ravel()
# Fit the RandomizedSearchCV with pipeline
random_search.fit(X_trainval, y_train_scaled)
# Fetch best estimator from RandomizedSearchCV
best_model = random_search.best_estimator_
# Predict on test set using the best model
predictions_scaled = best_model.predict(X_test)
# Predict on test set
#predictions_scaled = random_search.predict(X_test)
# Inverse transform predictions to original scale
predictions_original = scaler_y.inverse_transform(predictions_scaled.reshape(-1, 1))
# Calculate metrics on scaled data
mse_scaled = mean_squared_error(y_test_scaled, predictions_scaled)
r2_scaled = r2_score(y_test_scaled, predictions_scaled)
expt_scaled = explained_variance_score(y_test_scaled, predictions_scaled)
# Calculate metrics on original scale
mse_original = mean_squared_error(y_test, predictions_original)
r2_original = r2_score(y_test, predictions_original)
exp_var_original = explained_variance_score(y_test, predictions_original)

# Print the results
print(f"Mean Squared Error on Test Set (scaled): {mse_scaled}, (original): {mse_original}")
print(f"R^2 Score on Test Set (scaled): {r2_scaled}, (original): {r2_original}")
print(f"Explained Variance on Test Set (scaled): {expt_scaled}, (original): {exp_var_original}")
'''


'''
############### Without Pipeline search  for RandomSearch #########
from sklearn.pipeline import Pipeline
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
#X_train = np.log1p(X_train)
#y_train = np.log1p(y_train)
#y_train = np.log1p(y_train)
#y_test = np.log1p(y_test)

scaler = StandardScaler()  # with 25
# scaler = RobustScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)
scaler_y = StandardScaler()
# scaler_y = RobustScaler()
y_train = scaler_y.fit_transform(y_train.values.reshape(-1, 1))
y_test = scaler_y.transform(y_test.values.reshape(-1, 1))
import numpy as np
from sklearn.model_selection import RandomizedSearchCV
import xgboost as xgb
xgb_dart_param_dist = {
    'n_estimators': [30, 40, 50, 60, 70, 80, 90, 100],
    'max_depth': np.arange(1,10),
    'min_child_weight': np.arange(1,10),
    'learning_rate': np.linspace(0.001, 0.1, 10),
    'subsample': [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    'gamma': np.linspace(0, 5, 20),
    'reg_alpha': [0.0001, 0.001, 0.01, 0.1, 1, 5, 10, 50, 100],
    'reg_lambda': [ 0.0001, 0.001, 0.01, 0.1, 1, 5, 10, 50, 100, 500],
    'booster': ['dart'],
    'sample_type': ['uniform', 'weighted'],
    'normalize_type': ['tree', 'forest'],
    'rate_drop': [0.1, 0.2, 0.3, 0.4, 0.5,0.6,0.7,0.8,0.9],
    'one_drop': [True, False],
    'skip_drop': [0.1, 0.2, 0.3, 0.4, 0.5,0.6,0.7,0.8,0.9],
    'eval_metric': ['rmse', 'mae', 'mape'],
    'objective': ['reg:squarederror']
}
# Define the XGBRegressor model
xgb_model = xgb.XGBRegressor()
# Define the RandomizedSearchCV
random_search = RandomizedSearchCV(
    xgb_model,
    param_distributions=xgb_dart_param_dist,
    n_iter=100,  # no. of Possible combinations
    scoring='neg_mean_squared_error',  #
    cv=10,  # Number of cross-validation folds
    verbose=1,
    n_jobs=-1,  # Use all CPU cores but also halt cpu
    random_state=42
)
# Assuming X_train and y_train are your data
random_search.fit(X_train, y_train)
print("Best Parameters:", random_search.best_params_)
print("Best Score:", -random_search.best_score_)  # Since we used negative MSE, negate it to get the actual MSE
'''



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

from sklearn.model_selection import train_test_split
X_trainval, X_test, y_trainval, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
random_search.fit(X_trainval, y_trainval)
best_model = random_search.best_estimator_
predictions = best_model.predict(X_test)
# Now evaluate the performance on the test set
from sklearn.metrics import mean_squared_error, r2_score

scaler = StandardScaler()  # with 25
# scaler = RobustScaler()
X_train = pd.DataFrame(scaler.fit_transform(X_trainval), columns=X_trainval.columns)
X_test = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)
scaler_y = StandardScaler()
# scaler_y = RobustScaler()
y_train = scaler_y.fit_transform(y_trainval.values.reshape(-1, 1)).ravel()
y_test = scaler_y.transform(y_test.values.reshape(-1, 1)).ravel()


y_pred_original = scaler_y.inverse_transform(predictions.reshape(-1,1))
y_test_original = scaler_y.inverse_transform(y_test.reshape(-1,1))
mse_original = mean_squared_error(y_test_original, y_pred_original)
rsquare_original = r2_score(y_test_original, y_pred_original)
exp_var_original = explained_variance_score(y_test_original, y_pred_original)


mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)
expt = explained_variance_score(y_test, predictions)
print(f"Mean Squared Error on Test Set: {mse}", "original  mse", mse_original)
print(f"R^2 Score on Test Set: {r2}", "rsquare original", rsquare_original, "exp_variance", expt, "exp variance", exp_var_original)


#### Baseline Model ######
train_mean = y_train.mean()
baseline_predictions = [train_mean] * len(y_test)
from sklearn.metrics import mean_squared_error
baseline_mse = mean_squared_error(y_test, baseline_predictions)
print(f"Baseline Model MSE: {baseline_mse}")
#mse = 4.4821281243360565  # This is the value you provided earlier.

print(f"XGBoost Model MSE: {mse}")
print(f"Baseline Model MSE: {baseline_mse}")



################################################################################
####################  Below part is for the model training itself ##############
################################################################################



#loo = LeaveOneOut()
# Set up KFold cross-validation
kf = KFold(n_splits=10, shuffle=True, random_state=42)
# Placeholder for results
all_best_params = []
all_best_scores = []
for train_index, test_index in kf.split(X):
    # Split the data
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y[train_index], y[test_index]
    X_train = np.log1p(X_train)
    y_train = np.log1p(y_train)
    #scaler = StandardScaler() # with 25
    #scaler = RobustScaler()
    #X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    #X_test = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)

    y_train = np.log1p(y_train)
    y_test = np.log1p(y_test)
    #scaler_y = StandardScaler()
    #scaler_y = RobustScaler()
    #y_train = scaler_y.fit_transform(y_train.values.reshape(-1, 1))
    #y_test = scaler_y.transform(y_test.values.reshape(-1, 1))
    #feature_transformer = PowerTransformer(method='yeo-johnson', standardize=True)
    #X_train_transformed = feature_transformer.fit_transform(X_train)
    #target_transformer = PowerTransformer(method='yeo-johnson', standardize=True)
    #y_train_transformed = target_transformer.fit_transform(y_train.reshape(-1, 1)).ravel()
    xgb_param_dist = {
        'n_estimators': [30, 40, 50, 60, 70, 80, 90, 100],
        'max_depth': np.arange(10),
        'min_child_weight': np.arange(10),
        'learning_rate': np.linspace(0.035, 0.5, 1000),
        'subsample': [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        'gamma': np.linspace(0, 1, 5),
        'reg_alpha': [0.0001, 0.001, 0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 1, 5, 10, 50, 100],
        'reg_lambda': [0.000001, 0.00001, 0.0001, 0.001, 0.01, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000, 10000], # helps in similarity score as denominator
        'booster': ['dart'],  # gbtree
        'eval_metric': ['rmse', 'mae', 'mape'],
        'objective': ['reg:squarederror']
    }
    model = XGBRegressor()
    grid_search = skopt.BayesSearchCV(model, xgb_param_dist, cv=5, n_iter=100, scoring='neg_mean_squared_error', random_state=42 ,return_train_score=True)
    #grid_search.fit(X_train_transformed, y_train_transformed)
    grid_search.fit(X_train, y_train)
    # Store the results
    all_best_params.append(grid_search.best_params_)
    print("best parameters  ", grid_search.best_params_)
    all_best_scores.append(grid_search.best_score_)
    best_xgb = grid_search.best_estimator_
    y_pred = best_xgb.predict(X_test)
    # Inverse-transform the predictions and actual y values
    #y_pred_original = target_transformer.inverse_transform(y_pred.reshape(-1, 1)).ravel()
    #y_test_original = target_transformer.inverse_transform(y_test.reshape(-1, 1)).ravel()
    y_pred_original = y_pred.reshape(-1,1).ravel()
    y_test_original = y_test.reshape(-1.1).ravel()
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
    y_train_pred = best_xgb.predict(X_train)
    y_train_pred_original = target_transformer.inverse_transform(y_train_pred.reshape(-1, 1)).ravel()
    y_train_original = target_transformer.inverse_transform(y_train.reshape(-1, 1)).ravel()
    rsquare_train_original = r2_score(y_train_original, y_train_pred_original)
    exaplained_train_original = explained_variance_score(y_train_original, y_train_pred_original)
    print(f"R Squared for Training set (Original Space): {rsquare_train_original}")
    print(f"Explained variance for Training set (Original Space): {exaplained_train_original}")

# Display the results
print(f"Best parameters per fold: {all_best_params}")
print(f"Best scores per fold: {all_best_scores}")


