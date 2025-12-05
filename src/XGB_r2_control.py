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
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score, roc_curve, confusion_matrix, explained_variance_score, make_scorer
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


X_train, X_test, y_train_unscaled, y_test_unscaled = train_test_split(X,y, test_size=15,random_state=42)

### If you add pipeline scaler it does handle scaling of X test and X train if you have added scaler in the pipeline

scaler_y = StandardScaler()
# scaler_y = RobustScaler()
y_train = scaler_y.fit_transform(y_train_unscaled.values.reshape(-1, 1)).ravel()
y_test = scaler_y.transform(y_test_unscaled.values.reshape(-1, 1)).ravel()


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

scoring = {
    'r2': make_scorer(r2_score),
    'explained_variance': make_scorer(explained_variance_score)
}
random_search = RandomizedSearchCV(
    pipeline,
    param_distributions={
        'xgb__' + key: value for key, value in xgb_dart_param_dist.items()
    },
    n_iter=100000,
    scoring=scoring,
    refit='r2',  # This means after searching, RandomizedSearchCV will refit the best model using the 'r2' metric
    cv=10,
    verbose=1,
    n_jobs=-1,
    random_state=42
)
# Fit the model
random_search.fit(X_train, y_train)
# Print the results
print("Best Parameters:", random_search.best_params_)
print("Best R2 Score (Training):", random_search.best_score_)
print("Best Explained Variance (Training):", random_search.cv_results_['mean_test_explained_variance'][random_search.best_index_])
# Evaluate on the test set
best_model = random_search.best_estimator_
predictions_train = best_model.predict(X_train)
predictions_test = best_model.predict(X_test)
r2_value_test_scaled = r2_score(y_test, predictions_test)
explained_variance_val_test_scaled = explained_variance_score(y_test, predictions_test)
print("R2 Score (Test):", r2_value_test_scaled)
print("Explained Variance (Test):", explained_variance_val_test_scaled)


############################################################################
##############                                       ########################
############################################################################

#Correct way of validating it
from sklearn.model_selection import train_test_split
X_trainval, X_test, y_trainval, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()  # with 25
# scaler = RobustScaler()
X_train = pd.DataFrame(scaler.fit_transform(X_trainval), columns=X_trainval.columns)
X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)
best_model = random_search.best_estimator_

predictions_original = scaler_y.inverse_transform(predictions_test.reshape(-1, 1))
# Calculate metrics on scaled data
mse_scaled = mean_squared_error(y_test, predictions_test)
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

