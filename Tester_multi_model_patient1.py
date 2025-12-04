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
onecolumn = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/one_column_patient1.csv', sep ='\s+')
#data1 = pd.concat([onecolumn, feature_data_2, data_group2], axis='columns')

data1
group2 = pd.concat([data_group2, feature_data_2])
data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T2.txt',sep='\s+')
#data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_patient_T2.txtt',sep='\s+')
feature_data_3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T2_Metadata.txt',sep='\s+')
group4 = pd.concat([data_group3, feature_data_3], axis=0)
data1 = pd.concat([data_group3, feature_data_3], axis=1)
feature_data_2
#data1 = data_group2.join(feature_data_2, lsuffix='_data_group2', rsuffix='_feature_data_2')
#data1 = pd.concat([group1,group2])
#data1 = pd.concat([data_group2, feature_data_2], axis= 0)
#data1 = pd.concat([group1,group2])
constant = 0.000006
data1 = data1.fillna(constant)
data = data1.replace(0,constant)
#data = np.log(data1.replace(0,constant))

#data = group2.fillna(constant)
#print(data)
X = data.drop('BMI', axis=1)
features = X.columns   # ['feature_names']
print(features)
#y = data['Condition']
y = data['BMI']
#X_train, X_test, y_train, y_test= train_test_split(X,y,train_size=0.2,random_state=42)
scaler = StandardScaler()
#scaler = RobustScaler() #
#scaler = MinMaxScaler()
X_train_unscaled, X_test_unscaled, y_train, y_test= train_test_split(X,y,test_size=0.33,random_state=42)
#X_train_unscaled, X_test_unscaled, y_train, y_test= train_test_split(X,y,test_size=0.33,random_state=42)
#X_train, X_test, y_train, y_test= train_test_split(X,y,test_size=0.33,random_state=42)
#scaler = StandardScaler()

import seaborn as sns
features
list_to_plot = ['BMI','butyrate','Akkermansia', 'Alistipes', 'Anaerostipes', 'Bacteroides','Barnesiella', 'Bifidobacterium', 'Blautia', 'Collinsella', 'Dialister', 'propionate','acetate', 'serotonin', 'dopamine', 'kynurenine', 'hydroxytryptophan','GABA', 'tyramine']
list_to_plot = ['butyrate', 'propionate','acetate', 'serotonin', 'dopamine', 'kynurenine', 'hydroxytryptophan','GABA', 'tyramine']
plt=sns.pairplot(data[list_to_plot], height=2)
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/lots_scatter_plot_patientT2.pdf")
X_train =scaler.fit_transform(X_train_unscaled)
X_test = scaler.fit_transform(X_test_unscaled)

'''
X.Bacteroides
plt.figure(figsize=(10,12))
columns_to_plot = ["EDE-Q", "butyrate", "Ruminiclostridium", "Ruminococcus", 'Akkermansia', 'acetate', 'Bacteroides']
sns.pairplot(data[columns_to_plot])
plt.show()

from scipy.stats import boxcox
X += np.abs(X.min()) + 1e-5  # Adding a small constant to ensure positivity
# Applying Box-Cox transformation to each column
transformed_data = {}
lambdas = {}
for col in X.columns:
    transformed_data[col], lambdas[col] = boxcox(X[col])
transformed_X = pd.DataFrame(transformed_data)
print(lambdas)
'''

#### Model Instances
rf_model = RandomForestRegressor(n_estimators=50, random_state=42)
gb_model = GradientBoostingRegressor(n_estimators=50, learning_rate=0.01, max_depth=3, random_state=42)
adaboost_model = AdaBoostRegressor(n_estimators=50, learning_rate=0.01, random_state=42)
xgb_model = xgb.XGBRegressor(n_estimators=50, learning_rate=0.01, max_depth=3, random_state=42)
##########################################################################################
#######                         Hyperparameter Search               ###############
##########################################################################################
              #######       First Model
# Define a k-fold cross validator
kf = KFold(n_splits=5, shuffle=True, random_state=42)
rf_param_dist = {
    'n_estimators': np.arange(10, 201),
    'max_depth': np.arange(1, 21),
    'min_samples_split': np.arange(2, 6),
    'min_samples_leaf': np.arange(1,4),
    "max_features" : np.arange(1,21),
    'bootstrap':[True, False],
    'warm_start': [True, False],
    'ccp_alpha': np.linspace(0, 2, 20)
}
rf_search = skopt.BayesSearchCV(rf_model, rf_param_dist, n_iter=10, cv=kf, scoring='neg_mean_squared_error', verbose=3, error_score='raise')
rf_search.fit(X_train, y_train)
best_rf_params = rf_search.best_params_
best_rf_params['min_samples_split'] = max(2,best_rf_params['min_samples_split'])
            #######      Second Model      ########
# Define hyperparameter distributions for each model
gb_param_dist = {
    'n_estimators': np.arange(10, 201),
    'max_depth': np.arange(1, 21),
    'min_samples_split': np.arange(2, 6),  # [2, 3, 4, 5]
    'min_samples_leaf': np.arange(1, 4),  # [1, 2, 3]
    'learning_rate': np.logspace(-4, 0, 10),
    'subsample': np.linspace(0.5, 1.0, 6),
    'loss': ['quantile', 'absolute_error', 'huber', 'squared_error']
}
gb_search = skopt.BayesSearchCV(gb_model, gb_param_dist, n_iter=10, cv=kf, scoring='neg_mean_squared_error', verbose=3)

gb_search.fit(X_train, y_train)
best_gb_params = gb_search.best_params_
            #######    Third Model Ada boost regressor    ####
adaboost_param_dist = {
    'n_estimators': np.arange(10, 201),
    'learning_rate': np.logspace(-4, 0, 10),
    'loss': ['linear', 'square', 'exponential']
}
adaboost_search = skopt.BayesSearchCV(adaboost_model, adaboost_param_dist, n_iter=10, cv=kf, scoring='neg_mean_squared_error', verbose=3)
adaboost_search.fit(X_train, y_train)
best_adaboost_params = adaboost_search.best_params_
                ##### Fourth Model  ####
xgb_param_dist = {
    'n_estimators': np.arange(10, 201),
    'max_depth': np.arange(1, 21),
    'min_child_weight': np.arange(1, 6),
    'learning_rate': np.logspace(-4, 0, 10),
    'subsample': np.linspace(0.5, 1.0, 6),
    'gamma': np.linspace(0, 0.3, 4),
    'reg_alpha': np.logspace(-4, 0, 10),
    'reg_lambda': np.logspace(-4, 0, 10),
    'scale_pos_weight': np.arange(1, 11),
    'booster': ['gbtree'],
    'eval_metric': ['rmse', 'mae', 'logloss', 'auc'],
    'objective': ['reg:squarederror', 'reg:squaredlogerror']
}
xgb_search = skopt.BayesSearchCV(xgb_model, xgb_param_dist, n_iter=10,cv=kf, scoring='neg_mean_squared_error',verbose=3)
# Fit the search to your data (including X_val and y_val)
xgb_search.fit(X_train, y_train)
best_xgb_params = xgb_search.best_params_
best_rf_model= RandomForestRegressor(**best_rf_params, random_state=42)
best_gb_model = GradientBoostingRegressor(**best_gb_params, random_state=42)
best_xgb_model = XGBRegressor(**best_xgb_params, random_state = 42)
best_adaboost_model = AdaBoostRegressor(**best_adaboost_params, random_state=42)
##############################   Prediction Error  ########## ########################################
# Train the models on the training data
best_rf_model.fit(X_train,y_train)
best_gb_model.fit(X_train, y_train)
best_adaboost_model.fit(X_train, y_train)
best_xgb_model.fit(X_train, y_train)
voting_model =VotingRegressor(estimators=[('rf', best_rf_model), ('gb',best_gb_model),('adaboost', best_adaboost_model), ('xgb', best_xgb_model)])
voting_model.fit(X_train, y_train)
model=best_xgb_model.fit(X_train, y_train)
# Make predictions on the testing data
y_pred_rf = best_rf_model.predict(X_test)
y_pred_gb = best_gb_model.predict(X_test)
y_pred_adaboost = best_adaboost_model.predict(X_test)
y_pred_xgb = best_xgb_model.predict(X_test)
y_pred_voting = voting_model.predict(X_test)
# Evaluate the models
mae_rf = mean_absolute_error(y_test, y_pred_rf)
mse_rf = mean_squared_error(y_test, y_pred_rf)
msloge_rf = mean_squared_log_error(y_test,y_pred_rf)
rmse_rf = np.sqrt(mse_rf)
r2_rf = r2_score(y_test, y_pred_rf)
explained_variance_rf = explained_variance_score(y_test, y_pred_rf)
# Evaluate the models
mae_gb = mean_absolute_error(y_test, y_pred_gb)
mse_gb = mean_squared_error(y_test, y_pred_gb)
#msloge_gb = mean_squared_log_error(y_test, y_pred_gb)
rmse_gb = np.sqrt(mse_gb)
r2_gb = r2_score(y_test, y_pred_gb)
explained_variance_gb = explained_variance_score(y_test, y_pred_gb)

mae_adaboost = mean_absolute_error(y_test, y_pred_adaboost)
mse_adaboost = mean_squared_error(y_test, y_pred_adaboost)
#msloge_ababoost = mean_squared_log_error(y_test, y_pred_adaboost)
rmse_adaboost = np.sqrt(mse_adaboost)
r2_adaboost = r2_score(y_test, y_pred_adaboost)
explained_variance_adaboost = explained_variance_score(y_test, y_pred_adaboost)
mae_xgb = mean_absolute_error(y_test, y_pred_xgb)
mse_xgb = mean_squared_error(y_test, y_pred_xgb)
#msloge_xgb = mean_squared_log_error(y_test, y_pred_xgb)
rmse_xgb = np.sqrt(mse_xgb)
r2_xgb = r2_score(y_test, y_pred_xgb)
explained_variance_xgb = explained_variance_score(y_test, y_pred_xgb)
mae_voting = mean_absolute_error(y_test, y_pred_voting)
mse_voting = mean_squared_error(y_test, y_pred_voting)
#msloge_voting = mean_squared_log_error(y_test, y_pred_voting)
rmse_voting = np.sqrt(mse_voting)
r2_voting = r2_score(y_test, y_pred_voting)
explained_variance_voting = explained_variance_score(y_test, y_pred_voting)
# Create lists of metrics for each model
model_names = ['Random Forest', 'Gradient Boosting', 'AdaBoost', 'XGBoost' ,'Voting']
mae_scores = [mae_rf, mae_gb, mae_adaboost,mae_xgb , mae_voting]
rmse_scores = [rmse_rf, rmse_gb, rmse_adaboost, rmse_xgb ,rmse_voting]

r2_scores = [r2_rf, r2_gb, r2_adaboost, r2_xgb , r2_voting]
explained_variance_scores = [explained_variance_rf, explained_variance_gb, explained_variance_adaboost, explained_variance_xgb, explained_variance_voting]
# Plot the metrics for comparison
x = np.arange(len(model_names))  # the label locations
width = 0.2  # the width of the bars
fig, ax = plt.subplots(figsize=(12, 10))
rects1 = ax.bar(x - width, mae_scores, width, label='MAE', color ='blue')
#rects2 = ax.bar(x, msloge_scores, width, label='MSlogE', color='golden')
rects2 = ax.bar(x, rmse_scores, width, label='RMSE', color='orange')
#rects2 = ax.bar(x, mse_scores, width, label='MSE', color='orange')
rects3 = ax.bar(x + width, r2_scores, width, label='R-squared',color='red')
rects4 = ax.bar(x + 2 * width, explained_variance_scores, width, label='Explained Variance',color='green')

# Add some text for labels, title and custom x-axis tick labels, etc.
ax.set_ylabel('Scores',fontsize=20)
ax.set_title('Metrics Comparison by Model', fontsize = 25)
ax.set_xticks(x + width)
ax.set_xticklabels(model_names)
ax.legend()
# Add values on top of bars
def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        ax.annotate('%.2f' % height,
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom')

autolabel(rects1)
autolabel(rects2)
autolabel(rects3)
autolabel(rects4)
fig.tight_layout()
plt.show()


############################
##################################




import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from scipy.special import inv_boxcox

# 1. Generate synthetic dataset (non-normal)
X, y = make_regression(n_samples=1000, noise=0.1, random_state=42)
y = np.exp(y / 200)  # Making y non-normally distributed

# Visualize original y distribution
plt.hist(y, bins=30, alpha=0.7, label="Original y")
plt.title("Original y Distribution")
plt.legend()
plt.show()
# 2. Box-Cox transformation
y_transformed, lambda_val = stats.boxcox(y)
print(f"Optimal lambda value: {lambda_val}")
# Visualize transformed y distribution
plt.hist(y_transformed, bins=30, alpha=0.7, label="Transformed y")
plt.title("Transformed y Distribution")
plt.legend()
plt.show()
# 3. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y_transformed, test_size=0.2, random_state=42)
# 4. Train RandomForestRegressor on transformed data
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
# Predict on test data
y_pred = model.predict(X_test)
y_pred_orig = inv_boxcox(y_pred, lambda_val)
# 5. Evaluate model performance
mae = mean_absolute_error(y_test, y_pred_orig)
print(f"Mean Absolute Error on Test Data: {mae}")
print(f'explained_variance with transform', explained_variance_score(y_test, y_pred_orig))
print(f'explained_variance with transform', explained_variance_score(y_test, y_pred))
print(f'rsquare with transform', r2_score(y_test, y_pred))

'''
import numpy as np
from scipy import stats
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from scipy.special import inv_boxcox

# 1. Generate and Split the Data
X, y = make_regression(n_samples=1000, noise=0.1, random_state=42)
y = np.exp(y / 200)  # Making y non-normally distributed
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# 2. Determine Transformation Parameters on Training Data
y_train_transformed, lambda_val = stats.boxcox(y_train)
# 3. Apply Transformation to Both Training and Test Data
# For the test set, we use the lambda_val from the training set.
y_test_transformed = stats.boxcox(y_test, lmbda=lambda_val)
# 4. Train the Model on Transformed Training Data
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train_transformed)
# 5. Evaluate the Model on Transformed Test Data
y_pred_transformed = model.predict(X_test)
mae = mean_absolute_error(y_test_transformed, y_pred_transformed)
r2 = r2_score(y_test_transformed, y_pred_transformed)
print(f"Mean Absolute Error: {mae}")
print(f"R-squared: {r2}")
# 6. Inverse Transform Predictions, if necessary
y_pred_orig = inv_boxcox(y_pred_transformed, lambda_val)
mae_orig = mean_absolute_error(y_test, y_pred_orig)
r2_orig = r2_score(y_test, y_pred_orig)

print(f"Mean Absolute Error (original scale): {mae_orig}")
print(f"R-squared (original scale): {r2_orig}")
'''