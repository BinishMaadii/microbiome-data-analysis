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
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score, roc_curve, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
import seaborn as sns
import os
import  skopt
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, explained_variance_score
from xgboost import XGBRegressor
import xgboost as xgb
from yellowbrick.regressor import cooks_distance, CooksDistance

########################################################################################
########################################################################################

output_directory = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training'
data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')
feature_data_1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
group1 = pd.concat([data_group1, feature_data_1])

data_group2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T1.txt',sep='\s+')
feature_data_2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')
#data_group2.insert(0,"Condition",1)
group2 = pd.concat([data_group2, feature_data_2])

data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T2.txt',sep='\s+')
feature_data_3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T2_Metadata.txt',sep='\s+')
#data_group3.insert(0,"Condition",2)
#feature_data_1.insert(0,"Condition",0)
#feature_data_2.insert(0,"Condition",1)
#feature_data_3.insert(0,"Condition",2)

#data1 = pd.concat([data_group1,data_group2])
data1 = pd.concat([group1,group2])
#print(data1)
constant = 1e-10
data = data1.fillna(constant)
print(data)
#X = data.drop('Condition', axis=1)
X = data.drop('BMI', axis=1)
print(X)
#print(X.shape)
features = X.columns   # ['feature_names']
print(features)
#y = data['Condition']
y = data['BMI']
print(y.shape)

scaler = StandardScaler()
print (X)
X = scaler.fit_transform(X)
print(X)



X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3,random_state=42)
#print(y_train.shape, "y_train", y_test.shape,'y_test')



#### Cooks Distance ####

visualzer = cooks_distance(X_train,y_train) # it already had threshold = (4/len(X_train))+1
#visualzer.fit(X,y)
visualzer.show()

#X_train_scaled = scaler.fit_transform(X_train)
#X_test_scaled = scaler.fit_transform(X_test)

#y_train_scaled = scaler.fit_transform(y_train)



                ############ Test  baaging and Boosting ##############

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Create various regression models
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
ada_model = AdaBoostRegressor(base_estimator=RandomForestRegressor(n_estimators=100, random_state=42),
                              n_estimators=50, random_state=42)
bagging_model = BaggingRegressor(base_estimator=RandomForestRegressor(n_estimators=100, random_state=42),
                                 n_estimators=50, random_state=42)
gb_model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.001, max_depth=3, random_state=42)
xgb_model = XGBRegressor(n_estimators=100, learning_rate=0.001, importance_type='gain', max_depth=3, random_state=42)

# Fit the models on the training data
rf_model.fit(X_train, y_train)
ada_model.fit(X_train, y_train)
bagging_model.fit(X_train, y_train)
gb_model.fit(X_train, y_train)
xgb_model.fit(X_train, y_train)

# Make predictions on the test data
y_pred_rf = rf_model.predict(X_test)
y_pred_ada = ada_model.predict(X_test)
y_pred_bagging = bagging_model.predict(X_test)
y_pred_gb = gb_model.predict(X_test)
y_pred_xgb = xgb_model.predict(X_test)

# Evaluate the models
mse_rf = mean_squared_error(y_test, y_pred_rf)
r2_rf = r2_score(y_test, y_pred_rf)

mse_ada = mean_squared_error(y_test, y_pred_ada)
r2_ada = r2_score(y_test, y_pred_ada)

mse_bagging = mean_squared_error(y_test, y_pred_bagging)
r2_bagging = r2_score(y_test, y_pred_bagging)

mse_gb = mean_squared_error(y_test, y_pred_gb)
r2_gb = r2_score(y_test, y_pred_gb)

mse_xgb = mean_squared_error(y_test, y_pred_xgb)
r2_xgb = r2_score(y_test, y_pred_xgb)

# Define model names and corresponding evaluation metrics
model_names = ['Random Forest', 'AdaBoost', 'Bagging', 'Gradient Boosting', 'XGBoost']
mae_scores = [mse_rf, mse_ada, mse_bagging, mse_gb, mse_xgb]
rmse_scores = [r2_rf, r2_ada, r2_bagging, r2_gb, r2_xgb]
# Create subplots for MAE and RMSE
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10))
# Plot MAE scores
ax1.bar(model_names, mae_scores, color='skyblue')
ax1.set_ylabel('Mean Squared Error (MSE)')
ax1.set_title('Mean Squared Error (MSE) Comparison by Model')
# Plot RMSE scores
ax2.bar(model_names, rmse_scores, color='lightcoral')
ax2.set_ylabel('R-squared (R2)')
ax2.set_title('R-squared (R2) Comparison by Model')
plt.tight_layout()
plt.show()

################################################################################
##############################################################################


'''
# Create individual models
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
gb_model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
adaboost_model = AdaBoostClassifier(n_estimators=100, learning_rate=0.1, random_state=42)
# Create a Voting Classifier combining all models
voting_model = VotingClassifier(estimators=[('rf', rf_model), ('gb', gb_model), ('adaboost', adaboost_model)], voting='hard')
'''

###############################################################
############################################################
###############################################################

# Create individual models
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
gb_model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
adaboost_model = AdaBoostRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
# Create an XGBoost Regressor model
xgb_model = xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)

##########################################################################################
#######                         Hyperparameter Search               ###############
##########################################################################################
              #######       First Model
# Define hyperparameter distributions for each model
rf_param_dist = {
    'n_estimators': (50, 200),
    'max_depth': (1, 20),
    'min_samples_split': (2, 10),
    'min_samples_leaf': (2,10),
    "max_features" :(1,20),
    'bootstrap':[True, False],
    'warm_start': [True, False],
    'ccp_alpha': (0, 2)
}
# Initialize BayesSearchCV for the Random Forest model
rf_search = skopt.BayesSearchCV(rf_model, rf_param_dist, n_iter=10, cv=5, scoring='neg_mean_squared_error', verbose=3)
# Fit the Bayesian search model on the training data
rf_search.fit(X_train_scaled, y_train)
# Get the best hyperparameters for the Random Forest model
#best_rf_params = rf_search.best_params_
#best_rf_params = rf_search.best_estimator_.estimators_[0]
best_rf_params = rf_search.best_estimator_
#best_rf_params=rf_search.best_estimator_.estimators_[1]
print("Best Random Forest Params:", best_rf_params)
best_rf_n_estimators = best_rf_params.n_estimators
best_rf_max_depth = best_rf_params.max_depth
best_rf_min_samples_split = best_rf_params.min_samples_leaf
best_rf_max_features = best_rf_params.max_features
best_rf_boostrap = best_rf_params.bootstrap
best_rf_warm_start = best_rf_params.warm_start
best_rf_ccp_alpha = best_rf_params.ccp_alpha
            #######      Second Model      ########
# Define hyperparameter distributions for each model
gb_param_dist = {
    'n_estimators': (50, 200),
    'max_depth': (1, 20),
    'min_samples_split': (2, 10),
    'learning_rate': (0.0001, 0.001, 0.1, 1, 1.2, 1.3, 1.4, 1.5),
    'min_samples_leaf': (1, 10),
    'subsample': (0.5, 1.0),
    'loss': ['absolute_error', 'squared_error', 'huber', 'quantile']
}
# Initialize BayesSearchCV for the Random Forest model
gb_search = skopt.BayesSearchCV(gb_model, gb_param_dist, n_iter=10, cv=5, scoring='neg_mean_squared_error', verbose=3)
print (gb_search)
# Fit the Bayesian search model on the training data
gb_search.fit(X_train_scaled, y_train)
# Get the best hyperparameters for the Random Forest model
#best_gb_params = gb_search.best_params_
best_gb_params = gb_search.best_estimator_
print("Best Random Forest Params:", best_gb_params)
best_gb_n_estimators = best_gb_params.n_estimators
best_gb_max_depth = best_gb_params.max_depth
best_gb_min_samples_split = best_gb_params.min_samples_split
best_gb_min_leaf  = best_gb_params.min_samples_leaf
best_gb_learning_rate = best_gb_params.learning_rate
best_gb_subsample = best_gb_params.subsample
best_gb_loss = best_gb_params.loss



            #######    Third Model Ada boost regressor    ####
adaboost_param_dist = {
    'n_estimators': (30, 200),
    'learning_rate': (0.0001, 0.001, 0.1, 1, 1.2, 1.3, 1.4, 1.5),
    'loss': ['exponential', 'square', 'linear']
}
# Initialize BayesSearchCV for the Random Forest model
adaboost_search = skopt.BayesSearchCV(adaboost_model, adaboost_param_dist, n_iter=10, cv=5, scoring='neg_mean_squared_error', verbose=3)
print (adaboost_search)
# Fit the Bayesian search model on the training data
adaboost_search.fit(X_train_scaled, y_train)
# Get the best hyperparameters for the Random Forest model
#best_adaboost_params = adaboost_search.best_params_
best_adaboost_params= adaboost_search.best_estimator_
print("Best Random Forest Params:", best_adaboost_params)
best_adaboost_n_estimators = best_adaboost_params.n_estimators
best_adaboost_loss = best_adaboost_params.loss
best_adaboost_learning_rate = best_adaboost_params.learning_rate

                ##### Fourth Model  ####

# Define the parameter search space for XGBoost
xgb_param_dist = {
    'n_estimators': (50, 200),
    'max_depth': (1, 20),
    'min_child_weight': (1, 10),
    'learning_rate': (0.0001, 0.001, 0.1, 1, 1.2, 1.3, 1.4, 1.5),
    'subsample': (0.5, 1.0),
    'gamma': (0, 1.0),
    'reg_alpha': (0, 1.0),
    'reg_lambda': (0, 1.0),
}
# Initialize BayesSearchCV for the XGBoost model
xgb_search = skopt.BayesSearchCV(xgb_model, xgb_param_dist, n_iter=10,cv=5, scoring='neg_mean_squared_error',verbose=3)
# Fit the Bayesian search model on the training data
xgb_search.fit(X_train_scaled, y_train)
# Get the best hyperparameters for the XGBoost model
best_xgb_params = xgb_search.best_estimator_

best_xgb_n_estimators = best_xgb_params.n_estimators
best_xgb_max_depth = best_xgb_params.max_depth
best_xgb_min_child_weight = best_xgb_params.min_child_weight
best_xgb_learning_rate = best_xgb_params.learning_rate
best_xgb_subsample = best_xgb_params.subsample
best_xgb_gamma = best_xgb_params.gamma
best_xgb_reg_alpha = best_xgb_params.reg_alpha
best_xgb_reg_lambda = best_xgb_params.reg_lambda
print("Best XGBoost Params:", best_xgb_params)
##########################################################################################
##########################################################################################
# Create a Voting Classifier combining all best models after parameter search
# Ensure that the best models are regressors
if not isinstance(best_rf_params, RandomForestRegressor):
    raise ValueError("best_rf should be a regressor")
if not isinstance(best_gb_params, GradientBoostingRegressor):
    raise ValueError("best_gb should be a regressor")
if not isinstance(best_adaboost_params, AdaBoostRegressor):
    raise ValueError("best_adaboost should be a regressor")
if not isinstance(best_xgb_params, XGBRegressor):
    raise ValueError("best_xgb should be a regressor")

voting_model =VotingRegressor(estimators=[('rf', best_rf_params), ('gb',best_gb_params),('adaboost', best_adaboost_params), ('xgb', best_xgb_params)])

##### improved models

rf_model = RandomForestRegressor(n_estimators=best_rf_n_estimators, max_depth=best_rf_max_depth, min_samples_split=best_rf_min_samples_split, max_features=best_rf_max_features,bootstrap= best_rf_boostrap,warm_start=best_rf_warm_start, ccp_alpha=best_rf_ccp_alpha,random_state=42)
gb_model = GradientBoostingRegressor(n_estimators=best_gb_n_estimators, learning_rate=best_gb_learning_rate, max_depth=best_gb_max_depth, min_samples_split=best_rf_min_samples_split, min_samples_leaf= best_gb_min_leaf,subsample=best_gb_subsample, loss=best_gb_loss, random_state=42)
adaboost_model = AdaBoostRegressor(n_estimators=best_adaboost_n_estimators, learning_rate=best_adaboost_learning_rate, loss=best_adaboost_loss, random_state=42)
xgb_model = XGBRegressor(n_estimators=best_xgb_n_estimators, max_depth = best_xgb_max_depth, min_child_weight=best_xgb_min_child_weight,learning_rate=best_xgb_learning_rate, subsample = best_xgb_subsample, reg_alpha=best_xgb_reg_alpha, reg_lambda= best_xgb_reg_lambda, random_state=42 )



##########################################################################################
##########################################################################################
#voting_model = VotingRegressor(estimators=[('rf',rf_model) , ('gb', gb_model), ('adaboost', adaboost_model)])
voting_model = VotingRegressor(estimators=[('rf',rf_model) , ('gb', gb_model), ('adaboost', adaboost_model), ('xgb', xgb_model)])


######## Feature Selection  TO DO #######


from sklearn.feature_selection import RFE
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor
import xgboost as xgb

# Create individual models
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
gb_model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
adaboost_model = AdaBoostRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
xgb_model = xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)

# Define a list of models for iteration
models = [rf_model, gb_model, adaboost_model, xgb_model]

# Initialize an empty dictionary to store selected features for each model
selected_features_dict = {}

# Perform RFE feature selection for each model
for model in models:
    rfe = RFE(model, n_features_to_select=5)
    rfe.fit(X, y)
    selected_features = X.columns[rfe.support_]
    selected_features_dict[type(model).__name__] = selected_features

# Print the selected features for each model
for model_name, features in selected_features_dict.items():
    print(f"Selected features for {model_name}:")
    print(features)
print(selected_features_dict)


   #######   Cross Validation for selected features  ####

from sklearn.model_selection import cross_val_score, KFold
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error

# Create individual models
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
gb_model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
adaboost_model = AdaBoostRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
xgb_model = xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)

# Create a list of models and model names
models = [rf_model, gb_model, adaboost_model, xgb_model]
#model_names = ['Random Forest', 'Gradient Boosting', 'AdaBoost', 'XGBoost']
model_names = ['RandomForestRegressor', 'GradientBoostingRegressor', 'AdaBoostRegressor', 'XGBRegressor']
# Initialize lists to store cross-validation scores for each model
cross_val_scores = []

# Perform k-fold cross-validation for each model with selected features
kf = KFold(n_splits=5, shuffle=True, random_state=42)

# Iterate through models
for model, model_name in zip(models, model_names):
    # Extract selected features for the current model
    selected_features = selected_features_dict.get(model_name, [])  # Replace [] with your default features if needed
    # Use the selected features for cross-validation
    X_selected = X[selected_features]  # Assuming X is your original feature matrix
    scores = cross_val_score(model, X_selected, y, cv=kf, scoring='neg_mean_squared_error')
    mse_scores = -scores
    cross_val_scores.append(mse_scores)

# Create a line plot to visualize cross-validation results with selected features
plt.figure(figsize=(12, 6))
for i, scores in enumerate(cross_val_scores):
    plt.plot(scores, label=model_names[i])

plt.title('Cross-Validation Results for Regression Models with Selected Features')
plt.xlabel('Fold')
plt.ylabel('Mean Squared Error')
plt.legend()
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/multiple_models_cross_Validation_scores_for_all_models_before_hyper_parameters_after_feature_selection.pdf")
#plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/multiple_models_cross_Validation_scores_for_all_models_after_hyper_parameters.pdf")


############### Cross Validation DONE without selected features ################

models = [rf_model, gb_model, adaboost_model, xgb_model]
model_names = ['Random Forest', 'Gradient Boosting', 'AdaBoost', 'XGBoost']

# Initialize lists to store cross-validation scores for each model
cross_val_scores = []

# Perform k-fold cross-validation for each model
kf = KFold(n_splits=5, shuffle=True, random_state=42)

for model in models:
    scores = cross_val_score(model, X_train_scaled, y_train, cv=kf, scoring='neg_mean_squared_error')
    mse_scores = -scores
    cross_val_scores.append(mse_scores)
# Create a line plot to visualize cross-validation results
plt.figure(figsize=(12, 6))
for i, scores in enumerate(cross_val_scores):
    plt.plot(scores, label=model_names[i])
plt.title('Cross-Validation Results for Regression Models')
plt.xlabel('Fold')
plt.ylabel('Mean Squared Error')
plt.legend()
plt.show()

#plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/multiple_models_cross_Validation_scores_for_all_models_before_hyper_parameters.pdf")
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/multiple_models_cross_Validation_scores_for_all_models_after_hyper_parameters.pdf")



#####   Problematic ########

'''
for model in models:
    scores = cross_val_score(model, X, y, cv=kf, scoring='neg_mean_squared_error')
    mse_scores = -scores
    cross_val_scores.append(mse_scores)

# Calculate mean and standard deviation of cross-validation scores
mean_scores = np.mean(cross_val_scores, axis=0)
std_scores = np.std(cross_val_scores, axis=0)

# Create a line plot with error bars to visualize cross-validation results
plt.figure(figsize=(12, 6))
for i, (scores, model_name) in enumerate(zip(cross_val_scores, model_names)):
    plt.errorbar(range(1, 6), np.mean(scores, axis=0), yerr=np.std(scores, axis=0), label=model_name)

plt.title('Cross-Validation Results for Regression Models')
plt.xlabel('Fold')
plt.ylabel('Mean Squared Error')
plt.xticks(range(1, 6))
plt.legend()
plt.show()
'''




'''
# Create a box plot to visualize cross-validation results
plt.figure(figsize=(12, 6))
plt.boxplot(cross_val_scores, labels=model_names)
plt.title('Cross-Validation Results for Regression Models')
plt.xlabel('Model')
plt.ylabel('Mean Squared Error')
plt.xticks(rotation=45)
'''

################################################



####################################### not included #########################################
##### Testing purpose to calculate roc curve scores
y_prob = lasso_model.predict_proba(X_test_scaled)[:, 1]  # Probabilities for ROC curve
# Evaluate the model
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)
################################################################################


##############################   Included   ########## ########################################

# Train the models on the training data
rf_model.fit(X_train_scaled, y_train)
gb_model.fit(X_train_scaled, y_train)
adaboost_model.fit(X_train_scaled, y_train)
# Train the model on the training data
xgb_model.fit(X_train_scaled, y_train)
voting_model.fit(X_train_scaled, y_train)

# Make predictions on the testing data
y_pred_rf = rf_model.predict(X_test_scaled)
y_pred_gb = gb_model.predict(X_test_scaled)
y_pred_adaboost = adaboost_model.predict(X_test_scaled)
y_pred_xgb = xgb_model.predict(X_test_scaled)
y_pred_voting = voting_model.predict(X_test_scaled)

# Evaluate the models
mae_rf = mean_absolute_error(y_test, y_pred_rf)
mse_rf = mean_squared_error(y_test, y_pred_rf)
rmse_rf = np.sqrt(mse_rf)
r2_rf = r2_score(y_test, y_pred_rf)
explained_variance_rf = explained_variance_score(y_test, y_pred_rf)

print("Random Forest Mean Absolute Error:", mae_rf)
print("Random Forest Mean Squared Error:", mse_rf)
print("Random Forest Root Mean Squared Error:", rmse_rf)
print("Random Forest R-squared:", r2_rf)
print("Random Forest Explained Variance Score:", explained_variance_rf)

# Evaluate the models
mae_gb = mean_absolute_error(y_test, y_pred_gb)
mse_gb = mean_squared_error(y_test, y_pred_gb)
rmse_gb = np.sqrt(mse_gb)
r2_gb = r2_score(y_test, y_pred_gb)
explained_variance_gb = explained_variance_score(y_test, y_pred_gb)

mae_adaboost = mean_absolute_error(y_test, y_pred_adaboost)
mse_adaboost = mean_squared_error(y_test, y_pred_adaboost)
rmse_adaboost = np.sqrt(mse_adaboost)
r2_adaboost = r2_score(y_test, y_pred_adaboost)
explained_variance_adaboost = explained_variance_score(y_test, y_pred_adaboost)


mae_xgb = mean_absolute_error(y_test, y_pred_xgb)
mse_xgb = mean_squared_error(y_test, y_pred_xgb)
rmse_xgb = np.sqrt(mse_xgb)
r2_xgb = r2_score(y_test, y_pred_xgb)
explained_variance_xgb = explained_variance_score(y_test, y_pred_xgb)


mae_voting = mean_absolute_error(y_test, y_pred_voting)
mse_voting = mean_squared_error(y_test, y_pred_voting)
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

fig, ax = plt.subplots(figsize=(10, 6))

rects1 = ax.bar(x - width, mae_scores, width, label='MAE')
rects2 = ax.bar(x, rmse_scores, width, label='RMSE')
rects3 = ax.bar(x + width, r2_scores, width, label='R-squared')
rects4 = ax.bar(x + 2 * width, explained_variance_scores, width, label='Explained Variance')

# Add some text for labels, title and custom x-axis tick labels, etc.
ax.set_ylabel('Scores')
ax.set_title('Metrics Comparison by Model')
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
#plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/multiple_models_for_all_models_before_hyper_parameters.pdf")
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/multiple_models_for_all_models_after_hyper_parameters_BMI_predictor.pdf")


                                                                ### After Feature Selection ##


'''
# Create a list of models and model names
#models = [rf_model, gb_model, adaboost_model, xgb_model, voting_model]
models = [rf_model, gb_model, adaboost_model, xgb_model]
#model_names = ['Random Forest', 'Gradient Boosting', 'AdaBoost', 'XGBoost', 'Voting']

model_names = ['RandomForestRegressor', 'GradientBoostingRegressor', 'AdaBoostRegressor', 'XGBRegressor']

# Initialize lists to store metrics for each model
mae_scores = []
rmse_scores = []
r2_scores = []
explained_variance_scores = []

# Iterate through models
for model, model_name in zip(models, model_names):
    # Extract selected features for the current model
    selected_features = selected_features_dict.get(model_name, [])  # Replace [] with your default features if needed

    # Use the selected features for training
    X_train_selected = X_train_scaled[selected_features]  # Assuming X_train_scaled is your original feature matrix
    model.fit(X_train_selected, y_train)

    # Use the selected features for prediction
    X_test_selected = X_test_scaled[selected_features]  # Assuming X_test_scaled is your test feature matrix
    y_pred = model.predict(X_test_selected)

    # Calculate evaluation metrics
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    explained_variance = explained_variance_score(y_test, y_pred)

    # Append metrics to respective lists
    mae_scores.append(mae)
    rmse_scores.append(rmse)
    r2_scores.append(r2)
    explained_variance_scores.append(explained_variance)
'''


# Define the feature lists for each model
feature_lists = {
    'RandomForestRegressor': ['Anaerostipes', 'Bifidobacterium', 'Lachnoclostridium', 'Oscillibacter', 'Ruminiclostridium'],
    'GradientBoostingRegressor': ['Anaerostipes', 'Bifidobacterium', 'Blautia', 'Oscillibacter', 'Ruminiclostridium'],
    'AdaBoostRegressor': ['Anaerostipes', 'Faecalibacterium', 'Lachnoclostridium', 'Oscillibacter', 'Ruminiclostridium'],
    'XGBRegressor': ['Anaerostipes', 'Bifidobacterium', 'Faecalibacterium', 'Oscillibacter', 'Ruminiclostridium']
}


# Initialize lists to store metrics for each model
mae_scores = []
rmse_scores = []
r2_scores = []
explained_variance_scores = []

# Iterate through models
for model, model_name in zip(models, model_names):
    # Extract selected features for the current model
    selected_features = feature_lists.get(model_name, [])  # Get the feature list for the current model

    # Convert feature names to column indices
    selected_feature_indices = [X.columns.get_loc(feature) for feature in selected_features]

    # Use the selected features for training
    X_train_selected = X_train_scaled[:, selected_feature_indices]
    model.fit(X_train_selected, y_train)  # Train the model

    # Use the selected features for prediction
    X_test_selected = X_test_scaled[:, selected_feature_indices]
    y_pred = model.predict(X_test_selected)  # Make predictions

    # Calculate evaluation metrics
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    explained_variance = explained_variance_score(y_test, y_pred)

    # Append metrics to respective lists
    mae_scores.append(mae)
    rmse_scores.append(rmse)
    r2_scores.append(r2)
    explained_variance_scores.append(explained_variance)



'''

# Initialize lists to store metrics for each model
mae_scores = []
rmse_scores = []
r2_scores = []
explained_variance_scores = []

# Iterate through models
for model, model_name in zip(models, model_names):
    # Extract selected features for the current model
    selected_features = feature_lists.get(model_name, [])  # Get the feature list for the current model

    # Use the selected features for training
    X_train_selected = X_train_scaled[selected_features]  # Use X_train_scaled here
    model.fit(X_train_selected, y_train)  # Train the model

    # Use the selected features for prediction
    X_test_selected = X_test_scaled[selected_features]  # Use X_test_scaled here
    y_pred = model.predict(X_test_selected)  # Make predictions

    # Calculate evaluation metrics
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    explained_variance = explained_variance_score(y_test, y_pred)

    # Append metrics to respective lists
    mae_scores.append(mae)
    rmse_scores.append(rmse)
    r2_scores.append(r2)
    explained_variance_scores.append(explained_variance)

# Plot the metrics for comparison
# ... (rest of the code remains the same)
'''


# Plot the metrics for comparison
x = np.arange(len(model_names))  # the label locations
width = 0.2  # the width of the bars

fig, ax = plt.subplots(figsize=(10, 6))

rects1 = ax.bar(x - width, mae_scores, width, label='MAE')
rects2 = ax.bar(x, rmse_scores, width, label='RMSE')
rects3 = ax.bar(x + width, r2_scores, width, label='R-squared')
rects4 = ax.bar(x + 2 * width, explained_variance_scores, width, label='Explained Variance')

# Add some text for labels, title and custom x-axis tick labels, etc.
ax.set_ylabel('Scores')
ax.set_title('Metrics Comparison by Model')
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

#plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/multiple_models_for_all_models_before_hyper_parameters.pdf")
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/multiple_models_for_all_models_before_hyper_parameters_search_after_feature_selection.pdf")


############################################################################################################################################################

################# Performance evaluation ###############

####################### Actual vs. Predicted   #############

import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import VotingRegressor

# Initialize the models (replace with your models)
#rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
#gb_model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
#adaboost_model = AdaBoostRegressor(n_estimators=100, learning_rate=0.1, random_state=42)

# Create a Voting Regressor
#voting_model = VotingRegressor(estimators=[('rf', rf_model), ('gb', gb_model), ('adaboost', adaboost_model)])

# Split the data into training and testing sets
#X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#print(y_train.shape)
#print(X_train_scaled.shape)
# Fit the model on the training data
#voting_model.fit(X_train_scaled, y_train)
# Make predictions on the testing data
#y_pred = voting_model.predict(X_test_scaled)

# Create a list of your trained models
models = [rf_model, gb_model, adaboost_model, xgb_model, voting_model]

# Initialize lists to store the model names and RMSE scores
model_names = []
rmse_scores = []

# Loop through the models
for model in models:
    # Fit the model on the training data
    #model.fit(X_train_scaled, y_train)
    model.fit(X_train, y_train)
    # Predict on the test data
    #y_pred = model.predict(X_test_scaled)
    y_pred =model.predict(X_test)
    # Calculate the RMSE score
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    # Append the model name and RMSE score to the respective lists
    model_name = type(model).__name__
    model_names.append(model_name)
    rmse_scores.append(rmse)
    # Create an Actual vs. Predicted scatter plot for each model
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred)
    plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], linestyle='--', color='r', label='Ideal')
    plt.title(f"Actual vs. Predicted ({model_name})")
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.legend()
    # Save the plot as a pdf with the name of model
    plot_filename = os.path.join(output_directory, f'plot_BMI_Actual_vs_Predicted_after_parameter_search{model_name}.pdf')
    plt.savefig(plot_filename)
    # Close the plot to release memory, otherwise you will see warning
    plt.close()



#################   Evaluation Plot        #################


###############    Partial Dependence  NOT YET     ##############
from interpret import show
from interpret.blackbox import PartialDependence
#from sklearn.ensemble.partial_dependence import partial_dependence, plot_partial_dependence
#from sklearn.inspection import plot_partial_dependence
from sklearn.inspection import PartialDependenceDisplay

#from interpret.glassbox import PartialDependence
#%matplotlib inline

#from sklearn.inspection import partial_dependence, plot_partial_dependence
#from sklearn.ensemble.partial_dependence  # import partial_depedence, plot_partial_depedence
# Fit the model on the entire dataset
#voting_model.fit(X_train_scaled, y)
voting_model.fit(X_train_scaled,y_train)

# Create partial dependence plots for a specific feature
fig, ax = plt.subplots(figsize=(10, 6))
feature_index = 2
#features = [0, 1, 2]  # Replace with the indices of the features you want to visualize
#partial_dependence(voting_model, X_train_scaled, X= features, grid_resolution=50)
#plot_partial_dependence(voting_model,features, X=X,grid_resolution=10)
import matplotlib
matplotlib.use('macosx')  # Use an appropriate backend, e.g., TkAgg to save the warning of matplot
pdp = PartialDependence(voting_model,X_train_scaled)
pdp = PartialDependence(voting_model,X_train_scaled, feature_names=['Akkermansia', 'Alistipes', 'Anaerostipes', 'Bacteroides',
       'Barnesiella', 'Bifidobacterium', 'Blautia', 'Collinsella', 'Dialister',
       'Erysipelatoclostridium', 'Eubacterium', 'Faecalibacterium',
       'Lachnoclostridium', 'Oscillibacter', 'Parabacteroides', 'Prevotella',
       'Ruminiclostridium', 'Ruminococcus'])

explaination = pdp.explain_global('Blautia')
explaination = pdp.explain_global()
show(explaination, 2)
print("PDP feature name", explaination['names'])
#plt.ion()
show(pdp.explain_global(), 0)
#plt.ioff()

#plot = pdp.explain_global()
#plt.title("Partial Dependence Plots")

#plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/multiple_models_for_all_models_after_hyper_parameters_parital_dependence.pdf")
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/multiple_models_before_hyper_parameters_partial_dependence.pdf")



###############    Feature Importance       ##############
# Fit the model on the entire dataset
rf_model.fit(X_train_scaled, y_train)
gb_model.fit(X_train_scaled, y_train)
adaboost_model.fit(X_train_scaled, y_train)
xgb_model.fit(X_train_scaled, y_train)
voting_model.fit(X_train_scaled, y_train)

# Get feature importances from the models
rf_feature_importances = rf_model.feature_importances_
gb_feature_importances = gb_model.feature_importances_
xgb_feature_importances = xgb_model.feature_importances_  # this is not includeable
adaboost_feature_importances = adaboost_model.feature_importances_  # This is not do-able
#voting_feature_importnace = voting_model.feature_importance_ # This is not do-able


'''
importance_df = pd.DataFrame({
    'Feature': features,  # Replace with your feature names
    'Random Forest Importance': rf_feature_importances,
    'Gradient Boosting Importance': gb_feature_importances,
    'XG Boosting Importance': xgb_feature_importances,
    'Ada Boosting Importance': adaboost_feature_importances,
    # Add placeholders for the Voting Regressor
    'Voting Importance': np.nan  # Placeholder for the Voting Regressor
})

# Sort the DataFrame by importance for the Random Forest model
importance_df = importance_df.sort_values(by=['Random Forest Importance'], ascending=False)
print(importance_df)

# Plot the feature importances
fig, axes = plt.subplots(3, 2, figsize=(15, 10))

# Plot feature importances for individual models
for i, (estimator, title) in enumerate(zip([rf_model, gb_model, xgb_model, adaboost_model], ['Random Forest', 'Gradient Boosting', 'XG Boosting', 'Ada Boosting'])):
    if hasattr(estimator, 'feature_importances_'):
        feature_importances = estimator.feature_importances_
        ax = axes[i // 2, i % 2]
        ax.barh(range(len(feature_importances)), feature_importances, tick_label=features)
        ax.set_title(f'Feature Importance from {title}')

# Placeholder plot for the Voting Regressor (based on feature rankings)
voting_importance_rank = np.arange(len(features))
np.random.shuffle(voting_importance_rank)  # Simulating random rankings (modify as needed)
voting_importance = np.zeros(len(features))
voting_importance[voting_importance_rank] = np.arange(1, len(features) + 1)
importance_df['Voting Importance'] = voting_importance
importance_df = importance_df.sort_values(by=['Voting Importance'], ascending=False)
ax = axes[2, 0]
ax.barh(range(len(importance_df)), importance_df['Voting Importance'], tick_label=importance_df['Feature'])
ax.set_title('Feature Ranking from Voting Regressor')
# Hide any empty subplots
for i in range(3):
    for j in range(2):
        if i == 2 and j == 0:
            continue  # Skip the Voting Regressor subplot
        axes[i, j].axis('off')

plt.tight_layout()
plt.show()
'''

# Create a DataFrame to hold feature importances
importance_df = pd.DataFrame({
    'Feature': features,  # Replace with your feature names
    'Random Forest Importance': rf_feature_importances,
    'Gradient Boosting Importance': gb_feature_importances,
    'XG Boosting Importance': xgb_feature_importances,
    'Ada Boosting Importance': adaboost_feature_importances
})
# Sort the DataFrame by importance
importance_df = importance_df.sort_values(by=['Random Forest Importance'], ascending=False)
#print(importance_df)
# Plot the feature importances
#plt.figure(figsize=(10, 6))

# Function to add annotations at the tip of each bar
def add_annotations(ax, values):
    for index, value in enumerate(values):
        ax.text(value + 0.005, index, f'{value:.2f}', va='center', fontsize=10)

fig, axes = plt.subplots(2,2, figsize=(15,10))
sns.barplot(x='Random Forest Importance', y='Feature', data=importance_df, ax=axes[0,0])
axes[0,0].set_title('Feature Importance from Random Forest')
add_annotations(axes[0, 0], importance_df['Random Forest Importance'])

sns.barplot(x='Gradient Boosting Importance', y='Feature', data=importance_df, ax=axes[0,1])
axes[0,1].set_title('Feature Importance from Gradient Boosting')
add_annotations(axes[0,1], importance_df['Gradient Boosting Importance'])

sns.barplot(x='XG Boosting Importance', y='Feature', data=importance_df, ax=axes[1,0])
axes[1,0].set_title('Feature Importance from XG Boosting')
add_annotations(axes[1,0], importance_df['XG Boosting Importance'])

sns.barplot(x='Ada Boosting Importance', y='Feature', data=importance_df, ax=axes[1,1])
axes[1,1].set_title('Feature Importance from Ada Boosting')
add_annotations(axes[1,1], importance_df['Ada Boosting Importance'])
plt.tight_layout()
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/BMI_multiple_models_for_all_models_after_hyper_parameters_feature_importance.pdf")
#plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/multiple_models_before_hyper_parameters_feature_importance.pdf")



###############    Q-Q plot      ##############

import scipy.stats as stats
import matplotlib.pyplot as plt
import numpy as np

# Calculate the residuals for each model
residuals_rf = y_test - y_pred_rf
residuals_gb = y_test - y_pred_gb
residuals_adaboost = y_test - y_pred_adaboost
residuals_voting = y_test - y_pred_voting
residuals_xgb = y_test - y_pred_xgb

# Create QQ plots for each model's residuals
plt.figure(figsize=(12, 8))
plt.subplot(2, 3, 1)
stats.probplot(residuals_rf, dist="norm", plot=plt)
plt.title("Random Forest QQ Plot")

plt.subplot(2, 3, 2)
stats.probplot(residuals_gb, dist="norm", plot=plt)
plt.title("Gradient Boosting QQ Plot")

plt.subplot(2, 3, 3)
stats.probplot(residuals_adaboost, dist="norm", plot=plt)
plt.title("AdaBoost QQ Plot")

plt.subplot(2, 3, 4)
stats.probplot(residuals_xgb, dist="norm", plot=plt)
plt.title("XG Boosting QQ Plot")

plt.subplot(2, 3, 5)
stats.probplot(residuals_voting, dist="norm", plot=plt)
plt.title("Voting QQ Plot")

plt.tight_layout()
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/BMI_multiple_models_for_all_models_after_hyper_parameters_QQ_plot.pdf")
#plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/multiple_models_before_hyper_parameters_QQ_plot.pdf")

###############    Learning Curve       ##############

from sklearn.model_selection import learning_curve

# Define a function to plot learning curves
def plot_learning_curve(estimator, title, X, y, ax=None, ylim=None, cv=None,
                        n_jobs=-1, train_sizes=np.linspace(.1, 1.0, 5)):
    if ax is None:
        plt.figure(figsize=(10, 6))
        plt.title(title)
        if ylim is not None:
            plt.ylim(*ylim)
        plt.xlabel("Training examples")
        plt.ylabel("Score")
    train_sizes, train_scores, test_scores = learning_curve(
        estimator, X, y, cv=cv, n_jobs=n_jobs, train_sizes=train_sizes)
    train_scores_mean = np.mean(train_scores, axis=1)
    train_scores_std = np.std(train_scores, axis=1)
    test_scores_mean = np.mean(test_scores, axis=1)
    test_scores_std = np.std(test_scores, axis=1)
    if ax is None:
        plt.grid()
        plt.fill_between(train_sizes, train_scores_mean - train_scores_std,
                         train_scores_mean + train_scores_std, alpha=0.1,
                         color="r")
        plt.fill_between(train_sizes, test_scores_mean - test_scores_std,
                         test_scores_mean + test_scores_std, alpha=0.1, color="g")
        plt.plot(train_sizes, train_scores_mean, 'o-', color="r",
                 label="Training score")
        plt.plot(train_sizes, test_scores_mean, 'o-', color="g",
                 label="Cross-validation score")
        plt.legend(loc="best")
        return plt
    else:
        ax.grid()
        ax.fill_between(train_sizes, train_scores_mean - train_scores_std,
                        train_scores_mean + train_scores_std, alpha=0.1,
                        color="r")
        ax.fill_between(train_sizes, test_scores_mean - test_scores_std,
                        test_scores_mean + test_scores_std, alpha=0.1, color="g")
        ax.plot(train_sizes, train_scores_mean, 'o-', color="r",
                 label="Training score")
        ax.plot(train_sizes, test_scores_mean, 'o-', color="g",
                 label="Cross-validation score")
        ax.legend(loc="best")
        ax.set_title(title)
        return ax



'''

# Define a function to plot learning curves
def plot_learning_curve(estimator, title, X, y, ylim=None, cv=None,
                        n_jobs=-1, train_sizes=np.linspace(.1, 1.0, 5)):
    plt.figure(figsize=(10, 6))
    plt.title(title)
    if ylim is not None:
        plt.ylim(*ylim)
    plt.xlabel("Training examples")
    plt.ylabel("Score")
    train_sizes, train_scores, test_scores = learning_curve(
        estimator, X, y, cv=cv, n_jobs=n_jobs, train_sizes=train_sizes)
    train_scores_mean = np.mean(train_scores, axis=1)
    train_scores_std = np.std(train_scores, axis=1)
    test_scores_mean = np.mean(test_scores, axis=1)
    test_scores_std = np.std(test_scores, axis=1)
    plt.grid()

    plt.fill_between(train_sizes, train_scores_mean - train_scores_std,
                     train_scores_mean + train_scores_std, alpha=0.1,
                     color="r")
    plt.fill_between(train_sizes, test_scores_mean - test_scores_std,
                     test_scores_mean + test_scores_std, alpha=0.1, color="g")
    plt.plot(train_sizes, train_scores_mean, 'o-', color="r",
             label="Training score")
    plt.plot(train_sizes, test_scores_mean, 'o-', color="g",
             label="Cross-validation score")

    plt.legend(loc="best")
    return plt
    
# Plot learning curves for each model
plot_learning_curve(rf_model, "Random Forest Learning Curves", X_train_scaled, y_train, cv=5)
plot_learning_curve(gb_model, "Gradient Boosting Learning Curves", X_train_scaled, y_train, cv=5)
plot_learning_curve(xgb_model, "X Boosting Learning Curves", X_train_scaled, y_train, cv=5)
plot_learning_curve(adaboost_model, "AdaBoost Learning Curves", X_train_scaled, y_train, cv=5)
plot_learning_curve(voting_model, "Voting Learning Curves", X_train_scaled, y_train, cv=5)
'''

# Create a grid of subplots
fig, axes = plt.subplots(2, 3, figsize=(14, 10))

'''
# Plot each learning curve in a subplot
plot_learning_curve(rf_model, "Random Forest Learning Curves", X_train_scaled, y_train, cv=5, ax=axes[0, 0])
plot_learning_curve(gb_model, "Gradient Boosting Learning Curves", X_train_scaled, y_train, cv=5, ax=axes[0, 1])
plot_learning_curve(xgb_model, "XG Boosting Learning Curves", X_train_scaled, y_train, cv=5, ax=axes[0, 2])
plot_learning_curve(adaboost_model, "AdaBoost Learning Curves", X_train_scaled, y_train, cv=5, ax=axes[1, 0])
plot_learning_curve(voting_model, "Voting Learning Curves", X_train_scaled, y_train, cv=5, ax=axes[1, 1])
'''



# Plot each learning curve in a subplot
plot_learning_curve(rf_model, "Random Forest Learning Curves", X_train, y_train, cv=5, ax=axes[0, 0])
plot_learning_curve(gb_model, "Gradient Boosting Learning Curves", X_train, y_train, cv=5, ax=axes[0, 1])
plot_learning_curve(xgb_model, "XG Boosting Learning Curves", X_train, y_train, cv=5, ax=axes[0, 2])
plot_learning_curve(adaboost_model, "AdaBoost Learning Curves", X_train, y_train, cv=5, ax=axes[1, 0])
plot_learning_curve(voting_model, "Voting Learning Curves", X_train, y_train, cv=5, ax=axes[1, 1])

# Hide the last subplot
axes[1, 2].axis('off')

plt.show()

#plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/multiple_models_before_hyper_parameters_learning_curve.pdf")
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/BMI_multiple_models_after_hyper_parameters_learning_curve.pdf")
#plot_filename = os.path.join(output_directory, f'multiple_models_before_hyper_parameters_learning_curve.pdf')
#plt.savefig(plot_filename)

'''
# Adjust the layout
#plt.tight_layout()
plt.show()
# Create QQ plots for each model's residuals
plt.figure(figsize=(14, 10))
plt.subplot(2, 3, 1)
plot_learning_curve(rf_model, "Random Forest Learning Curves", X_train_scaled, y_train, cv=5)
#plt.title("Random Forest learning curve")

plt.subplot(2, 3, 2)
plot_learning_curve(gb_model, "Gradient Boosting Learning Curves", X_train_scaled, y_train, cv=5)
#plt.title("Gradient Boosting learning curve")

plt.subplot(2, 3, 3)
plot_learning_curve(xgb_model, "XG Boosting Learning Curves", X_train_scaled, y_train, cv=5)
#plt.title("XGBoosting learning curve")

plt.subplot(2, 3, 4)
plot_learning_curve(adaboost_model, "AdaBoost Learning Curves", X_train_scaled, y_train, cv=5)
#plt.title("Ada Boosting learning curve")

plt.subplot(2, 3, 5)
plot_learning_curve(voting_model, "Voting Learning Curves", X_train_scaled, y_train, cv=5)
#plt.title("Voting learning")

plt.tight_layout()
plt.show()
#plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/multiple_models_for_all_models_after_hyper_parameters_learning_curve.pdf")
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/multiple_models_before_hyper_parameters_learning_curve.pdf")
'''

###############   Cross Validation    NOT YET   ##############

import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import make_scorer, mean_squared_error
from sklearn.ensemble import VotingRegressor

# Initialize the models (replace with your models)
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
gb_model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
adaboost_model = AdaBoostRegressor(n_estimators=100, learning_rate=0.1, random_state=42)

# Create a Voting Regressor
voting_model = VotingRegressor(estimators=[('rf', rf_model), ('gb', gb_model), ('adaboost', adaboost_model)])

# Define a custom scoring function (negative mean squared error)
scoring = make_scorer(mean_squared_error, greater_is_better=False)

# Perform cross-validation
y_pred_cv = cross_val_predict(voting_model, X_train_scaled, y_train, cv=5, n_jobs=-1)

# Calculate mean squared errors for each fold
mse_cv = mean_squared_error(y_train, y_pred_cv)

print(mse_cv)
# Create a box plot to visualize cross-validation results
plt.figure(figsize=(8, 6))
plt.boxplot(np.sqrt(-mse_cv), vert=False)
plt.title("Cross-Validation Results")
plt.xlabel("Root Mean Squared Error")
plt.show()
#plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/multiple_models_for_all_models_after_hyper_parameters_cross_Validation.pdf")
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/multiple_models_before_hyper_parameters_cross_Validation.pdf")


########## Validation Curve ###########
######## TRY 1
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import validation_curve

# Define the range of hyperparameter values you want to test
param_range_rf = np.arange(1, 21)  # e.g., max_depth for Random Forest
param_range_gb = np.linspace(0.01, 1.0, 20)  # e.g., learning_rate for Gradient Boosting
param_range_adaboost = np.arange(50, 251, 50)  # e.g., n_estimators for AdaBoost

# Create a list of models and model names
models = [rf_model, gb_model, adaboost_model]
model_names = ['Random Forest', 'Gradient Boosting', 'AdaBoost']

# Initialize lists to store training and validation scores for each model
train_scores_list = []
valid_scores_list = []

# Specify the corresponding hyperparameter name for each model
param_names = ['max_depth', 'learning_rate', 'n_estimators']

# Calculate training and validation scores for different hyperparameter values for each model
for model, model_name, param_name in zip(models, model_names, param_names):
    train_scores, valid_scores = validation_curve(
        model, X_train_scaled, y_train, param_name=param_name, param_range=param_range_rf if model_name == 'Random Forest' else param_range_gb if model_name == 'Gradient Boosting' else param_range_adaboost,
        cv=5, scoring='neg_mean_squared_error')
    train_scores_list.append(train_scores)
    valid_scores_list.append(valid_scores)

# Plot the validation curves for each model
plt.figure(figsize=(12, 8))

for train_scores, valid_scores, model_name in zip(train_scores_list, valid_scores_list, model_names):
    plt.plot(param_range_rf if model_name == 'Random Forest' else param_range_gb if model_name == 'Gradient Boosting' else param_range_adaboost,
             np.mean(train_scores, axis=1), label=f'{model_name} Training Score', marker='o')
    plt.plot(param_range_rf if model_name == 'Random Forest' else param_range_gb if model_name == 'Gradient Boosting' else param_range_adaboost,
             np.mean(valid_scores, axis=1), label=f'{model_name} Validation Score', marker='o')

plt.xlabel('Hyperparameter Value')
plt.ylabel('Negative Mean Squared Error')
plt.legend()
plt.title('Validation Curves for Different Models and Hyperparameters')
plt.show()

##### TRY 2

import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import validation_curve

# Define the range of hyperparameter values you want to test (e.g., tree depth)
param_range = np.arange(1, 21)

# Create a list of models and model names
models = [rf_model, gb_model, adaboost_model, xgb_model]
model_names = ['Random Forest', 'Gradient Boosting', 'AdaBoost', 'XGBoost']

# Initialize lists to store training and validation scores for each model
train_scores_list = []
valid_scores_list = []

# Calculate training and validation scores for different hyperparameter values for each model
for model, model_name in zip(models, model_names):
    train_scores, valid_scores = validation_curve(
        model, X, y, param_name='max_depth', param_range=param_range,
        cv=5, scoring='neg_mean_squared_error')
    train_scores_list.append(train_scores)
    valid_scores_list.append(valid_scores)

# Plot the validation curves for each model
plt.figure(figsize=(12, 8))

for train_scores, valid_scores, model_name in zip(train_scores_list, valid_scores_list, model_names):
    plt.plot(param_range, np.mean(train_scores, axis=1), label=f'{model_name} Training Score', marker='o')
    plt.plot(param_range, np.mean(valid_scores, axis=1), label=f'{model_name} Validation Score', marker='o')

plt.xlabel('Max Depth')
plt.ylabel('Negative Mean Squared Error')
plt.legend()
plt.title('Validation Curves for Models')
plt.show()

plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/multiple_models_for_all_models_after_hyper_parameters_performance_validation_curve.pdf")
#plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/multiple_models_for_all_models_before_hyper_parameters_performance_validation_curve.pdf")


###############    Performance on Unseen data   NOT YET     ##############

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Split the data into training, validation, and test sets
X_train_all, X_test, y_train_all, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_train_all, y_train_all, test_size=0.2, random_state=42)

# Train your models on the training set
voting_model.fit(X_train_scaled, y_train)
# Train other models as well

# Make predictions on the validation set
y_pred_val = voting_model.predict(X_val_scaled)
# Predictions for other models

# Evaluate the models on the validation set
mse_val = mean_squared_error(y_val, y_pred_val)
r2_val = r2_score(y_val, y_pred_val)
# Evaluation for other models

# Make predictions on the test set (completely unseen data)
y_pred_test = voting_model.predict(X_test_scaled)
# Predictions for other models

# Evaluate the models on the test set
mse_test = mean_squared_error(y_test, y_pred_test)
r2_test = r2_score(y_test, y_pred_test)
# Evaluation for other models

# Print the validation and test set results
print("Validation Set:")
print("MSE:", mse_val)
print("R-squared:", r2_val)
print("\nTest Set:")
print("MSE:", mse_test)
print("R-squared:", r2_test)
#plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/multiple_models_for_all_models_after_hyper_parameters_performance_on_unseenDATA.pdf")
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/multiple_models_before_hyper_parameters_performance_on_unseenDATA.pdf")


###############    Shapely Value Plot  NOT YET     ##############

import shap
import matplotlib.pyplot as plt

# Initialize the shap explainer
explainer = shap.Explainer(voting_model)

# Calculate Shapley values for a sample of data
sample_idx = 2  # You can change this to any index in your test data
#shap_values = explainer(X_test_scaled[sample_idx])
shap_values=explainer(X_test[sample_idx])

# Plot Shapley Value Plots
#shap.summary_plot(shap_values, X_test_scaled[sample_idx], feature_names=features, show=False)
shap.summary_plot(shap_values, X_test[sample_idx], feature_names=features, show=False)
plt.title("Shapley Value Plot for Voting Model")
plt.show()
#plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/multiple_models_for_all_models_after_hyper_parameters_shapely_value.pdf")
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/multiple_models_before_hyper_parameters_shapely_value.pdf")



######################### Residual Plots  ####


import matplotlib.pyplot as plt
import numpy as np
from yellowbrick.regressor import ResidualsPlot
from sklearn.metrics import mean_squared_error

# Create and fit the ResidualsPlot
visualizer = ResidualsPlot(xgb_model)
visualizer.fit(X_train, y_train)
visualizer.score(X_test, y_test)

# Generate residuals using the model
residuals = y_test - visualizer.predict(X_test)

# Identify outliers based on some threshold (e.g., 2 standard deviations)
#threshold = 2 * np.std(residuals)
threshold = 1 * np.std(residuals)
outlier_indices = np.where(np.abs(residuals) > threshold)[0]
print(outlier_indices)

# Create a custom plot
plt.figure(figsize=(10, 6))
visualizer.ax = plt.gca()  # Set the Axes for Yellowbrick to the custom plot
# Plot the residuals
visualizer.show()  # Display the Residuals Plot
c = 0
# Annotate outliers on the custom plot
for i in outlier_indices:
    if 0 <= i < len(residuals):
        print(i, " i is = ", residuals[c], " <= residual  is", c, "<= " )
        #plt.annotate(f'Outlier {i}', (i, residuals[c]), textcoords="offset points", xytext=(0, 10), ha='center')
        c = c + 1
print(len(residuals))
remainig_list = np.zeros(len(residuals))
print(remainig_list)

for i, residual in enumerate(residuals):
    remainig_list = np.append(remainig_list, residual)

for i in range(len(remainig_list)):
    print(remainig_list[i], i)
    plt.annotate(f'Outlier {i}', (i, remainig_list[i]), textcoords="offset points", xytext=(0, 10), ha='center')
print(remainig_list)
plt.show()


# Annotate outliers on the custom plot
for i in outlier_indices:
    plt.annotate(f'Outlier {i}', (i, residuals[i]), textcoords="offset points", xytext=(0, 10), ha='center')


# Annotate outliers on the custom plot
for i, residual in enumerate(residuals):
    if i in outlier_indices:
        print(residuals)
        plt.annotate(f'Outlier {i}', (i, residual), textcoords="offset points", xytext=(0, 10), ha='center')
# Show the custom plot with annotations
plt.show()







# Plot the residuals
#visualizer.show()

# Annotate outliers on the plot
for i in outlier_indices:
    plt.annotate(f'Outlier {i}', (i, residuals[i]), textcoords="offset points", xytext=(0, 10), ha='center')

# Show the plot with annotations
plt.show()








import matplotlib.pyplot as plt
import numpy as np
from yellowbrick.regressor import ResidualsPlot
from sklearn.metrics import mean_squared_error

visualizer= ResidualsPlot(xgb_model)
visualizer.fit(X_train, y_train)
visualizer.score(X_test,y_test)
visualizer.show()



#print(residuals_plot(xgb_model, X_train, y_train,X_test,y_test))
# Calculate residuals
residuals_gb = y_test - y_pred_gb
residuals_xgb = y_test - y_pred_xgb
residuals_adaboost = y_test - y_pred_adaboost
residuals_voting = y_test - y_pred_voting

# Create residual plots
fig, axes = plt.subplots(2, 2, figsize=(15, 5))

# Gradient Boosting Residual Plot
#axes[0].scatter(y_pred_gb, residuals_gb, alpha=0.5)
axes[0,0].scatter(y_pred_gb, residuals_gb, alpha=0.5) # order means the plot to draw the fit to polynomials
axes[0,0].set_title("Gradient Boosting Residual Plot")
axes[0,0].set_xlabel("Predicted Values")
axes[0,0].set_ylabel("Residuals")

# AdaBoost Residual Plot
axes[0,1].scatter(y_pred_adaboost, residuals_adaboost, alpha=0.5)
axes[0,1].set_title("AdaBoost Residual Plot")
axes[0,1].set_xlabel("Predicted Values")
axes[0,1].set_ylabel("Residuals")

# Voting Residual Plot
axes[1,1].scatter(y_pred_voting, residuals_voting, alpha=0.5)
axes[1,1].set_title("Voting Residual Plot")
axes[1,1].set_xlabel("Predicted Values")
axes[1,1].set_ylabel("Residuals")

axes[1,0].scatter(y_pred_xgb, residuals_xgb, alpha=0.5)
axes[1,0].set_title("XGBoost Residual Plot")
axes[1,0].set_xlabel("Predicted Values")
axes[1,0].set_ylabel("Residuals")
plt.tight_layout()
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/BMI_multiple_models_for_all_models_after_hyper_parameters_residual_plots.pdf")
#plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/multiple_models_before_hyper_parameters_residual_plots.pdf")

##############



############ Accuracies are calculated for classification tasks #######

'''
# Evaluate the models
accuracy_rf = accuracy_score(y_test, y_pred_rf)
accuracy_gb = accuracy_score(y_test, y_pred_gb)
accuracy_adaboost = accuracy_score(y_test, y_pred_adaboost)
accuracy_voting = accuracy_score(y_test, y_pred_voting)

print("Random Forest Accuracy:", accuracy_rf)
print("Gradient Boosting Accuracy:", accuracy_gb)
print("AdaBoost Accuracy:", accuracy_adaboost)
print("Voting Classifier Accuracy:", accuracy_voting)

# Create confusion matrix heatmap
plt.figure(figsize=(10, 6))
plt.subplot(221)
sns.heatmap(confusion_matrix(y_test, y_pred_rf), annot=True, cmap='Reds', fmt='d', cbar=False)
plt.title("Random Forest Confusion Matrix")

plt.subplot(222)
sns.heatmap(confusion_matrix(y_test, y_pred_gb), annot=True, cmap='Greens', fmt='d', cbar=False)
plt.title("Gradient Boosting Confusion Matrix")

plt.subplot(223)
sns.heatmap(confusion_matrix(y_test, y_pred_adaboost), annot=True, cmap='Yellows', fmt='d', cbar=False)
plt.title("AdaBoost Confusion Matrix")

plt.subplot(224)
sns.heatmap(confusion_matrix(y_test, y_pred_voting), annot=True, cmap='Blues', fmt='d', cbar=False)
plt.title("Voting Classifier Confusion Matrix")

plt.tight_layout()
plt.show()

# Print classification reports
print("Random Forest Classification Report:\n", classification_report(y_test, y_pred_rf))
print("Gradient Boosting Classification Report:\n", classification_report(y_test, y_pred_gb))
print("AdaBoost Classification Report:\n", classification_report(y_test, y_pred_adaboost))
print("Voting Classifier Classification Report:\n", classification_report(y_test, y_pred_voting))
'''