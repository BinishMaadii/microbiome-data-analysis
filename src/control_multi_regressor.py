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
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score, roc_curve, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
import seaborn as sns
import os
import  skopt
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_squared_log_error, r2_score, explained_variance_score
from xgboost import XGBRegressor
import xgboost as xgb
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
#data_group2.insert(0,"Condition",1)
group2 = pd.concat([data_group2, feature_data_2])

data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T2.txt',sep='\s+')
#data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_patient_T2.txtt',sep='\s+')
feature_data_3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T2_Metadata.txt',sep='\s+')



#data1 = pd.concat([group1,group2])
constant = 1e-10
#data = data1.fillna(constant)

data = group1.fillna(constant)


print(data)
X = data.drop('BMI', axis=1)
features = X.columns   # ['feature_names']
print(features)
#y = data['Condition']
y = data['BMI']

#X_train, X_test, y_train, y_test= train_test_split(X,y,train_size=0.2,random_state=42)


scaler = StandardScaler() #RobustScaler() #
X_train_unscaled, X_test_unscaled, y_train, y_test= train_test_split(X,y,test_size=0.33,random_state=42)
#scaler = StandardScaler()


X_train =scaler.fit_transform(X_train_unscaled)
X_test = scaler.fit_transform(X_test_unscaled)

#### Model Instances
print ("X", X.shape, "y", y.shape,"ytrain", y_train.shape, "ytest", y_test.shape, "X_test", X_test_unscaled.shape, "X_train", X_train_unscaled.shape)
print(y_train.shape)

rf_model = RandomForestRegressor(n_estimators=50, random_state=42)
gb_model = GradientBoostingRegressor(n_estimators=50, learning_rate=0.01, max_depth=3, random_state=42)
adaboost_model = AdaBoostRegressor(n_estimators=50, learning_rate=0.01, random_state=42)
# Create an XGBoost Regressor model
xgb_model = xgb.XGBRegressor(n_estimators=50, learning_rate=0.01, max_depth=3, random_state=42)




##########################################################################################
#######                         Hyperparameter Search               ###############
##########################################################################################
              #######       First Model
# Define hyperparameter distributions for each model
rf_param_dist = {
    'n_estimators': (10, 200),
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
rf_search.fit(X_train, y_train)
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
    'n_estimators': (10, 200),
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
gb_search.fit(X_train, y_train)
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
    'n_estimators': (10, 200),
    'learning_rate': (0.0001, 0.001, 0.1, 1, 1.2, 1.3, 1.4, 1.5),
    'loss': ['exponential', 'square', 'linear']
}
# Initialize BayesSearchCV for the Random Forest model
adaboost_search = skopt.BayesSearchCV(adaboost_model, adaboost_param_dist, n_iter=10, cv=5, scoring='neg_mean_squared_error', verbose=3)
print (adaboost_search)
# Fit the Bayesian search model on the training data
adaboost_search.fit(X_train, y_train)
# Get the best hyperparameters for the Random Forest model
#best_adaboost_params = adaboost_search.best_params_
best_adaboost_params= adaboost_search.best_estimator_
print("Best Random Forest Params:", best_adaboost_params)

best_adaboost_n_estimators = best_adaboost_params.n_estimators
best_adaboost_loss = best_adaboost_params.loss
best_adaboost_learning_rate = best_adaboost_params.learning_rate
                ##### Fourth Model  ####

xgb_param_dist = {
    'n_estimators': (10, 200),
    'max_depth': (1, 20),
    'min_child_weight': (1, 10),
    'learning_rate': (0.0001, 0.001, 0.01, 0.1, 0.2),  # Include more learning rate options
    'subsample': (0.5, 0.7, 0.8, 1.0),  # More options for subsample
    'gamma': (0, 0.1, 0.2, 0.3),  # Fine-grained gamma values
    'reg_alpha': (0, 0.01, 0.1, 1.0),  # Fine-grained alpha values
    'reg_lambda': (0, 0.01, 0.1, 1.0),  # Fine-grained lambda values
    'scale_pos_weight': (1, 5, 10),  # Explore different class weight balances
    'booster': ['gbtree'],
    'eval_metric': ['rmse', 'mae', 'logloss', 'auc'],  # Additional evaluation metrics
    'objective': ['reg:squarederror', 'reg:squaredlogerror'],  # Include binary classification objective
}
#X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)

# Initialize BayesSearchCV for the XGBoost model
xgb_search = skopt.BayesSearchCV(xgb_model, xgb_param_dist, n_iter=10,cv=5, scoring='neg_mean_squared_error',verbose=3)
# Fit the search to your data (including X_val and y_val)
xgb_search.fit(X_train, y_train)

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
best_xgb_scale_pos_weight = best_xgb_params.scale_pos_weight
#best_xgb_booster = best_xgb_params.booster
best_xgb_early_stopping_rounds = best_xgb_params.early_stopping_rounds
best_xgb_eval_metric = best_xgb_params.eval_metric
best_xgb_objective = best_xgb_params.objective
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

best_rf_model = RandomForestRegressor(n_estimators=best_rf_n_estimators, max_depth=best_rf_max_depth, min_samples_split=best_rf_min_samples_split, max_features=best_rf_max_features,bootstrap= best_rf_boostrap,warm_start=best_rf_warm_start, ccp_alpha=best_rf_ccp_alpha,random_state=42)
best_gb_model = GradientBoostingRegressor(n_estimators=best_gb_n_estimators, learning_rate=best_gb_learning_rate, max_depth=best_gb_max_depth, min_samples_split=best_rf_min_samples_split, min_samples_leaf= best_gb_min_leaf,subsample=best_gb_subsample, loss=best_gb_loss, random_state=42)
best_adaboost_model = AdaBoostRegressor(n_estimators=best_adaboost_n_estimators, learning_rate=best_adaboost_learning_rate, loss=best_adaboost_loss, random_state=42)
best_xgb_model = XGBRegressor(n_estimators=best_xgb_n_estimators, eval_metric = best_xgb_eval_metric, objective=best_xgb_objective, scale_pos_weight = best_xgb_scale_pos_weight, early_stopping_rounds= best_xgb_early_stopping_rounds, max_depth = best_xgb_max_depth, min_child_weight=best_xgb_min_child_weight,learning_rate=best_xgb_learning_rate, subsample = best_xgb_subsample, reg_alpha=best_xgb_reg_alpha, reg_lambda= best_xgb_reg_lambda, random_state=42 )

##############################   Prediction Error  ########## ########################################
# Train the models on the training data
best_rf_model.fit(X_train,y_train)
best_gb_model.fit(X_train, y_train)
best_adaboost_model.fit(X_train, y_train)
best_xgb_model.fit(X_train, y_train)
voting_model.fit(X_train, y_train)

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

print("Random Forest Mean Absolute Error:", mae_rf)
print("Random Forest Mean Squared Error:", mse_rf)
print("Random Forest Mean Squared log Error:", msloge_rf)
print("Random Forest Root Mean Squared Error:", rmse_rf)
print("Random Forest R-squared:", r2_rf)
print("Random Forest Explained Variance Score:", explained_variance_rf)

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
#msloge_scores = [msloge_rf, msloge_gb, msloge_ababoost, msloge_xgb , msloge_voting]
rmse_scores = [rmse_rf, rmse_gb, rmse_adaboost, rmse_xgb ,rmse_voting]
#mse_scores = [mse_rf, mse_gb, mse_adaboost, mse_xgb ,mse_voting]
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
#autolabel(reacts5)
fig.tight_layout()
plt.show()
#plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/multiple_models_for_all_models_before_hyper_parameters.pdf")
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/control_multi_regressor_after_hyper_parameters_BMI_predictor.pdf")




####################### Actual vs. Predicted   #############

import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import VotingRegressor

# Create a list of your trained models
models = [best_rf_model, best_gb_model, best_adaboost_model, best_xgb_model, voting_model]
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
    plot_filename = os.path.join(output_directory, f'control_plot_multi_regressor_BMI_Actual_vs_Predicted_after_parameter_search{model_name}.pdf')
    plt.savefig(plot_filename)
    # Close the plot to release memory, otherwise you will see warning
    plt.close()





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
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/control_multi_regressor_BMI_after_hyper_parameters_QQ_plot.pdf")




###############    Learning Curve       ##############
from sklearn.model_selection import learning_curve
# Define a function to plot learning curves
def plot_learning_curve(estimator, title, X, y, ax=None, ylim=None, cv=None,
                        n_jobs=-1, train_sizes=np.linspace(.1, 1.0, 10)):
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
# Create a grid of subplots
fig, axes = plt.subplots(2, 3, figsize=(14, 10))
# Plot each learning curve in a subplot
plot_learning_curve(best_rf_model, "Random Forest Learning Curves", X_train, y_train, cv=10, ax=axes[0, 0])
plot_learning_curve(best_gb_model, "Gradient Boosting Learning Curves", X_train, y_train, cv=10, ax=axes[0, 1])
plot_learning_curve(best_xgb_model, "XG Boosting Learning Curves", X_train, y_train, cv=10, ax=axes[0, 2])
plot_learning_curve(best_adaboost_model, "AdaBoost Learning Curves", X_train, y_train, cv=10, ax=axes[1, 0])
plot_learning_curve(voting_model, "Voting Learning Curves", X_train, y_train, cv=10, ax=axes[1, 1])
# Hide the last subplot
axes[1, 2].axis('off')
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/control_multi_regressor_BMI_after_hyper_parameters_learning_curve.pdf")




##########################  Cross Validation Results        ################################
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import make_scorer, mean_squared_error
# Define a custom scoring function (negative mean squared error)
scoring = make_scorer(mean_squared_error, greater_is_better=False)
# Perform cross-validation
#y_pred_cv = cross_val_predict(voting_model, X_train, y_train, cv=5, n_jobs=-1)
# Create an array representing the folds for x-axis
num_folds = 15
fold_indices = np.arange(1, num_folds + 1)
# Perform cross-validation on the individual models
mse_scores_rf = -cross_val_score(best_rf_model, X_train, y_train, cv=num_folds, scoring=scoring)
mse_scores_gb = -cross_val_score(best_gb_model, X_train, y_train, cv=num_folds, scoring=scoring)
mse_scores_ada = -cross_val_score(best_adaboost_model, X_train, y_train, cv=num_folds, scoring=scoring)
mse_scores_xgb = -cross_val_score(best_xgb_model, X_train, y_train, cv=num_folds, scoring=scoring)
mse_scores_voting = -cross_val_score(voting_model, X_train, y_train, cv=num_folds, scoring=scoring)
# Plot the MSE scores for all models
models = ['Voting', 'Random Forest', 'Gradient Boosting', 'AdaBoost', 'XGBoost']
scores = [mse_scores_voting, mse_scores_rf, mse_scores_gb, mse_scores_ada, mse_scores_xgb]

plt.figure(figsize=(10, 6))
for model, score in zip(models, scores):
    plt.plot(fold_indices, score, label=model)

plt.xlabel('Fold')
plt.ylabel('MSE (Negative)')
plt.title('MSE Scores for Different Models')
plt.legend()
plt.grid(True)
plt.show()

#plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/multiple_models_for_all_models_after_hyper_parameters_cross_Validation.pdf")
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/control_multi_models_after_hyper_parameters_cross_Validation.pdf")



 ##################  Feature selected by each model ####################


# And feature_importance contains the importance of each feature based on usage

'''
def get_used_features(tree, node_index, used_features):
    if tree.children_left[node_index] == tree.children_right[node_index]:
        # Leaf node, nothing more to add
        return
    feature_index = tree.feature[node_index]
    used_features.add(feature_index)  # Add the feature used at this node
    get_used_features(tree, tree.children_left[node_index], used_features)
    get_used_features(tree, tree.children_right[node_index], used_features)
for i, estimator in enumerate(best_adaboost_model.estimators_):
    print(f"Base Estimator {i + 1}:")
    used_features = set()  # Use a set to store unique features for this estimator
    _ = get_used_features(estimator.tree_, 0, used_features)  # Start from the root node (index 0)
    print(f"Used Features: {list(used_features)}", "estimator.tree_.feature   =", estimator.tree_.feature)
'''
# Now, feature_weights contains the weight of each feature
# feature_importance contains the importance of each feature based on usage
# feature_gini_index contains the Gini index for each feature

'''
# Initialize an array to store feature importances
feature_importances = np.zeros(len(features))  # n_features is the number of features in your dataset
# Iterate through each base estimator
for estimator in best_adaboost_model.estimators_:
    # Calculate the Gini importance for each feature
    importances = estimator.tree_.compute_feature_importances(normalize=True)
    weigfg = estimator.tree_.n_features_in_  #compute_feature_weight(normalize=True)
    feature_importances += importances
# Normalize feature importances
feature_importances /= feature_importances.sum()
'''


'''
import numpy as np
print(features)
feature_name = features.tolist()
# Initialize an array to store feature weights
feature_weights = np.zeros(len(features))  # n_features is the number of features in your dataset
#feature_weights = [0.0] * feature_name
# Initialize a variable to keep track of the total error reduction
total_error_reduction = 0.0
total_wrong_error = 0.0
feature_error_pairs = []
previous_error = 0.0
error = 0.0
error_list = np.zeros((y_train.shape))
# Disable truncation of DataFrame rows
pd.set_option('display.max_rows', None)

sample_weights = np.ones(len(X_train)) / len(X_train)
'''

############
'''
# Iterate through each base estimator in the AdaBoostRegressor ensemble
for estimator in best_adaboost_model.estimators_:
    # Get the predictions of the base estimator on the training data
    base_estimator_predictions = estimator.predict(X_train)

    # Calculate the error rate reduction due to this base estimator
    error_rate_reduction = np.sum(np.abs(base_estimator_predictions - y_train) * sample_weights)

    # Update the total error rate reduction
    total_error_reduction += error_rate_reduction
    print(total_error_reduction,'\n')
    # Update the sample weights based on the performance of this estimator
    sample_weights *= np.exp(-error_rate_reduction)
    # Normalize sample weights to sum to 1
    sample_weights /= np.sum(sample_weights)

    # Analyze the structure of the base estimator (e.g., decision tree) to determine which features were used
    feature_indices = estimator.tree_.feature
    used_features = np.unique(feature_indices[feature_indices != -2])  # -2 represents unused features

    # Append feature_index and error_rate_reduction as a tuple to the list
    feature_error_pairs.extend([(feature_index, error_rate_reduction) for feature_index in used_features])

# Sort the feature_error_pairs by feature_index
feature_error_pairs.sort(key=lambda x: x[0])

# Accumulate the error rate reductions in the order of sorted feature indices
total_error_reduction = sum(error_rate for _, error_rate in feature_error_pairs)
for feature_index, error_rate_reduction in feature_error_pairs:
    # Normalize the error rate reduction to create feature weights
    feature_weight = error_rate_reduction / total_error_reduction
    feature_weights[feature_index] = feature_weight

print(feature_weights)
'''




'''
print ("####################")
good_estimator = []
bad_estimator = []
Lambda = []
features_weight = {}

# Iterate through each base estimator in the AdaBoostRegressor ensemble
for i, estimator in enumerate(best_adaboost_model.estimators_):
    # Get the predictions of the base estimator on the training data
    base_estimator_predictions = estimator.predict(X_train)
    # Calculate the error rate reduction due to this base estimator
    #error_rate_reduction = np.sum(np.abs(base_estimator_predictions - y_train) * sample_weights)
    error_rate_reduction = np.sum(np.abs(base_estimator_predictions - y_train))
    error = np.abs(base_estimator_predictions - y_train)
    error_values = error.values.tolist()
    # Update the total error rate reduction
    total_error_reduction += error_rate_reduction
    decreased_error = []
    increased_error = []
    increased_error_sum=[]
    for ind, value in enumerate(error_values):
        weights = best_adaboost_model.estimator_errors_[i] * error_values[ind]
        features_weight[value] = weights
        print("lenght of feature weight", len(features_weight))
        #print ("first feature of first ensable", features_weight, "i = ", i, "ind", ind)
        if error_values[ind] <= error_list[ind]:
            decreased_error.append(error_values[ind])
            error_list[ind] = error_values[ind]
            good_estimator.append(estimator)
        elif error_values[ind] > error_list[ind]:
            increased_error.append(error_values[i]*sample_weights)
            bad_estimator.append(estimator)
        #feature_each_weight = error_values/np.sum(error_values)
        #print("each feature_ weight", feature_each_weight)
    all_error_values_sum = np.sum(error_values)
    print("lenght of feature weight", len(features_weight))
    print(all_error_values_sum, " estimator error = " , best_adaboost_model.estimator_errors_[i], "combined = " , all_error_values_sum* best_adaboost_model.estimator_errors_[i], "for each", (all_error_values_sum* best_adaboost_model.estimator_errors_[i])/len(error_values) )

    increased_error_sum= (np.sum(increased_error))/len(error_values)
    print(((1-increased_error_sum)/increased_error_sum))
    Lambda.append(1/2 * np.log( ((1-increased_error_sum)/increased_error_sum)))
    #print(estimator, " <= estimator ",Lambda,"size increased error", len(increased_error), "size decreased error", len(decreased_error), 'increaded_error_sum', increased_error_sum, 'lenght of all error values', len(error_values))
    print( " increaed sum =  ",increased_error_sum, "LAMBDA", Lambda)
    if estimator in bad_estimator:
        sample_weights *= np.exp(Lambda)
        print ("sameple weight", sample_weights)
    elif estimator in good_estimator:
        sample_weights *= np.exp(-Lambda)
    # Update the sample weights based on the performance of this estimator
        #sample_weights *= np.exp(-error_rate_reduction)
    # Normalize sample weights to sum to 1
    sample_weights /= np.sum(sample_weights)
    # Analyze the structure of the base estimator (e.g., decision tree) to determine which features were used
    feature_indices = estimator.tree_.feature
    used_features = np.unique(feature_indices[feature_indices != -2])# -2 represents unused features
    # Append feature_index and error_rate_reduction as a tuple to the list
    #feature_error_pairs.extend([(feature_index, error_rate_reduction) for feature_index in used_features])
    feature_error_pairs.extend([(feature_index, sample_weights) for feature_index in used_features])

# Sort the feature_error_pairs by feature_index
feature_error_pairs.sort(key=lambda x: x[0])
print(sample_weights)
# Accumulate the error rate reductions in the order of sorted feature indices
for feature_index, error_rate_reduction in feature_error_pairs:
    feature_weights[feature_index] += error_rate_reduction
# Normalize feature weights if needed
feature_weights /= total_error_reduction
print(feature_weights)

feature_name = X.columns.tolist()

import shap
for estimator in best_adaboost_model.estimators_:
    print(best_adaboost_model.loss)
    explainer = shap.Explainer(estimator, X_train)
    shap_values = explainer(X_test)
    print(shap_values)
    if estimator in bad_estimator:
        sample_weights *= np.exp(Lambda)
        print ("sameple weight", sample_weights)
    elif estimator in good_estimator:
        sample_weights *= np.exp(-Lambda)


sample_weights /= np.sum(sample_weights)
print (sample_weights)

#######################

# Initialize an array to store feature weights
feature_weights = np.zeros(len(features))  # n_features is the number of features in your dataset

# Create a list to store tuples of (feature_index, error_rate_reduction)
feature_error_pairs = []

# Iterate through each base estimator in the AdaBoostRegressor ensemble
for i, estimator in enumerate(best_adaboost_model.estimators_):
    # Get the predictions of the base estimator on the training data
    base_estimator_predictions = estimator.predict(X_train)

    # Calculate the error values for this estimator
    error = np.abs(base_estimator_predictions - y_train)
    error_values = error.values.tolist()

    for ind, value in enumerate(error_values):
        weights = best_adaboost_model.estimator_errors_[i] * error_values[ind]
        feature_index = ind  # Assuming feature_index corresponds to ind
        feature_error_pairs.append((feature_index, weights))

# Sort the feature_error_pairs by feature_index
feature_error_pairs.sort(key=lambda x: x[0])

# Accumulate the error values in the order of sorted feature indices
total_error_value = sum(weight for _, weight in feature_error_pairs)

# Create a dictionary to store feature weights by feature name
feature_weights_dict = {feature: 0.0 for feature in features}
print(len(feature_error_pairs))
# Calculate and assign feature weights based on error values
for feature_index, weight in feature_error_pairs:
    # Normalize the weight to create feature weights
    feature_weight = weight / total_error_value
    feature_name = features[feature_index]  # Get the feature name
    feature_weights_dict[feature_name] = feature_weight

# Now, you have a dictionary where feature names are keys, and their corresponding weights are values
# You can easily access the feature weights by their names in this dictionary
print("Feature Weights:")
for feature_name, weight in feature_weights_dict.items():
    print(f"{feature_name}: {weight:.6f}")

######
# Initialize an array to store feature weights
feature_weights = np.zeros(len(features))  # n_features is the number of features in your dataset

# Create a list to store tuples of (feature_name, error_rate_reduction)
feature_error_pairs = []
error_lists = []
error = []
# Iterate through each base estimator in the AdaBoostRegressor ensemble
for i, estimator in enumerate(best_adaboost_model.estimators_):
    # Get the predictions of the base estimator on the training data
    base_estimator_predictions = estimator.predict(X_train)
    # Calculate the error values for this estimator
    error.append(np.abs(base_estimator_predictions - y_train))
    #error_values = error.values.tolist()
estimator_error_list = []

print(len(error[0]))
print(error)
for ind, value in enumerate(error):
    #print (error[ind], 'ind', ind)
    weights = best_adaboost_model.estimator_errors_[ind] * error[ind]
    feature_name = features[ind]  # Use the feature name as the key
    feature_error_pairs.append((feature_name, weights))
# Create a dictionary to store feature weights by feature name
feature_weights_dict = {feature: 0.0 for feature in features}
print(feature_error_pairs)
# Calculate and assign feature weights based on error values
for feature_name, weight in feature_error_pairs:
    # Normalize the weight to create feature weights
    feature_weights_dict[feature_name] += weight

# Now, you have a dictionary where feature names are keys, and their corresponding weights are values
# You can easily access the feature weights by their names in this dictionary
print("Feature Weights:")
for feature_name, weight in feature_weights_dict.items():
    print(f"{feature_name}: {weight:.6f}")
'''
######

sum_weight = []
feature_error_pairs = []
feature_name = features.tolist()
# Initialize an array to store feature weights
feature_weights = np.zeros(len(features))  # n_features is the number of features in your dataset
#feature_weights = [0.0] * feature_name
# Initialize a variable to keep track of the total error reduction
total_error_reduction = 0.0
sample_weights = np.ones(len(X_train)) / len(X_train)
# Iterate through each base estimator in the AdaBoostRegressor ensemble
for i, estimator in enumerate(best_adaboost_model.estimators_):
    # Get the predictions of the base estimator on the training data
    base_estimator_predictions = estimator.predict(X_train)
    #print (base_estimator_predictions)
    # Calculate the error rate reduction due to this base estimator
    #error_rate_reduction = np.sum(np.abs(base_estimator_predictions - y_train) * sample_weights)
    error_rate_reduction = np.sum(np.abs(base_estimator_predictions - y_train) * best_adaboost_model.estimator_errors_[i])
    #print(error_rate_reduction)
    # Update the total error rate reduction
    total_error_reduction += error_rate_reduction
    # Update the sample weights based on the performance of this estimator
    sample_weights *= np.exp(-error_rate_reduction)
    # Normalize sample weights to sum to 1
    sample_weights /= np.sum(sample_weights)
    # Analyze the structure of the base estimator (e.g., decision tree) to determine which features were used
    feature_indices = estimator.tree_.feature
    used_features = np.unique(feature_indices[feature_indices != -2])# -2 represents unused features
    # Append feature_index and error_rate_reduction as a tuple to the list
    feature_error_pairs.extend([(feature_index, error_rate_reduction) for feature_index in used_features])
# Sort the feature_error_pairs by feature_index
feature_error_pairs.sort(key=lambda x: x[0])
# Accumulate the error rate reductions in the order of sorted feature indices
for feature_index, error_rate_reduction in feature_error_pairs:
    feature_weights[feature_index] += error_rate_reduction
    # Update the feature weights based on the features used and their error rate reduction
# Sort the feature_error_pairs by feature_index
feature_error_pairs.sort(key=lambda x: x[0])
#print(feature_weights)
#print(sample_weights)
#print(total_error_reduction)
# Normalize feature weights if needed
#feature_weights /= total_error_reduction
sum_weight = sum(feature_weights)
#print(sum_weight)
feature_weights/=sum_weight
#print(feature_weights)


#print(feature_name)
for i, weight in enumerate(feature_weights):
    print(i, "name", feature_name[i], "weigh", weight)
# Create a DataFrame for plotting
importance_df_ada = pd.DataFrame({
    'Feature': range(len(feature_weights)),  # Use feature names or indices as labels
    'Ada Boosting Importance': feature_weights
})
# Sort the DataFrame by importance (you might want to sort it differently)
importance_df_ada = importance_df_ada.sort_values(by='Ada Boosting Importance', ascending=False)
# Create a bar plot
plt.figure(figsize=(10, 6))  # Adjust the figure size as needed
ax= sns.barplot(data=importance_df_ada,y='Feature',x='Ada Boosting Importance', orient= 'h', palette= 'Spectral')
# Add annotations to the bars
for index, row in importance_df_ada.iterrows():
    plt.text(row['Ada Boosting Importance'], index, f'{row["Ada Boosting Importance"]:.3f}', va='center')
# Customize the plot as needed (titles, labels, etc.)
plt.title('Model Feature Weight')
plt.xlabel('Ada Boosting Regression')
plt.ylabel('Feature')
ax.set_yticklabels(feature_name)
# Show the plot
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/control_multi_regressor_models_after_hyper_parameters_feature_weights_BMI.pdf")



############################


# Get feature importances from the models
rf_feature_importances = best_rf_model.feature_importances_
gb_feature_importances = best_gb_model.feature_importances_
xgb_feature_importances = best_xgb_model.feature_importances_  # this is not includeable
adaboost_feature_importances = best_adaboost_model.feature_importances_  # This is not do-able
#voting_feature_importnace = voting_model.feature_importance_ # This is not do-able


# Create a DataFrame to hold feature importances
importance_df = pd.DataFrame({
    'Feature': features,  # Replace with your feature names
    'Random Forest Importance': rf_feature_importances,
    'Gradient Boosting Importance': gb_feature_importances,
    'XG Boosting Importance': xgb_feature_importances,
    'Ada Boosting Importance': adaboost_feature_importances
})
# Sort the DataFrame by importance
#importance_df = importance_df.sort_values(by=['Random Forest Importance'], ascending=False)
importance_df_gb = importance_df.sort_values(by=['Gradient Boosting Importance'], ascending=False)
# Sort for XGBoost Regressor
importance_df_xgb = importance_df.sort_values(by=['XG Boosting Importance'], ascending=False)
# ort for AdaBoost Regressor
importance_df_ada = importance_df.sort_values(by=['Ada Boosting Importance'], ascending=False)
print ("importance_df_ada",importance_df_ada)
# Sort for Random Forest Regressor
importance_df_rf = importance_df.sort_values(by=['Random Forest Importance'], ascending=False)

#print(importance_df_ada)
# Function to add annotations at the tip of each bar
def add_annotations(ax, values):
    for index, value in enumerate(values):
        ax.text(value + 0.005, index, f'{value:.3f}', va='center', fontsize=10)

fig, axes = plt.subplots(2,2, figsize=(15,10))
sns.barplot(x='Random Forest Importance', y='Feature', data=importance_df_rf, ax=axes[0,0])
axes[0,0].set_title('Feature Importance from Random Forest')
add_annotations(axes[0, 0], importance_df_rf['Random Forest Importance'])

sns.barplot(x='Gradient Boosting Importance', y='Feature', data=importance_df_gb, ax=axes[0,1])
axes[0,1].set_title('Feature Importance from Gradient Boosting')
add_annotations(axes[0,1], importance_df_gb['Gradient Boosting Importance'])

sns.barplot(x='XG Boosting Importance', y='Feature', data=importance_df_xgb, ax=axes[1,0])
axes[1,0].set_title('Feature Importance from XG Boosting')
add_annotations(axes[1,0], importance_df_xgb['XG Boosting Importance'])

sns.barplot(x='Ada Boosting Importance', y='Feature', data=importance_df_ada, ax=axes[1,1])
axes[1,1].set_title('Feature Importance from Ada Boosting')
add_annotations(axes[1,1], importance_df_ada['Ada Boosting Importance'])
plt.tight_layout()
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/control_multi_regressor_models_after_hyper_parameters_feature_importance_BMI.pdf")


'''
######### Cross validation
############### Cross Validation DONE without selected features ################

models = [best_rf_model, best_gb_model, best_adaboost_model, best_xgb_model]
model_names = ['Random Forest', 'Gradient Boosting', 'AdaBoost', 'XGBoost']

# Initialize lists to store cross-validation scores for each model
cross_val_scores = []

# Perform k-fold cross-validation for each model
kf = KFold(n_splits=20, shuffle=True, random_state=42)

for model in models:
    scores = cross_val_score(model, X_train, y_train, cv=kf, scoring='neg_mean_squared_error')
    mse_scores = -scores
    cross_val_scores.append(mse_scores)
# Create a line plot to visualize cross-validation results
plt.figure(figsize=(12, 6))
for i, scores in enumerate(cross_val_scores):
    plt.plot(scores, label=model_names[i])
plt.title('Cross-Validation Results for Regression Models')
plt.xlabel('Fold')
plt.ylabel('(-)Mean Squared Error')
plt.legend()
plt.show()

'''

################### Cross Validation  with Feature Selection #############

models = [best_rf_model, best_gb_model, best_adaboost_model, best_xgb_model]

from sklearn.feature_selection import RFE
# Initialize an empty dictionary to store selected features for each model
selected_features_dict = {}

# Perform RFE feature selection for each model
for model in models:
    rfe = RFE(model, n_features_to_select=5)
    rfe.fit(X_train, y_train)
    selected_features = X.columns[rfe.support_]
    selected_features_dict[type(model).__name__] = selected_features
# Print the selected features for each model
for model_name, features in selected_features_dict.items():
    print(f"Selected features for {model_name}:")
    print(features)
print(selected_features_dict)

model_names = ['RandomForestRegressor', 'GradientBoostingRegressor', 'AdaBoostRegressor', 'XGBRegressor']
# Initialize lists to store cross-validation scores for each model
cross_val_scores = []
# Perform k-fold cross-validation for each model with selected features
kf = KFold(n_splits=15, shuffle=True, random_state=42)
# Iterate through models
for model, model_name in zip(models, model_names):
    # Extract selected features for the current model
    selected_features = selected_features_dict.get(model_name, [])  # Replace [] with your default features if needed
    # Use the selected features for cross-validation
    #print(selected_features, model_name)
    #print("hi")
    #X_selected = X_train[selected_features] # Assuming X is your original feature matrix
    X_selected_unscaled = X_train_unscaled[selected_features]
    X_selected = scaler.fit_transform(X_selected_unscaled)
    #print(X_selected.shape, y_train.shape)
    scores = -(cross_val_score(model, X_selected, y_train, cv=kf, scoring='neg_mean_squared_error')) # neg_mean_squared_error #explained_variance
    #print(scores)
    #mse_scores = -scores
    mse_scores= (np.sqrt(scores))
    cross_val_scores.append(mse_scores)

# Create a line plot to visualize cross-validation results with selected features
plt.figure(figsize=(12, 6))
for i, scores in enumerate(cross_val_scores):
    plt.plot(scores, label=model_names[i])
plt.title('Cross-Validation Results for Regression Models with Selected Features')
plt.xlabel('Fold')
#plt.ylabel(r'$R^2$')
plt.ylabel('(RMSE)')
plt.legend()
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/control_multi_regressor_models_after_hyper_parameters_cross_Validation_with_feature_importance_BMI.pdf")



                    ########## Validation curve  NOT DONE ###########
'''
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import validation_curve

# Define the range of hyperparameter values you want to test (e.g., tree depth)
param_range = np.arange(1, 21)

# Create a list of models and model names
models = [best_rf_model, best_gb_model, best_adaboost_model, best_xgb_model]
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
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/control_multi_regressor_BMI_after_hyper_parameters_performance_validation_curve.pdf")
'''



################################## ## Shap, Residual,


import shap
import matplotlib.pyplot as plt
# Initialize the shap explainer
'''
explainer = shap.Explainer(best_rf_model.predict, X_test) #1
shap_values = explainer(X_test) # 2
# Assuming shap_values is your SHAP values object
shap_values_abs = np.abs(shap_values.values)
# Sort feature indices by the sum of absolute SHAP values (ascending order)
sorted_feature_indices = np.argsort(shap_values_abs.sum(axis=0))
# Get the corresponding feature names
feature_names = X.columns  # Assuming X is your DataFrame with feature names
sorted_feature_names = feature_names[sorted_feature_indices]
# Create the SHAP summary plot with sorted features
shap.summary_plot(shap_values, plot_type='layered_violin', feature_names=sorted_feature_names)
# Show the plot
plt.show()
'''
#######
# Function to generate and save SHAP summary plot for a model
def generate_shap_summary_plot(model, X, x, output_filename):
    # Initialize the SHAP explainer
    explainer = shap.Explainer(model.predict, x)
    shap_values = explainer(x)
    # Calculate absolute SHAP values and sort feature indices
    shap_values_abs = np.abs(shap_values.values)
    sorted_feature_indices = np.argsort(shap_values_abs.sum(axis=0))
    # Get the corresponding feature names
    feature_names = X.columns
    # Sort feature names based on sorted indices
    sorted_feature_names = feature_names[sorted_feature_indices]
    # Create the SHAP summary plot with sorted features
    shap.summary_plot(shap_values, plot_type='layered_violin', feature_names=sorted_feature_names)
    # Save the plot as an image
    plt.savefig(output_filename, bbox_inches='tight')
    plt.close()


# Assuming you have models named best_rf_model, voting_model, best_adaboost_model, best_xgb_model, best_gb_model
# and corresponding datasets X_test_rf, X_test_voting, X_test_adaboost, X_test_xgb, X_test_gb
generate_shap_summary_plot(best_rf_model, X, X_test, '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/control_multi_regressor_BMI_after_hyperparameter_shap_summary_rf.pdf')
generate_shap_summary_plot(voting_model, X, X_test, '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/control_multi_regressor_BMI_after_hyperparameter_shap_summary_voting.pdf')
generate_shap_summary_plot(best_adaboost_model, X, X_test, '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/control_multi_regressor_BMI_after_hyperparameter_shap_summary_adaboost.pdf')
generate_shap_summary_plot(best_xgb_model, X, X_test, '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/control_multi_regressor_BMI_after_hyperparameter_shap_summary_xgb.pdf')
generate_shap_summary_plot(best_gb_model, X, X_test, '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/control_multi_regressor_BMI_after_hyperparameter_shap_summary_gb.pdf')
