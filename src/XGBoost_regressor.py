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
dataa = (data11_.replace(0,constant))
from sklearn.model_selection import KFold, cross_val_score

'''
import seaborn as sns
plt.sns.pairplot(dataa)
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/After_transformation_control_plots.pdf")


plt.sns.pairplot(dataa, diag_kind = 'kde')
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/diag_kind_after_transformation_control_plots.pdf")
'''

features = [
    'BMI',
    'EDE-Q',
    'serotonin',
    'dopamine',
    'kynurenine',
    'hydroxytryptophan',
    'GABA',
    'tyramine',
    'Akkermansia',
    'Alistipes',
    'Anaerostipes',
    'Bacteroides',
    'Barnesiella',
    'Bifidobacterium',
    'Dialister',
    'Erysipelatoclostridium',
    'Eubacterium',
    'Lachnoclostridium',
    'Oscillibacter',
    'Parabacteroides',
    'Prevotella',
    'Ruminiclostridium',
    'Ruminococcus'
]

dataa = dataa[features]
#power = PowerTransformer(method='yeo-johnson', standardize=True)
#data = pd.DataFrame(power.fit_transform(dataa), columns=dataa.columns)
#X = data.drop('BMI', axis= 1)
#y = data['BMI']
'''
# Create a transformer for the features
feature_transformer = PowerTransformer(method='yeo-johnson', standardize=True)
# Excluding the target from the dataset to transform the features
X = pd.DataFrame(feature_transformer.fit_transform(dataa.drop('BMI', axis=1)),
                 columns=dataa.drop('BMI', axis=1).columns)
# Create a transformer for the target
target_transformer = PowerTransformer(method='yeo-johnson', standardize=True)
y = target_transformer.fit_transform(dataa[['BMI']]).ravel()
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
xgb_param_dist = {
    'n_estimators': [30, 40, 50, 60, 70, 80, 90, 100],
    'max_depth': np.arange(10),
    'min_child_weight': np.arange(10),
    'learning_rate': np.linspace(0.035, 0.5, 1000),
    'subsample': [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    'gamma': np.linspace(0, 1, 5),
    'reg_alpha': [0.0001, 0.001, 0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 1, 5, 10, 50, 100],
    'reg_lambda': [0.000001, 0.00001, 0.0001, 0.001, 0.01, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000, 10000],
    'booster': ['gbtree', 'dart'],
    'eval_metric': ['rmse', 'mae', 'mape'],
    'objective': ['reg:squarederror']
}
model = XGBRegressor()
grid_search = skopt.BayesSearchCV(model, xgb_param_dist, cv=LeaveOneOut(), n_iter=10, scoring='neg_mean_squared_error',random_state=42, return_train_score=True)
grid_search.fit(X, y)
# Best hyperparameters found
print("Best hyperparameters:", grid_search.best_params_)
# Now, let's check model performance for training and test samples using the best model
best_model = grid_search.best_estimator_
mse_scores_xgb = []
exp_var = []
all_true_values = []
all_predicted_values = []
training_errors = []  # For storing training errors
mse_scores_train = []
mse_scores_test = []
r2_scores_train = []
r2_scores_test = []
exp_var_train = []
exp_var_test = []
loo = LeaveOneOut()
kf = KFold(n_splits=10, shuffle=True, random_state=42)
for train_idx, test_idx in loo.split(X):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    best_model.fit(X_train, y_train)
    y_pred = best_model.predict(X_test)
    mse_scores_xgb.append(mean_squared_error(y_test, y_pred))
    exp_var.append(explained_variance_score(y_test, y_pred))
    y_train_pred = best_model.predict(X_train)  # Predicting on training set
    # Collecting training metrics
    mse_scores_train.append(mean_squared_error(y_train, y_train_pred))
    exp_var_train.append(explained_variance_score(y_train, y_train_pred))

    # Collecting test metrics
    mse_scores_test.append(mean_squared_error(y_test, y_pred))
    all_true_values.append(y_test[0])  # as in LOO there is only one test sample
    all_predicted_values.append(y_pred[0])

agg_r2 = r2_score(all_true_values, all_predicted_values)
print("Aggregated R^2 Score (test):", agg_r2)
print(f"Average MSE for XGBoost (test): {np.mean(mse_scores_test):.4f}")
print(f"Average Explained Variance for XGBoost (test): {np.mean(exp_var_test):.4f}")
print('\n')
print(f"Average MSE for XGBoost (train): {np.mean(mse_scores_train):.4f}")
print(f"Average Explained Variance for XGBoost (train): {np.mean(exp_var_train):.4f}")

mse_avg_xgb = np.mean(mse_scores_xgb)
exp_var_mean = np.mean(exp_var)
avg_training_error = np.mean(training_errors)  # Average training error
print(f"Average MSE for XGBoost (test): {mse_avg_xgb:.4f}")
print(f"Average exp-variance for XGBoost (test): {exp_var_mean:.4f}")
print(f"Average MSE for XGBoost (train): {avg_training_error:.4f}")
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

import statsmodels.api as sm
import pandas as pd
X = sm.add_constant(X)
model = sm.OLS(y,X).fit()
print(model.summary())


'''
vif_data = pd.DataFrame()
vif_data["Variable"] = X.columns
vif_data["VIF"] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
print(vif_data)
'''

loo = LeaveOneOut()
# Set up KFold cross-validation
kf = KFold(n_splits=10, shuffle=True, random_state=42)
# Placeholder for results
all_best_params = []
all_best_scores = []
for train_index, test_index in loo.split(X):
    # Split the data
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y[train_index], y[test_index]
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
        'reg_lambda': [0.000001, 0.00001, 0.0001, 0.001, 0.01, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000, 10000],
        'booster': ['gbtree', 'dart'],
        'eval_metric': ['rmse', 'mae', 'mape'],
        'objective': ['reg:squarederror']
    }
    model = XGBRegressor()
    grid_search = skopt.BayesSearchCV(model, xgb_param_dist, cv=5, n_iter=10, scoring='neg_mean_squared_error', random_state=42 ,return_train_score=True)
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




#####################

'''
from sklearn.preprocessing import PolynomialFeatures
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)
'''


from pygam import LinearGAM, s, f
# Set up the terms
terms = s(0)
for i in range(1, X.shape[1]):
    terms += s(i)
# Fit the model
gam = LinearGAM(terms).fit(X, y)
# Summary of the model
print(gam.summary())
# Predict with the model
predictions = gam.predict(X)
# You can also visualize the relationship of each feature with the target
import matplotlib.pyplot as plt

for i, term in enumerate(gam.terms):
    if term.isintercept:
        continue
    XX = gam.generate_X_grid(term=i)
    pdep, confi = gam.partial_dependence(term=i, X=XX, width=0.95)
    plt.figure()
    plt.plot(XX[:, term.feature], pdep)
    plt.plot(XX[:, term.feature], confi, c='r', ls='--')
    plt.title(f"Feature {i}")  # Change this if you have feature names
    plt.show()








#X_train, X_test, y_train, y_test= train_test_split(X,y,test_size=0.2,random_state=42)
xgb_param_dist = {
    'n_estimators': [10, 30, 50, 70, 100],
    'max_depth': np.arange(1, 6),
    'min_child_weight': np.arange(1, 6),
    'learning_rate': np.logspace(-3, -1, 5),
    'subsample': [0.7, 0.8, 0.9, 1.0],
    'gamma': np.linspace(0, 0.3, 4),
    'reg_alpha': np.logspace(-4, 0, 10),
    'reg_lambda': np.logspace(-4, 0, 10),
    'booster': ['gbtree', 'dart'],
    'eval_metric': ['rmse', 'mae'],
    'objective': ['reg:squarederror']
}
model = XGBRegressor()
#grid_search = skopt.BayesSearchCV(model, xgb_param_dist, cv=5, n_iter = 10, scoring='neg_mean_squared_error',random_state=42)
kf = KFold(n_splits=5, shuffle=True, random_state=42)
grid_search = skopt.BayesSearchCV(model, xgb_param_dist, cv=kf, n_iter = 10, scoring='neg_mean_squared_error',random_state=42)
grid_search.fit(X_train, y_train)
print(f"Best parameters: {grid_search.best_params_}")
# Now instead of doing a single train-test split, you'll evaluate model performance across the different folds:
#model = XGBRegressor(**grid_search.best_params_)  # Usin best parameters from your grid search
# Evaluate model performance using negative mean squared error as a metric across the different folds
#cv_scores = cross_val_score(model, X, y, cv=kf, scoring='neg_mean_squared_error')
# Since we're using negative MSE, we'll multiply by -1 to get the positive values and then take the square root to get RMSE
#rmse_scores = np.sqrt(-cv_scores)
#print(f"Cross-validated RMSE scores across folds: {rmse_scores}")
#print(f"Mean RMSE: {rmse_scores.mean()}")
#print(f"Standard Deviation of RMSE: {rmse_scores.std()}")
best_xgb = grid_search.best_estimator_
# Predicting on the test set
y_pred = best_xgb.predict(X_test)
# Inverse-transform the predictions and actual y values
y_pred_original = target_transformer.inverse_transform(y_pred.reshape(-1, 1)).ravel()
y_test_original = target_transformer.inverse_transform(y_test.reshape(-1, 1)).ravel()
# Calculating the MSE in the original space
mse_original = mean_squared_error(y_test_original, y_pred_original)
rsquare_original = r2_score(y_test_original, y_pred_original)
explained_varaince_original = explained_variance_score(y_test_original, y_pred_original)
print(f"Mean Squared Error on Test set (Original Space): {mse_original}")
print(f"R Squared on Test set (Original Space): {rsquare_original}")
print(f"explained_varaince_original Test set (Original Space): {explained_varaince_original}")
print("*" * 50)
# For the training set:
y_train_pred = best_xgb.predict(X_train)
y_train_pred_original = target_transformer.inverse_transform(y_train_pred.reshape(-1, 1)).ravel()
y_train_original = target_transformer.inverse_transform(y_train.reshape(-1, 1)).ravel()
rsquare_train_original = r2_score(y_train_original, y_train_pred_original)
exaplained_train_original = explained_variance_score(y_train_original, y_train_pred_original)
print(f"R Squared for Training set (Original Space): {rsquare_train_original}")
print(f"Explained variance for Training set (Original Space): {exaplained_train_original}")





import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
# Parameters
mean = 0
std_dev = 1
# Generate values for the x-axis (intercepts)
x = np.linspace(mean - 4*std_dev, mean + 4*std_dev, 100)
# Generate corresponding y values based on the normal distribution
y = norm.pdf(x, mean, std_dev)
# Plotting
plt.figure(figsize=(8, 6))
plt.plot(x, y, lw=2)
plt.title('Distribution of Intercepts for the Population')
plt.xlabel('Intercept Value')
plt.ylabel('Probability Density')
plt.grid(True)
plt.axvline(mean, color='r', linestyle='--', lw=1.5)
plt.text(mean, 0.01, 'Mean = {}'.format(mean), bbox=dict(facecolor='white'))
plt.fill_between(x, y, where=((x >= mean - std_dev) & (x <= mean + std_dev)), color='gray', alpha=0.5)
plt.show()








import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, explained_variance_score
from xgboost import XGBRegressor
import skopt

import pandas as pd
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
data = data11.drop(66)
len(data)# Assuming 'data' is your dataframe and 'BMI' is your target column
X = data.drop('BMI', axis=1)
y = data['BMI']
# Create bins for the target variable
#bins = np.linspace(y.min(), y.max(), 6)  # Adjust the number of bins as needed
#y_binned = np.digitize(y, bins)

labels, bins = pd.qcut(y, 5, retbins=True, duplicates='drop')
bins[-1] += 1e-10  # Add a tiny value to the last bin edge
y_binned = np.digitize(y, bins)
for i in range(1, len(bins) + 1):
    count = sum(y_binned == i)
    print(f"Bin {i} has {count} samples")

X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, stratify=y_binned, random_state=42)
# Split train into further train and validation (if you need validation)
y_temp_binned = np.digitize(y_temp, bins)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, stratify=y_temp_binned, random_state=42)

xgb_param_dist = {
    'n_estimators': [10, 30, 50, 70, 100],
    'max_depth': np.arange(1, 6),
    'min_child_weight': np.arange(1, 6),
    'learning_rate': np.logspace(-3, -1, 5),
    'subsample': [0.7, 0.8, 0.9, 1.0],
    'gamma': np.linspace(0, 0.3, 4),
    'reg_alpha': np.logspace(-4, 0, 10),
    'reg_lambda': np.logspace(-4, 0, 10),
    'booster': ['gbtree', 'dart'],
    'eval_metric': ['rmse', 'mae'],
    'objective': ['reg:squarederror']
}
model = XGBRegressor()
grid_search = skopt.BayesSearchCV(model, xgb_param_dist, cv=5, n_iter=20, scoring='neg_mean_squared_error', random_state=42)
grid_search.fit(X_train, y_train)

print(f"Best parameters: {grid_search.best_params_}")
best_xgb = grid_search.best_estimator_
y_pred = best_xgb.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
rsquare = r2_score(y_test, y_pred)
explained_variance = explained_variance_score(y_test, y_pred)

y_pred_train = best_xgb.predict(X_train)
rsquare_train = r2_score(y_train, y_pred_train)
explained_variance_train = explained_variance_score(y_train, y_pred_train)
print(f"Mean Squared Error on Test set: {mse}")
print(f"R Squared Error on Test set: {rsquare}", "explained ", explained_variance)
print(f"R Squared for Training set: {rsquare_train}", "explained variance", explained_variance_train)





def adjusted_r2(r2, n, k):
    return 1 - (1 - r2) * (n - 1) / (n - k - 1)

# Example usage:
r2_value = 0.7  # Replace with your R^2 value
num_observations = 50  # Replace with your number of samples/observations
num_predictors = 25  # Replace with your number of predictors (excluding the intercept)
adj_r2_value = adjusted_r2(r2_value, num_observations, num_predictors)
print(adj_r2_value)



def n_from_r2_and_adjusted_r2(r2, adjusted_r2, k):
    numerator = 2 - r2 + k - k * adjusted_r2 - adjusted_r2
    denominator = 1 - adjusted_r2
    return numerator / denominator

# Example usage:
r2_value = 0.7  # Replace with your R^2 value
adjusted_r2_value = 0.388  # Replace with your Adjusted R^2 value
num_predictors = 15  # Replace with your number of predictors (excluding the intercept)
num_observations = n_from_r2_and_adjusted_r2(r2_value, adjusted_r2_value, num_predictors)
print(num_observations)





