import csv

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
#import warnings
#warnings.filterwarnings("ignore", category=UserWarning)
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import ElasticNet
from skopt import BayesSearchCV


output_directory = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training'
data_group2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T1.txt',sep='\s+')
feature_data_2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')

data2_ = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')

onecolumn = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/one_column_patient1.csv', sep ='\s+')
data2 = pd.concat([onecolumn, feature_data_2], axis='columns')
data11 = pd.concat([data2,  data_group2], axis= 'columns')


from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
constant = 0.0000009
imputer = IterativeImputer(random_state=0)
data11_imputed = imputer.fit_transform(data11)
data11_ = pd.DataFrame(data11_imputed, columns=data11.columns)
dataas = (data11_.replace(0,constant))


from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
#data_scaled = pd.DataFrame(scaler.fit_transform(dataas),columns=dataas.columns)
data_s = pd.DataFrame(scaler.fit_transform(dataas),columns=dataas.columns)

from sklearn.preprocessing import PowerTransformer # Standard and this has 50 percent
scaler = PowerTransformer(method='yeo-johnson')
data_scaled= pd.DataFrame(scaler.fit_transform(data_s), columns=data_s.columns)

from sklearn.preprocessing import MaxAbsScaler # first StandardScaler then this has 48 percent
transformer = MaxAbsScaler()
data_scaled = pd.DataFrame(transformer.fit_transform(data_s), columns=data_s.columns)


from sklearn.preprocessing import MinMaxScaler # Standard and this has like 42 percent
transformer = MinMaxScaler()
data_scaled = pd.DataFrame(transformer.fit_transform(data_s),columns=data_s.columns)

from sklearn.preprocessing import RobustScaler
transformer = RobustScaler()
data_scaled = pd.DataFrame(transformer.fit_transform(data_s), columns=data_s.columns)


mean_vector = np.mean(data_scaled, axis=0)
covariance_matrix = np.cov(data_scaled, rowvar=False)
num_samples = 5000
np.random.seed(42)
multivariate_samples = np.random.multivariate_normal(mean_vector, covariance_matrix, num_samples)
samples_df = pd.DataFrame(multivariate_samples, columns=data_scaled.columns)

list_of_features = samples_df.columns
len(list_of_features)
#X = samples_df.drop(['BMI', 'Barnesiella'], axis= 1)
X = samples_df.drop(['BMI'], axis= 1)
y = samples_df['BMI']

X.to_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Features_ENET_control.csv", index=False)


def plot_aggregated_learning_curve(title, train_sizes, train_scores_mean, train_scores_std, test_scores_mean,
                                   test_scores_std):
    plt.figure(figsize=(10, 6))
    plt.title(title)
    plt.xlabel("Training examples")
    plt.ylabel("Score")
    plt.grid()

    plt.fill_between(train_sizes, train_scores_mean - train_scores_std,
                     train_scores_mean + train_scores_std, alpha=0.1, color="r")
    plt.fill_between(train_sizes, test_scores_mean - test_scores_std,
                     test_scores_mean + test_scores_std, alpha=0.1, color="g")
    plt.plot(train_sizes, train_scores_mean, 'o-', color="r", label="Training score")
    plt.plot(train_sizes, test_scores_mean, 'o-', color="g", label="Cross-validation score")
    plt.legend(loc="best")
    plt.show()

kf = KFold(n_splits=10, shuffle=True, random_state=42) # I think I ran for 5 splits

param_dist = {
'tol':[0.0001, 0.001],
'max_iter':[10000, 25000],
#'alpha':[0.005, 0.0075, 0.01, 0.0125, 0.015],
'alpha':[0.0002,0.0001,0.01 ,0.1],
'l1_ratio': [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8, 0.85, 0.9, 1]
#'l1_ratio': [0.001,0.002,0.003,0.005,0.2,0.3,0.4,0.5,0.6,0.7,0.8, 0.85, 0.9, 1]
}

'''
param_dist = {
    'tol':[0.0001,0.001,0.0015,0.002,0.0025, 0.01, 0.1],
    'max_iter': [400,5000],
    'alpha': [ 1e-5,0.0001, 0.001, 0.01, 0.1, 0.5, 1, 2, 5],
    #'alpha': [1e-10,1e-9,1e-8,1e-07, 1e-06, 1e-05, 0.0001, 0.001, 0.01, 0.1, 0.5, 1, 2, 5],
    #'l1_ratio': np.linspace(0.6, 1, 21)  # This gives values: 0.6, 0.62, 0.64, ..., 1.0
    'l1_ratio': np.linspace(0, 1, 11)
}
'''
from sklearn.model_selection import learning_curve
from skopt.space import Real, Integer
'''
param_dist = {
    'tol': Real(0.0001, 0.1, prior='log-uniform'),
    'max_iter': Integer(300, 5000),
    'alpha': Real(1e-10, 100, prior='log-uniform'),
    'l1_ratio': Real(0.001, 1)  # This is a continuous range between 0 and 1
}
'''
from sklearn.pipeline import Pipeline
fold_results = []
train_sizes_all = []
train_scores_all = []
test_scores_all = []
train_scores_all = np.array([])
test_scores_all = np.array([])
train_sizes_list = []

for train_index, test_index in kf.split(X):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]
    y_train_scaled = y_train
    # Scale the target variable for training set and keep the transformer
    #y_scaler = StandardScaler()
    #y_train_scaled = y_scaler.fit_transform(y_train.values.reshape(-1, 1)).ravel()
    pipeline = Pipeline([
        #('scaler', StandardScaler()),
        ('en', ElasticNet()) # adding here iteration are useless as they will be overridden to the one mentioned in param_dist
    ])
    param_dist_pipeline = {'en__' + key: value for key, value in param_dist.items()}
    random_search = BayesSearchCV(
        pipeline,
        search_spaces=param_dist_pipeline,
        n_iter=20,
        scoring='neg_mean_squared_error',
        refit=True,
        cv=10,
        n_jobs=-1,
        random_state=42
    )
    train_sizes, train_scores, test_scores = learning_curve(
        pipeline, X_train, y_train, cv=10,
        train_sizes=np.linspace(0.1, 1.0, 10),
        scoring='neg_mean_squared_error', n_jobs=-1
    )
    #train_sizes_all = train_sizes
    #train_scores_all.append(train_scores)
    #test_scores_all.append(test_scores)

    train_sizes_all = train_sizes
    if train_scores_all.size == 0:
        train_scores_all = train_scores
        test_scores_all = test_scores
    else:
        train_scores_all = np.vstack((train_scores_all, train_scores))
        test_scores_all = np.vstack((test_scores_all, test_scores))
    train_sizes_list.append(train_sizes)

    random_search.fit(X_train, y_train_scaled)
    y_pred_train_scaled = random_search.predict(X_train)
    #y_pred_train_original = y_scaler.inverse_transform(y_pred_train_scaled.reshape(-1, 1)).ravel()

    # Transform y_test using the transformer fitted on y_train
    #y_test_scaled = y_scaler.transform(y_test.values.reshape(-1, 1)).ravel()
    y_pred_test_scaled = random_search.predict(X_test)
    #y_pred_test_original = y_scaler.inverse_transform(y_pred_test_scaled.reshape(-1, 1)).ravel()

    # Compute metrics for the train set
    train_r2_scaled = r2_score(y_train_scaled, y_pred_train_scaled)
    train_mse_scaled = mean_squared_error(y_train_scaled, y_pred_train_scaled)
    train_ev_scaled = explained_variance_score(y_train_scaled, y_pred_train_scaled)

    # Compute metrics for the test set
    test_r2_scaled = r2_score(y_test, y_pred_test_scaled)
    test_mse_scaled = mean_squared_error(y_test, y_pred_test_scaled)
    test_ev_scaled = explained_variance_score(y_test, y_pred_test_scaled)
    '''
    results = {
        "best_params": random_search.best_params_,
        "train_r2_scaled": r2_score(y_train_scaled, y_pred_train_scaled),
        "train_mse_scaled": mean_squared_error(y_train_scaled, y_pred_train_scaled),
        "train_ev_scaled": explained_variance_score(y_train_scaled, y_pred_train_scaled),
        "test_r2_scaled": test_r2_scaled,
        "test_mse_scaled": test_mse_scaled,
        "test_ev_scaled": test_ev_scaled,
    }
    '''
    results = {
        "best_params": random_search.best_params_,
        "train_r2_scaled": train_r2_scaled,
        "train_mse_scaled": train_mse_scaled,
        "train_ev_scaled": train_ev_scaled,
        "test_r2_scaled": test_r2_scaled,
        "test_mse_scaled": test_mse_scaled,
        "test_ev_scaled": test_ev_scaled,
    }
    fold_results.append(results)


unique_sizes = {tuple(ts) for ts in train_sizes_list}
if len(unique_sizes) == 1:
    train_sizes_all = train_sizes_list[0]
else:
    # Handle inconsistency - for instance, take the smallest consistent size
    min_size = min([len(ts) for ts in train_sizes_list])
    train_sizes_all = train_sizes_list[0][:min_size]
    train_scores_all = train_scores_all[:, :min_size]
    test_scores_all = test_scores_all[:, :min_size]

# Compute the average (and standard deviation) over all folds
train_scores_mean = np.mean(train_scores_all, axis=0)
train_scores_std = np.std(train_scores_all, axis=0)
test_scores_mean = np.mean(test_scores_all, axis=0)
test_scores_std = np.std(test_scores_all, axis=0)

print(train_sizes_all.shape)
print(train_scores_mean.shape)
print(train_scores_std.shape)
print(test_scores_mean.shape)
print(test_scores_std.shape)

#train_sizes_mean = np.std(train_sizes_all, axis=0)
# Plotting the aggregated learning curve


#title = "Learning Curve (Averaged over all KFold iterations)"
#plot_aggregated_learning_curve(title, train_sizes_all, train_scores_mean, train_scores_std, test_scores_mean, test_scores_std)

# The following code will print the results for each fold:
for idx, fold in enumerate(fold_results, 1):
    print(f"Fold {idx}")
    print("Best Parameters:", fold["best_params"])
    print("Train R^2 (scaled):", fold["train_r2_scaled"])
    print("Train MSE (scaled):", fold["train_mse_scaled"])
    print("Train Exp. Variance (scaled):", fold["train_ev_scaled"])
    print("Test R^2 (scaled):", fold["test_r2_scaled"])
    print("Test MSE (scaled):", fold["test_mse_scaled"])
    print("Test Exp. Variance (scaled):", fold["test_ev_scaled"])
    print("\n")

# Calculate mean values
mean_train_r2_scaled = np.mean([fold["train_r2_scaled"] for fold in fold_results])
mean_train_mse_scaled = np.mean([fold["train_mse_scaled"] for fold in fold_results])
mean_train_ev_scaled = np.mean([fold["train_ev_scaled"] for fold in fold_results])
mean_test_r2_scaled = np.mean([fold["test_r2_scaled"] for fold in fold_results])
mean_test_mse_scaled = np.mean([fold["test_mse_scaled"] for fold in fold_results])
mean_test_ev_scaled = np.mean([fold["test_ev_scaled"] for fold in fold_results])

# Display the mean values
print("##### Mean Results Across All Folds #####")
print("Train R^2 (scaled):", mean_train_r2_scaled)
print("Train MSE (scaled):", mean_train_mse_scaled)
print("Train Exp. Variance (scaled):", mean_train_ev_scaled)
print("Test R^2 (scaled):", mean_test_r2_scaled)
print("Test MSE (scaled):", mean_test_mse_scaled)
print("Test Exp. Variance (scaled):", mean_test_ev_scaled)



'''
# Print the results after loop
for idx, fold in enumerate(fold_results, 1):
    print(f"Fold {idx}")
    print("Best Parameters:", fold["best_params"])
    print("Train R^2 (scaled):", fold["train_r2_scaled"])
    print("Train MSE (scaled):", fold["train_mse_scaled"])
    print("Train Exp. Variance (scaled):", fold["train_ev_scaled"])
    print("Test R^2 (scaled):", fold["test_r2_scaled"])
    print("Test MSE (scaled):", fold["test_mse_scaled"])
    print("Test Exp. Varaince (scaled):", fold["test_ev_scaled"])
    print("\n")

# 1. Compute the mean values
mean_train_r2_scaled = np.mean([fold["train_r2_scaled"] for fold in fold_results])
mean_train_mse_scaled = np.mean([fold["train_mse_scaled"] for fold in fold_results])
mean_train_ev_scaled = np.mean([fold["train_ev_scaled"] for fold in fold_results])
mean_test_r2_scaled = np.mean([fold["test_r2_scaled"] for fold in fold_results])
mean_test_mse_scaled = np.mean([fold["test_mse_scaled"] for fold in fold_results])
mean_test_ev_scaled = np.mean([fold["test_ev_scaled"] for fold in fold_results])

# 2. Display the mean values
print("##### Mean Results Across All Folds #####")
print("Train R^2 (scaled):", mean_train_r2_scaled)
print("Train MSE (scaled):", mean_train_mse_scaled)
print("Train Exp. Variance (scaled):", mean_train_ev_scaled)
print("Test R^2 (scaled):", mean_test_r2_scaled)
print("Test MSE (scaled):", mean_test_mse_scaled)
print("Test Exp. Variance (scaled):", mean_test_ev_scaled)
'''


#Found it
print(random_search.best_estimator_)

scores = cross_val_score(random_search.best_estimator_, X, y, cv=10, scoring='neg_mean_squared_error')
print("Validation Mean MSE:", -scores.mean())
print("Standard Deviation:", scores.std())
########
scores_r2 = cross_val_score(random_search.best_estimator_, X, y, cv=10, scoring='r2')
print("Validation Mean R^2:", scores_r2.mean())
print("Standard Deviation:", scores_r2.std())
#######
scores_ev = cross_val_score(random_search.best_estimator_, X, y, cv=10, scoring='explained_variance')
print("Validation Mean Explained Variance:", scores_ev.mean())
print("Standard Deviation:", scores_ev.std())




best_model = random_search.best_estimator_.named_steps['en']
feature_weights = best_model.coef_


import matplotlib.pyplot as plt
import numpy as np

# Create a DataFrame for feature weights
feature_names = X.columns
feature_weights_df = pd.DataFrame({
    'Feature': feature_names,
    'Weight': best_model.coef_  # You should have this from previous steps
}).sort_values(by='Weight', ascending=False)

print("Feature weights  = ", feature_weights_df)

# Generate colors
cmap = plt.get_cmap('coolwarm')
norm = plt.Normalize(feature_weights_df['Weight'].min(), feature_weights_df['Weight'].max())
colors = [cmap(norm(value)) for value in feature_weights_df['Weight']]

# Bar plot
fig, ax = plt.subplots(figsize=(15, 8))
bars = ax.bar(feature_weights_df['Feature'], feature_weights_df['Weight'], color=colors)

# Annotate with the respective values of weights
for bar in bars:
    yval = bar.get_height()
    if yval < 0:  # If the bar is negative, position the annotation below the bar
        ax.text(bar.get_x() + bar.get_width()/2, yval - 0.03,
                 round(yval, 4), ha='center', va='bottom', color='k', rotation=50, fontsize=10)
    else:
        ax.text(bar.get_x() + bar.get_width()/2, yval - 0.1,
                 round(yval, 4), ha='center', va='bottom', color='k', rotation=50, fontsize=10)

ax.set_title('Feature Weights from ElasticNet (Control)', fontsize=20)
ax.set_ylabel('Weight', fontsize=15)
ax.set_xticks(feature_weights_df['Feature'])
ax.set_xticklabels(feature_weights_df['Feature'], rotation=90)
ax.set_xlabel('Microbiomes $&$ Metabolites (Predictors)', fontsize=15)

# Adjusted colorbar
sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
sm.set_array([])
fig.colorbar(sm, ax=ax, orientation='vertical')

plt.tight_layout()
plt.show()
fig.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Elastic_Net_Model_feature_control.pdf")
