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
data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')
#data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_control.txt',sep='\s+')
feature_data_1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
#data1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
onecolumn = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/one_column_control.csv', sep ='\s+')
#data1 = pd.concat([onecolumn, feature_data_1], axis='columns')
data11 = pd.concat([feature_data_1, data_group1], axis= 'columns')


len(feature_data_1.columns)
'''
constant = 0.0000009
data11_ = data11.fillna(constant)
dataas = (data11_.replace(0,constant))

'''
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

#from sklearn.preprocessing import PowerTransformer
#scaler = PowerTransformer(method='yeo-johnson')
#data_scaled= pd.DataFrame(scaler.fit_transform(dataas), columns=dataas.columns)

from sklearn.preprocessing import MaxAbsScaler # first StandardScaler then this
transformer = MaxAbsScaler()
data_scaled = pd.DataFrame(transformer.fit_transform(data_s), columns=data_s.columns)


from sklearn.preprocessing import MinMaxScaler
transformer = MinMaxScaler()
data_scaled = pd.DataFrame(transformer.fit_transform(dataas),columns=dataas.columns)

from sklearn.preprocessing import RobustScaler
transformer = RobustScaler()
data_scaled = pd.DataFrame(transformer.fit_transform(dataas), columns=dataas.columns)

#from sklearn.preprocessing import QuantileTransformer
#transformer = QuantileTransformer(output_distribution='uniform', random_state=42,n_quantiles=10000)
#data_scaled = pd.DataFrame(transformer.fit_transform(data_scaled_old), columns=data_scaled_old.columns)
#data_scaled = pd.DataFrame(transformer.fit_transform(dataas), columns=dataas.columns)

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

len(X)

len(y)
#transpose_X = X.T
X.to_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/k_fold_Features_ENET_control.csv", index=False)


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
#param_dist = {'tol': [1e-3,1e-1], 'max_iter': [300,800], 'lambda_2': [1e-4,10,100,500,800,1000], 'lambda_1': [0.00001,10,100,500,800,1000], 'compute_score': [True], 'alpha_2': [1e-4,10,100,500,800,1000], 'alpha_1': [1e-4,10,100,500,800,1000]}
#param_dist = {'tol': [1e-5,1e-4,1e-3,1e-2,1e-1], 'max_iter': [300,900], 'lambda_2': [1e-6,1e-5,1e-4,1e-3,1e-2,1e-1], 'lambda_1': [1e-6,1e-5,1e-4,1e-3,1e-2,1e-1], 'compute_score': [True], 'alpha_2': [1e-6,1e-5,1e-4,1e-3,1e-2,1e-1], 'alpha_1': [1e-6,1e-5,1e-4,1e-3,1e-2,1e-1]}
#param_dist = {'tol': [0.001, 0.01, 0.1, 0.5], 'max_iter': [300,900], 'lambda_2': [1e-6,1e-5,1e-4,1e-3,1e-2,1e-1], 'lambda_1': [1e-07, 1e-06, 1e-05, 0.0001, 0.001], 'compute_score': [True], 'alpha_2': [1e-07, 1e-06, 1e-05, 0.001, 0.01, 0.1], 'alpha_1': [0.05, 0.1, 0.15]}
param_dist = {
'tol':[0.0001, 0.001],
'max_iter':[1000, 3000],
#'alpha':[0.005, 0.0075, 0.01, 0.0125, 0.015],
'alpha':[0.0002,0.0001,0.001,0.01 ,0.1],
'l1_ratio': [0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.65,0.7,0.75,0.8, 0.85, 0.9,0.95, 1]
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
from skopt import Optimizer

X_main, X_val, y_main, y_val = train_test_split(X, y, test_size=0.1, random_state=42)

X_train_each_fold = []
y_train_each_fold = []
#for train_index, test_index in kf.split(X):
#    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
#    y_train, y_test = y.iloc[train_index], y.iloc[test_index]
for train_index, test_index in kf.split(X_main):
    X_train, X_test = X_main.iloc[train_index], X_main.iloc[test_index]
    y_train, y_test = y_main.iloc[train_index], y_main.iloc[test_index]
    y_train_scaled = y_train

    X_train_each_fold.append(X_train)
    y_train_each_fold.append(y_train_scaled)

    # Scale the target variable for training set and keep the transformer
    #y_scaler = StandardScaler()
    #y_train_scaled = y_scaler.fit_transform(y_train.values.reshape(-1, 1)).ravel()
    pipeline = Pipeline([
        #('scaler', StandardScaler()),
        ('en', ElasticNet()) # adding here iteration are useless as they will be overwritten to the one mentioned in param_dist
    ])
    param_dist_pipeline = {'en__' + key: value for key, value in param_dist.items()}
    random_search = BayesSearchCV(
        pipeline,
        search_spaces=param_dist_pipeline,
        n_iter=30,
        scoring='neg_mean_squared_error',
        refit=True,
        cv=10,
        n_jobs=-1,
        random_state=42
    )
    #train_sizes, train_scores, test_scores = learning_curve(
    #    pipeline, X_train, y_train, cv=5,
    #    train_sizes=np.linspace(0.1, 1.0, 10),
    #    scoring='neg_mean_squared_error', n_jobs=-1
    #)
    #train_sizes_all = train_sizes
    #train_scores_all.append(train_scores)
    #test_scores_all.append(test_scores)

    #train_sizes_all = train_sizes
    #if train_scores_all.size == 0:
    #    train_scores_all = train_scores
    #    test_scores_all = test_scores
    #else:
    #    train_scores_all = np.vstack((train_scores_all, train_scores))
    #    test_scores_all = np.vstack((test_scores_all, test_scores))
    #train_sizes_list.append(train_sizes)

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

'''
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
'''

# Concatenate all X_train sets together
X_train_all_folds = pd.concat(X_train_each_fold, ignore_index=True)
y_train_all_folds = pd.concat(y_train_each_fold, ignore_index=True)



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
selected_modeel = Pipeline(steps=[('en',
                 ElasticNet(alpha=0.0001, l1_ratio=0.1, max_iter=1007,
                            tol=0.0009841751502160277))]) # random_search.best_estimator_





# Creating a list of dictionaries to simulate the fold_results from the provided data

fold_results = [
    {"best_params": {"en__alpha": 0.0002, "en__l1_ratio": 1.0, "en__max_iter": 5172, "en__tol": 9.978357284503543e-05}},
    {"best_params": {"en__alpha": 0.0002, "en__l1_ratio": 1.0, "en__max_iter": 1381, "en__tol": 9.498132726873387e-05}},
    {"best_params": {"en__alpha": 0.0002, "en__l1_ratio": 1.0, "en__max_iter": 6851, "en__tol": 8.923707733386655e-05}},
    {"best_params": {"en__alpha": 0.0002, "en__l1_ratio": 1.0, "en__max_iter": 683, "en__tol": 9.356977025606168e-05}},
    {"best_params": {"en__alpha": 0.0002, "en__l1_ratio": 1.0, "en__max_iter": 6716, "en__tol": 9.958876050917343e-05}},
    {"best_params": {"en__alpha": 0.0002, "en__l1_ratio": 1.0, "en__max_iter": 6067, "en__tol": 9.263619163626563e-05}},
    {"best_params": {"en__alpha": 0.0002, "en__l1_ratio": 1.0, "en__max_iter": 683, "en__tol": 9.356977025606168e-05}},
    {"best_params": {"en__alpha": 0.0002, "en__l1_ratio": 1.0, "en__max_iter": 337, "en__tol": 9.885694167764645e-05}},
    {"best_params": {"en__alpha": 0.001, "en__l1_ratio": 0.703, "en__max_iter": 1273, "en__tol": 9.760117302207173e-05}},
    {"best_params": {"en__alpha": 0.001, "en__l1_ratio": 0.8515, "en__max_iter": 6262, "en__tol": 9.996710043082621e-05}}
]

# Initialize lists to store hyperparameters from each fold
alphas = []
l1_ratios = []
max_iters = []
tols = []

# Extracting the best parameters from each fold
for fold in fold_results:
    best_params = fold["best_params"]
    alphas.append(best_params["en__alpha"])
    l1_ratios.append(best_params["en__l1_ratio"])
    max_iters.append(best_params["en__max_iter"])
    tols.append(best_params["en__tol"])

# Calculate the mean of each hyperparameter
mean_alpha = sum(alphas) / len(alphas)
mean_l1_ratio = sum(l1_ratios) / len(l1_ratios)
mean_max_iter = sum(max_iters) / len(max_iters)
mean_tol = sum(tols) / len(tols)

print(mean_alpha, " <= alpha ", mean_l1_ratio, "<= ratio " , mean_max_iter, " <= iteration", mean_tol, " < = tolerance")






scores = cross_val_score(random_search.best_estimator_, X_val, y_val, cv=5, scoring='neg_mean_squared_error')
print(f"Validation Mean MSE: , {-scores.mean():.4f}")
print(f"Standard Deviation: , {scores.std():.4f}")
########
scores_r2 = cross_val_score(random_search.best_estimator_, X_val, y_val, cv=5, scoring='r2')
print(f"Validation Mean R^2: , {scores_r2.mean():.4f}")
print(f"Standard Deviation: , {scores_r2.std():.4f}")
#######
scores_ev = cross_val_score(random_search.best_estimator_, X_val, y_val, cv=5, scoring='explained_variance')
print(f"Validation Mean Explained Variance:, {scores_ev.mean():.4f}")
print(f"Standard Deviation: , {scores_ev.std():.4f}")

X_val
y_val

scores = cross_val_score(ElasticNet(alpha=mean_alpha, l1_ratio=mean_l1_ratio, tol=mean_tol, max_iter=3542), X_val, y_val, cv=5, scoring='neg_mean_squared_error')
print(f"Validation Mean MSE: , {-scores.mean():.4f}")
print(f"Standard Deviation: , {scores.std():.4f}")
########
scores_r2 = cross_val_score(ElasticNet(alpha=mean_alpha, l1_ratio=mean_l1_ratio, tol=mean_tol, max_iter=3542), X_val, y_val, cv=5, scoring='r2')
print(f"Validation Mean R^2: , {scores_r2.mean():.4f}")
print(f"Standard Deviation: , {scores_r2.std():.4f}")
#######
scores_ev = cross_val_score(ElasticNet(alpha=mean_alpha, l1_ratio=mean_l1_ratio, tol=mean_tol, max_iter=3542), X_val, y_val, cv=5, scoring='explained_variance')
print(f"Validation Mean Explained Variance:, {scores_ev.mean():.4f}")
print(f"Standard Deviation: , {scores_ev.std():.4f}")






n_val =X_val.shape[0]
p_val =X_val.shape[1]
adjusted_r2_val = 1-(1-scores_r2.mean()) * (n_val-1)/(n_val-p_val-1)
print(adjusted_r2_val.mean())


n= X.shape[0]
p= X.shape[1]

print(p)
print(n)
adjusted_r2 = 1-(1-scores_r2) * (n-1)/(n-p-1)
print(adjusted_r2.mean())


best_model = ElasticNet(alpha=mean_alpha, l1_ratio=mean_l1_ratio, tol=mean_tol, max_iter=3542) # random_search.best_estimator_.named_steps['en']
best_model = random_search.best_estimator_.named_steps['en']
best_model.fit(X_val, y_val)

X_train_each_fold
type(best_model)

feature_weights = best_model.coef_
feature_weights
import matplotlib.pyplot as plt
import numpy as np
# Create a DataFrame for feature weights
feature_names = X.columns
feature_weights_df = pd.DataFrame({
    'Feature': feature_names,
    'Weight': best_model.coef_  # You should have this from previous steps
}).sort_values(by='Weight', ascending=False)

print("Feature weights  = ", feature_weights_df)
feature_weights_df

weight_df = {
    "Name": ["Bacteroides", "Akkermansia", "Prevotella", "tyramine", "Anaerostipes",
             "Eubacterium", "Oscillibacter", "Dialister", "Collinsella", "acetate",
             "Lachnoclostridium", "Ruminiclostridium", "dopamine", "Barnesiella",
             "serotonin", "Bifidobacterium", "butyrate", "propionate", "GABA",
             "Parabacteroides", "Ruminococcus", "Erysipelatoclostridium", "EDE-Q",
             "kynurenine", "Faecalibacterium", "hydroxytryptophan", "Blautia", "Alistipes"],
    "Value": [0.482083, 0.361323, 0.320499, 0.298878, 0.266174, 0.217061, 0.187403, 0.166408,
              0.151055, 0.132154, 0.107041, 0.092628, 0.071668, 0.006242, -0.036424,
              -0.049896, -0.077118, -0.100857, -0.106096, -0.109934, -0.141310, -0.152002,
              -0.217826, -0.223668, -0.233979, -0.269279, -0.320675, -0.322826]
}
weight_feature = pd.DataFrame(feature_weights_df)
weight_feature.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/valid_k_fold_Feature_weights_ENET_control.csv', index=False)
weight_feature.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/k_fold_Feature_weights_ENET_control.csv', index=False)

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
                 round(yval, 4), ha='center', va='bottom', color='k', rotation=50, fontsize=12)
    else:
        ax.text(bar.get_x() + bar.get_width()/2, yval - 0.1,
                 round(yval, 4), ha='center', va='bottom', color='k', rotation=50, fontsize=12)

ax.set_title('Features Weight (Control Group)', fontsize=20)
ax.set_ylabel('Weight', fontsize=17)
ax.set_xticks(feature_weights_df['Feature'])
ax.set_xticklabels(feature_weights_df['Feature'], rotation=90)
ax.set_xlabel('Microbiomes $&$ Metabolites (Predictors)', fontsize=17)

# Adjusted colorbar
sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
sm.set_array([])
fig.colorbar(sm, ax=ax, orientation='vertical')

plt.tight_layout()
plt.show()
fig.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/valid_k_fold_Elastic_Net_Model_feature_control.pdf")
fig.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/k_fold_Elastic_Net_Model_feature_control.pdf")



best_model = random_search.best_estimator_.named_steps['en']
feature_weights = best_model.coef_
feature_weights



import shap
# Initialize explainer
#X_train_each_fold_pd = pd.DataFrame(X_train_each_fold[0], columns=X_main.columns)
X_train_fold_0 = pd.DataFrame(X_train_each_fold[0], columns=X_main.columns)
# Then use this DataFrame to create the explainer and calculate SHAP values
explainer = shap.Explainer(random_search.best_estimator_.named_steps['en'], X_train_fold_0)
shap_values = explainer(X_train_fold_0)
# Now you can plot the summary plot for this fold
shap.summary_plot(shap_values, X_train_fold_0)


import shap
# Initialize explainer
explainer = shap.Explainer(random_search.best_estimator_.named_steps['en'], X_val)
# Compute SHAP values for X_train
shap_values = explainer(X_val)
shap.summary_plot(shap_values, X_val)


import shap
# Initialize explainer
#explainer = shap.Explainer(random_search.best_estimator_.named_steps['en'], X_main)
explainer = shap.Explainer(best_model, X_val)
# Compute SHAP values for X_train
shap_values = explainer(X_val)
shap.summary_plot(shap_values, X_val)
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/valid_k_fold_SHAP_ENET_CV_Control.pdf')
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/k_fold_SHAP_ENET_CV_Control.pdf')


len(shap_values)
''''
import shap
# Initialize explainer
explainer = shap.Explainer(random_search.best_estimator_.named_steps['en'], X_main)
# Compute SHAP values for X_train
shap_values = explainer(X_main)
#shap_values
#type(X_main)
#print("Shape of SHAP values:", shap_values.shape)
#print("Shape of X_train:", X_main.shape)
shap.summary_plot(shap_values, X_main)
'''


import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
# Convert the SHAP values to a format suitable for Seaborn
shap_values_array = shap_values.values  # this extracts the array of SHAP values
shap_feature_names = shap_values.feature_names  # this gets the feature names
# Create a DataFrame with the SHAP values and feature names
shap_df = pd.DataFrame(shap_values_array, columns=shap_feature_names)
# Now you can create a swarmplot with the correct DataFrame
plt.figure(figsize=(10, 8))
sns.swarmplot(data=shap_df, orient='h', size=2)
#plt.title('Swarm Plot of SHAP Values per Feature')
plt.xlabel('SHAP Value', fontsize = 17)
plt.ylabel('Features', fontsize = 17)
plt.show()
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/k_fold_SHAP_ENET_Control_Qunatification.pdf')





#### Partial Dependence plot

best_estimator = random_search.best_estimator_
from sklearn.inspection import PartialDependenceDisplay
feature_names = X.columns
#feature_names
features = ['butyrate', 'propionate', 'acetate', 'serotonin', 'dopamine']
PartialDependenceDisplay.from_estimator(best_estimator, X_main, features)
plt.show()



fold_number = 0  # for the first fold
# Generate PDP for the selected fold
PartialDependenceDisplay.from_estimator(
    estimator=random_search.best_estimator_,  # Your trained model
    X=X_train_each_fold[fold_number],  # X_train from the selected fold
    features=[0, 1, 2],  # Replace with indices or names of the features you're interested in
    grid_resolution=20,  # Number of points to plot on x-axis
)
plt.show()



PartialDependenceDisplay.from_estimator(
    estimator=random_search.best_estimator_,  # Your trained model
    X=X_train_all_folds,  # Combined X_train from all folds
    features=[0, 1, 2],  # Replace with indices or names of the features you're interested in
    grid_resolution=20,  # Number of points to plot on x-axis
)
plt.show()



#### SHAP value corresponding to its feature value

feature = 'butyrate'
feature_values = X_main[feature].values
feature_shap_values = shap_values[:, feature].values
# Create scatter plot
plt.scatter(feature_values, feature_shap_values, alpha=0.2)
plt.title(f"SHAP Values vs {feature}")
plt.xlabel(feature)
plt.ylabel('SHAP value')
plt.show()

###### SHAP value for each feature and its corresponding feature value

for i, feature in enumerate(X_main.columns):
    feature_values = X_main[feature].values
    feature_shap_values = shap_values[:, i].values  # Assuming shap_values is a numpy array with the same order of features as X_main
    # Create scatter plot
    plt.figure(figsize=(6, 4))  # You can adjust the figure size as needed
    plt.scatter(feature_values, feature_shap_values, alpha=0.5)
    plt.title(f"SHAP Values vs {feature}")
    plt.xlabel(feature)
    plt.ylabel('SHAP value')
    plt.show()

############# Model feature interactions ########

from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt
import numpy as np
X_main.columns
# Select two features to interact (replace 'feature1' and 'feature2' with actual feature names)
feature_x = 'butyrate' #'propionate' #'butyrate'
feature_y = 'GABA'
# Generate a grid of values for each feature
x_values = np.linspace(X_main[feature_x].min(), X_main[feature_x].max(), 200)
y_values = np.linspace(X_main[feature_y].min(), X_main[feature_y].max(), 200)
x_grid, y_grid = np.meshgrid(x_values, y_values)

# Create a dataframe with combinations of grid values for the interaction features
interaction_df = pd.DataFrame({
    feature_x: x_grid.ravel(),
    feature_y: y_grid.ravel()
})
# Fill other features with their median values for the interaction plot
for feature in X_main.columns:
    if feature not in [feature_x, feature_y]:
        interaction_df[feature] = X_main[feature].median()
interaction_df = interaction_df[X_main.columns]
# Make predictions over the grid
z_values = random_search.best_estimator_.named_steps['en'].predict(interaction_df).reshape(x_grid.shape)
# Plot the interaction as a 3D plot
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')
surf = ax.plot_surface(x_grid, y_grid, z_values, cmap='viridis', alpha=0.6)
ax.set_xlabel(feature_x)
ax.set_ylabel(feature_y)
ax.set_zlabel('Predicted BMI')
fig.colorbar(surf, shrink=0.5, aspect=5)
plt.show()

######## INteractions plot

best_model= random_search.best_estimator_
best_model
X_main.columns
import numpy as np
import matplotlib.pyplot as plt
# Assuming `X_main` is your data and `best_model` is your trained model
baseline = X_main.mean().values
# Prepare the grid for butyrate and GABA
butyrate_values = np.linspace(X_main['butyrate'].min(), X_main['butyrate'].max(), 100)
gaba_values = np.linspace(X_main['Bacteroides'].min(), X_main['Bacteroides'].max(), 100)
interaction_effects = np.zeros((len(butyrate_values), len(gaba_values)))
for i, butyrate in enumerate(butyrate_values):
    for j, gaba in enumerate(gaba_values):
        new_data = baseline.copy()
        new_data[X_main.columns.get_loc('butyrate')] = butyrate
        new_data[X_main.columns.get_loc('Bacteroides')] = gaba
        interaction_effects[j, i] = best_model.predict([new_data])[0] - best_model.predict([baseline])[0]
plt.figure(figsize=(10, 8))
plt.contourf(butyrate_values, gaba_values, interaction_effects, cmap='viridis')
plt.colorbar(label='Change in Prediction')
plt.xlabel('butyrate')
plt.ylabel('Bacteroides')
plt.title('Approximated Interaction Between butyrate and Bacteroides')
plt.show()



########## Pairwise ######
selected_features = ['butyrate', 'propionate', 'acetate']
selected_features = ['butyrate', 'propionate', 'acetate', 'serotonin', 'dopamine', 'kynurenine', 'hydroxytryptophan', 'GABA', 'tyramine', 'Akkermansia']
       #'Alistipes', 'Anaerostipes', 'Bacteroides', 'Barnesiella',
       #'Bifidobacterium', 'Blautia', 'Collinsella', 'Dialister',
       #'Erysipelatoclostridium', 'Eubacterium', 'Faecalibacterium',
       #'Lachnoclostridium', 'Oscillibacter', 'Parabacteroides', 'Prevotella',
       #'Ruminiclostridium', 'Ruminococcus']


#X_main.shape[1]
fig = plt.figure(figsize=(15, 13))  # Adjust the figure size as needed
shap.plots.waterfall(shap_values[0],max_display=15)
plt.subplots_adjust(left=0.3, bottom=0.1, right=1, top=0.9, wspace=None, hspace=None)
#plt.title("Predictors contribution per instance (Control)", fontsize = 20)
plt.tight_layout()  # This can also help
plt.show()
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/valid_k_fold_SHAP_ENET_Control_percent.pdf')

X_val.shape[1]

fig = plt.figure(figsize=(15, 13))  # Adjust the figure size as needed
shap.plots.waterfall(shap_values[0],max_display=X_val.shape[1])
plt.subplots_adjust(left=0.3, bottom=0.1, right=1, top=0.9, wspace=None, hspace=None)
#plt.title("Predictors contribution per instance (Control)", fontsize = 20)
plt.tight_layout()  # This can also help
plt.show()
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/all_valid_k_fold_SHAP_ENET_Control_percent.pdf')




n = 2
for i in range(n):
    fig = plt.figure(figsize=(10, 8))
    shap.plots.waterfall(shap_values[i], max_display=15)
    plt.subplots_adjust(left=0.2, bottom=0.1, right=0.9, top=0.9)
    plt.tight_layout()
    plt.show()
    plt.savefig("")




shap_values_matrix = shap_values.values
# Calculate the mean SHAP value for each feature across all instances
average_shap_values = np.mean(shap_values_matrix, axis=0)
# Now you have the average impact of each feature
# You can put this back into a DataFrame for easier interpretation
feature_names = X_val.columns  # Assuming X_main has the feature names as columns
average_shap_df = pd.DataFrame(average_shap_values, index=feature_names, columns=['Average SHAP Value'])
# Sort the features by the absolute value of the average impact
sorted_average_shap = average_shap_df.abs().sort_values(by='Average SHAP Value', ascending=False)
# Display the sorted DataFrame
print(sorted_average_shap)



len(shap_values)


from itertools import combinations
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_feature_interactions(X, X_features ,model, num_points=200):
    # Generate all pairs of features
    feature_pairs = combinations(X.columns, 2)

    for feature_x, feature_y in feature_pairs:
        # Generate a grid of values for each feature
        x_values = np.linspace(X[feature_x].min(), X[feature_x].max(), num_points)
        y_values = np.linspace(X[feature_y].min(), X[feature_y].max(), num_points)
        x_grid, y_grid = np.meshgrid(x_values, y_values)

        # Create a dataframe with combinations of grid values for the interaction features
        interaction_df = pd.DataFrame({
            feature_x: x_grid.ravel(),
            feature_y: y_grid.ravel()
        })
        # Fill other features with their median values for the interaction plot
        for feature in X_features: #X.columns:
            if feature not in [feature_x, feature_y]:
                interaction_df[feature] = X[feature].median()
        # Make predictions over the grid
        z_values = model.predict(interaction_df).reshape(x_grid.shape)
        # Plot the interaction as a 3D plot
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        surf = ax.plot_surface(x_grid, y_grid, z_values, cmap='viridis', alpha=0.6)
        ax.set_xlabel(feature_x)
        ax.set_ylabel(feature_y)
        ax.set_zlabel('Predicted Value')
        fig.colorbar(surf, shrink=0.5, aspect=5)
        plt.title(f'Interaction between {feature_x} and {feature_y}')
        plt.show()

# Use the function with your data and model
best_model = random_search.best_estimator_.named_steps['en']
plot_feature_interactions(X_main, selected_features,best_model)


import matplotlib
#matplotlib.use('Qt5Agg')  # Or 'macosx' if you want to use the native Mac backend

import matplotlib.pyplot as plt
shap.plots.force(shap_values[:500])
plt.show()