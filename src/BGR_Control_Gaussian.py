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
data1 = pd.concat([onecolumn, feature_data_1], axis='columns')
data11 = pd.concat([data1, data_group1], axis= 'columns')

selected_features= pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/control_MI_kfold.txt', sep ='\s+')
selected_predictors = pd.concat([data11[selected_features.iloc[:,0]], data11['BMI']], axis='columns')

#selected_features

######



metabolites_and_bacteria = [
    'BMI','EDE-Q', 'serotonin', 'dopamine', 'kynurenine', 'hydroxytryptophan', 'GABA',
    'tyramine', 'Akkermansia', 'Alistipes', 'Anaerostipes', 'Bacteroides',
    'Barnesiella', 'Bifidobacterium', 'Dialister', 'Erysipelatoclostridium',
    'Eubacterium', 'Lachnoclostridium', 'Oscillibacter', 'Parabacteroides',
    'Prevotella', 'Ruminiclostridium', 'Ruminococcus'
]


constant = 0.00000009
#data11_ = data11.fillna(constant)
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
imputer = IterativeImputer(random_state=0)
data11_imputed = imputer.fit_transform(data11)
data11_ = pd.DataFrame(data11_imputed, columns=data11.columns)
#data = np.log(data11_.replace(0,constant))
dataas = (data11_.replace(0,constant))

#dataas = (data11_.replace(0,constant))
list_of_feature = []


#dataas = dataas_clean[metabolites_and_bacteria]

#from sklearn.preprocessing import PowerTransformer
#scaler = PowerTransformer(method='yeo-johnson')
#data_scaled= pd.DataFrame(scaler.fit_transform(dataas), columns=dataas.columns)

from sklearn.preprocessing import QuantileTransformer
transformer = QuantileTransformer(output_distribution='normal', random_state=42,n_quantiles=67)
data_scaled = pd.DataFrame(transformer.fit_transform(dataas), columns=dataas.columns)
#data_scaled = pd.DataFrame(transformer.fit_transform(dataas), columns=dataas.columns)
mean_vector = np.mean(data_scaled, axis=0)
covariance_matrix = np.cov(data_scaled, rowvar=False)
num_samples = 1000
np.random.seed(42)
multivariate_samples = np.random.multivariate_normal(mean_vector, covariance_matrix, num_samples)
samples_df = pd.DataFrame(multivariate_samples, columns=data_scaled.columns)

X = samples_df.drop(['BMI'], axis= 1)
y = samples_df['BMI']

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

feature_names = X_train.columns
#scaler_std = StandardScaler()
#X_train = pd.DataFrame(scaler_std.fit_transform(X_train_unscaled), columns=feature_names)
vif_data = pd.DataFrame()
vif_data["feature"] = feature_names
vif_data["VIF"] = [variance_inflation_factor(X_train, i) for i in range(X_train.shape[1])]
print(vif_data)
selected_features = vif_data[vif_data["VIF"] <3]["feature"].tolist()
X_train = X_train[selected_features]
X_test = X_test[selected_features]

#param_dist = {'tol': [1e-5,1e-4,1e-3,1e-2], 'max_iter': [300,1000], 'lambda_2': [1e-6,1e-5,1e-4,1e-3,1e-2,1e-1,0.5,1,1.5,2,3,4,5,6,7,8,9,10,100,150,200,500,800,1000,1200,1500,1700,2000,2200,2500,2600,2700,2800,2900], 'lambda_1': [1e-6,1e-5,1e-4,1e-3,1e-2,1e-1,0.5,1,1.5,2,3,4,5,6,7,8,9,10,100,150,200,500,800,1000,1200,1500,1700,2000,2200,2500,2600,2700,2800,2900], 'compute_score': [True], 'alpha_2': [1e-6,1e-5,1e-4,1e-3,1e-2,1e-1,0.5,1,1.5,2,3,4,5,6,7,8,9,10,100,150,200,500,800,1000,1200,1500,1700,2000,2200,2500,2600,2700,2800,2900], 'alpha_1': [1e-6,1e-5,1e-4,1e-3,1e-2,1e-1,0.5,1,1.5,2,2.5,3,4,10,100,150,200,300,400,500,600,700,800,1000,1200,1500,1700,2000,2200,2500,2600,2700,2800,2900]}
param_dist = {'tol': [1e-5,1e-4,1e-3,1e-2], 'max_iter': [300,2000], 'lambda_2': [1e-6,1e-5,1e-4,1e-3,1e-2,1e-1,0.5,1.5,10,100,500,1000], 'lambda_1': [1e-6,1e-5,1e-4,1e-3,1e-2,1e-1,0.5,1.5,10,100,500,1000], 'compute_score': [True], 'alpha_2': [1e-6,1e-5,1e-4,1e-3,1e-2,1e-1,0.5,1.5,10,100,500,1000], 'alpha_1': [1e-6,1e-5,1e-4,1e-3,1e-2,1e-1,0.5,1.5,10,100,500,1000]}

from sklearn.pipeline import Pipeline
fold_results = []

pipeline = Pipeline([
        #('scaler', StandardScaler()),
        ('br', BayesianRidge())
    ])
param_dist_pipeline = {'br__' + key: value for key, value in param_dist.items()}
random_search = BayesSearchCV(
        pipeline,
        search_spaces=param_dist_pipeline,
        n_iter=50,
        scoring='neg_mean_squared_error',
        refit=True,
        cv=10,
        n_jobs=-1,
        random_state=42
    )
random_search.fit(X_train,y_train)
#random_search.fit(X, y)

print(random_search.best_score_) # I removed the test and train
print(random_search.best_estimator_)
print(random_search.best_params_)
## validation of grid search
best_estimator_model = random_search.best_estimator_
# Predict on the test set
y_pred = random_search.best_estimator_.predict(X_test)
# Evaluate the model
from sklearn.metrics import mean_squared_error, r2_score
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
exp_var = explained_variance_score(y_test, y_pred)
print(f"Mean Squared Error on Test Set: {mse}")
print(f"R^2 Score on Test Set: {r2}")
print(f'Explained variance: {exp_var}')

#######
# Combine training and test sets
X_full = pd.concat([X_train, X_test])
y_full = pd.concat([y_train, y_test])
# Retrain the model with best hyperparameters on full dataset
final_model_control = random_search.best_estimator_
final_model_control.fit(X_full, y_full)

from sklearn.base import BaseEstimator, TransformerMixin
from statsmodels.stats.outliers_influence import variance_inflation_factor

class VIFSelector(BaseEstimator, TransformerMixin):
    def __init__(self, threshold=10):
        self.threshold = threshold
        self.features_to_keep_ = None

    def fit(self, X, y=None):
        vif_data = pd.DataFrame()
        vif_data["VIF"] = [variance_inflation_factor(X, i) for i in range(X.shape[1])]
        self.features_to_keep_ = vif_data[vif_data["VIF"] < self.threshold].index.tolist()
        return self

    def transform(self, X, y=None):
        return X[:, self.features_to_keep_]

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer
pipeline = Pipeline([
    ('scaler', PowerTransformer(method='yeo-johnson')),
    ('vif_selector', VIFSelector(threshold=10)),
    ('br', BayesianRidge( ))
])
pipeline.fit(X_full,y_full)
pipeline.named_steps['br'] = final_model_control.named_steps['br']

scores = cross_val_score(best_estimator_model, X, y, cv=10, scoring='neg_mean_squared_error')
print("Validation Mean MSE:", -scores.mean())
print("Standard Deviation:", scores.std())
########
#scores_r2 = cross_val_score(pipeline, X, y, cv=10, scoring='r2')
scores_r2 = cross_val_score(best_estimator_model, X, y, cv=10, scoring='r2')
print("Validation Mean R^2:", scores_r2.mean())
print("Standard Deviation:", scores_r2.std())
#######
scores_ev = cross_val_score(best_estimator_model, X, y, cv=10, scoring='explained_variance')
print("Validation Mean Explained Variance:", scores_ev.mean())
print("Standard Deviation:", scores_ev.std())

#pipeline.fit(X_full, y_full)  # Ensure model is fit
coefs = pipeline.named_steps['br'].coef_
# After VIF selection
selected_columns = X.columns[pipeline.named_steps['vif_selector'].features_to_keep_]

plt.barh(selected_columns, coefs)
plt.xlabel('Coefficient Value')
plt.ylabel('Feature')
plt.title('Feature Importance (Coefficients)')
plt.tight_layout()
plt.show()

from sklearn.model_selection import learning_curve
import matplotlib.pyplot as plt

train_sizes, train_scores, validation_scores = learning_curve(
    estimator=pipeline,
    X=X_full,
    y=y_full,
    train_sizes=np.linspace(0.1, 1.0, 10),
    cv=10,
    scoring='neg_mean_squared_error'
)

train_scores_mean = -train_scores.mean(axis=1)
validation_scores_mean = -validation_scores.mean(axis=1)

plt.plot(train_sizes, train_scores_mean, label='Training error')
plt.plot(train_sizes, validation_scores_mean, label='Validation error')
plt.ylabel('MSE', fontsize=14)
plt.xlabel('Training set size', fontsize=14)
plt.title('Learning curves', fontsize=18)
plt.legend()
plt.show()

from yellowbrick.regressor import ResidualsPlot

visualizer = ResidualsPlot(pipeline)
visualizer.fit(X, y)
visualizer.show()

pipeline.fit(X_train, y_train)
# Predict on the test data
y_pred = pipeline.predict(X_test)
#y_pred = model.predict(X_test)
# Calculate the RMSE score
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
# Append the model name and RMSE score to the respective lists
model_name = type(pipeline).__name__
#model_names.append(model_name)
#rmse_scores.append(rmse)
# Create an Actual vs. Predicted scatter plot for each model
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred)
plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], linestyle='--', color='r', label='Ideal')
plt.title(f"Actual vs. Predicted ({model_name})")
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.legend()
import os
plt.show()
# Save the plot as a pdf with the name of model
plot_filename = os.path.join(output_directory,f'plot_multi_regressor_BMI_Actual_vs_Predicted_after_parameter_search{model_name}.pdf')
plt.savefig(plot_filename)
# Close the plot to release memory, otherwise you will see warning
plt.close()


####  Q Q plot #######

residuals= y_test - y_pred
import scipy.stats as stats
#plt.subplot(2, 3, 4)
stats.probplot(residuals, dist="norm", plot=plt)
plt.title("XG Boosting QQ Plot")
plt.show()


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
# Create a grid of subplots
fig, axes = plt.subplots(figsize=(14, 10))
#plt.figure(10,8)
plot_learning_curve(pipeline, "BRR Learning Curves", X_train, y_train, cv=10, ax=axes)
plt.show()




#################



kf = KFold(n_splits=10, shuffle=True, random_state=42)
param_dist = {'tol': [1e-3,1e-1], 'max_iter': [300,900], 'lambda_2': [1e-4,10,100,500,800,1000,2000,3000,4000,5000], 'lambda_1': [0.00001,10,100,500,800,1000,2000,3000,4000,5000], 'compute_score': [True], 'alpha_2': [1e-4,10,100,500,800,1000,2000,3000,4000,5000], 'alpha_1': [1e-4,10,100,500,800,1000,2000,3000,4000,5000]}
#param_dist = {'tol': [1e-5,1e-4,1e-3,1e-2,1e-1], 'max_iter': [300,900], 'lambda_2': [1e-6,1e-5,1e-4,1e-3,1e-2,1e-1], 'lambda_1': [1e-6,1e-5,1e-4,1e-3,1e-2,1e-1], 'compute_score': [True], 'alpha_2': [1e-6,1e-5,1e-4,1e-3,1e-2,1e-1], 'alpha_1': [1e-6,1e-5,1e-4,1e-3,1e-2,1e-1]}
#param_dist = {'tol': [1e-5,1e-4,1e-3,1e-2,1e-1],'max_iter': [300,900], 'alpha_1': [0.01], 'alpha_2': [0.1], 'lambda_1': [0.01], 'lambda_2': [0.1]}
#param_dist = {'tol': [1e-5,1e-4,1e-3,1e-2,1e-1],'max_iter': [300,900], 'alpha_1': [0.1,0.01,0.001,0.002], 'alpha_2': [0.1,0.01,0.001,0.002], 'lambda_1': [0.1,0.01,0.001,0.002], 'lambda_2': [0.1,0.01,0.001,0.002]}
from sklearn.pipeline import Pipeline
fold_results = []
for train_index, test_index in kf.split(X):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]
    # Scale the target variable for training set and keep the transformer
    y_scaler = StandardScaler()
    y_train_scaled = y_scaler.fit_transform(y_train.values.reshape(-1, 1)).ravel()
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('br', BayesianRidge())
    ])
    param_dist_pipeline = {'br__' + key: value for key, value in param_dist.items()}
    random_search = BayesSearchCV(
        pipeline,
        search_spaces=param_dist_pipeline,
        n_iter=50,
        scoring='neg_mean_squared_error',
        refit=True,
        cv=10,
        n_jobs=-1,
        random_state=42
    )
    random_search.fit(X_train, y_train_scaled)
    y_pred_train_scaled = random_search.predict(X_train)
    y_pred_train_original = y_scaler.inverse_transform(y_pred_train_scaled.reshape(-1, 1)).ravel()
    # Transform y_test using the transformer fitted on y_train
    y_test_scaled = y_scaler.transform(y_test.values.reshape(-1, 1)).ravel()
    y_pred_test_scaled = random_search.predict(X_test)
    y_pred_test_original = y_scaler.inverse_transform(y_pred_test_scaled.reshape(-1, 1)).ravel()
    results = {
        "best_params": random_search.best_params_,
        "train_r2_scaled": r2_score(y_train_scaled, y_pred_train_scaled),
        "train_r2_original": r2_score(y_train, y_pred_train_original),
        "train_mse_scaled": mean_squared_error(y_train_scaled, y_pred_train_scaled),
        "train_mse_original": mean_squared_error(y_train, y_pred_train_original),
        "train_ev_scaled": explained_variance_score(y_train_scaled, y_pred_train_scaled),
        "train_ev_original": explained_variance_score(y_train, y_pred_train_original),
        "test_r2_scaled": r2_score(y_test_scaled, y_pred_test_scaled),
        "test_r2_original": r2_score(y_test, y_pred_test_original),
        "test_mse_scaled": mean_squared_error(y_test_scaled, y_pred_test_scaled),
        "test_mse_original": mean_squared_error(y_test, y_pred_test_original),
        "test_ev_scaled": explained_variance_score(y_test_scaled, y_pred_test_scaled),
        "test_ev_original": explained_variance_score(y_test, y_pred_test_original),
    }
    fold_results.append(results)
# Print the results after loop
for idx, fold in enumerate(fold_results, 1):
    print(f"Fold {idx}")
    print("Best Parameters:", fold["best_params"])
    print("Train R^2 (scaled):", fold["train_r2_scaled"])
    print("Train R^2 (original):", fold["train_r2_original"])
    print("Train MSE (scaled):", fold["train_mse_scaled"])
    print("Train MSE (original):", fold["train_mse_original"])
    print("Train Exp. Variance (scaled):", fold["train_ev_scaled"])
    print("Train Exp. Variance (original):", fold["train_ev_original"])
    print("Test R^2 (scaled):", fold["test_r2_scaled"])
    print("Test R^2 (original):", fold["test_r2_original"])
    print("Test MSE (scaled):", fold["test_mse_scaled"])
    print("Test MSE (original):", fold["test_mse_original"])
    print("Test Exp. Varaince (scaled):", fold["test_ev_scaled"])
    print("Test Exp. Variance (original):", fold["test_ev_original"])
    print("\n")


# 1. Compute the mean values
mean_train_r2_scaled = np.mean([fold["train_r2_scaled"] for fold in fold_results])
mean_train_r2_original = np.mean([fold["train_r2_original"] for fold in fold_results])
mean_train_mse_scaled = np.mean([fold["train_mse_scaled"] for fold in fold_results])
mean_train_mse_original = np.mean([fold["train_mse_original"] for fold in fold_results])
mean_train_ev_scaled = np.mean([fold["train_ev_scaled"] for fold in fold_results])
mean_train_ev_original = np.mean([fold["train_ev_original"] for fold in fold_results])
mean_test_r2_scaled = np.mean([fold["test_r2_scaled"] for fold in fold_results])
mean_test_r2_original = np.mean([fold["test_r2_original"] for fold in fold_results])
mean_test_mse_scaled = np.mean([fold["test_mse_scaled"] for fold in fold_results])
mean_test_mse_original = np.mean([fold["test_mse_original"] for fold in fold_results])
mean_test_ev_scaled = np.mean([fold["test_ev_scaled"] for fold in fold_results])
mean_test_ev_original = np.mean([fold["test_ev_original"] for fold in fold_results])

# 2. Display the mean values
print("##### Mean Results Across All Folds #####")
print("Train R^2 (scaled):", mean_train_r2_scaled)
print("Train R^2 (original):", mean_train_r2_original)
print("Train MSE (scaled):", mean_train_mse_scaled)
print("Train MSE (original):", mean_train_mse_original)
print("Train Exp. Variance (scaled):", mean_train_ev_scaled)
print("Train Exp. Variance (original):", mean_train_ev_original)
print("Test R^2 (scaled):", mean_test_r2_scaled)
print("Test R^2 (original):", mean_test_r2_original)
print("Test MSE (scaled):", mean_test_mse_scaled)
print("Test MSE (original):", mean_test_mse_original)
print("Test Exp. Variance (scaled):", mean_test_ev_scaled)
print("Test Exp. Variance (original):", mean_test_ev_original)
