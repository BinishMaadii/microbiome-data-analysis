import numpy as np
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler
from skopt import BayesSearchCV
from skopt.space import Real
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import PolynomialFeatures
from skopt import BayesSearchCV
from skopt.space import Real

import rrcf
output_directory = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training'
data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')
feature_data_1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
feature_data_1
onecolumn = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/one_column_control.csv', sep ='\s+')
data1 = pd.concat([onecolumn, feature_data_1], axis='columns')
data11 = pd.concat([data1,data_group1], axis= 'columns')

constant = 0.0000009
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
imputer = IterativeImputer(random_state=0)
data11_imputed = imputer.fit_transform(data11)
data11_ = pd.DataFrame(data11_imputed, columns=data11.columns)
#data = np.log(data11_.replace(0,constant))
dataa = (data11_.replace(0,constant))

#columns = dataa.columns
#from scipy.stats import mstats
#data_winsored = mstats.winsorize(dataa.values, limits=[0.1, 0.1])
#
# Convert back to DataFrame with original column names
#dataa= pd.DataFrame(data_winsored, columns=columns)

dataa

'''
# Define the columns that need to be transformed (excluding 'BMI')
columns_to_transform = dataa.drop('BMI', axis=1).columns.tolist()
# Create a transformer for the features
#feature_transformer = StandardScaler()
#feature_transformer = PowerTransformer(method='yeo-johnson', standardize=True)
feature_transformer = StandardScaler()
# Using the consistent column order for transformations
X = pd.DataFrame(feature_transformer.fit_transform(dataa[columns_to_transform]), columns=columns_to_transform)
# Create a transformer for the target
#target_transformer = PowerTransformer(method='yeo-johnson', standardize=True)#
target_transformer = StandardScaler()
#target_transformer = StandardScaler()
y = target_transformer.fit_transform(dataa[['BMI']]).ravel()  # Using .ravel() to get it in 1D
'''

X = dataa.drop('BMI', axis=1)
y = dataa['BMI']

X
y
# Invert the transformation for X
#X_original = pd.DataFrame(feature_transformer.inverse_transform(X), columns=columns_to_transform)
# Invert the transformation for y
#y_original = target_transformer.inverse_transform(y.reshape(-1, 1)).ravel()



#poly = PolynomialFeatures(degree=2, include_bias=False)
#X_poly = poly.fit_transform(X_original)
#X_train, X_test, y_train, y_test = train_test_split(X_original, y_original, test_size=0.2, random_state=42)
#X_train, X_test, y_train, y_test = train_test_split(X_original, y_original, test_size=0.2, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

y_train = y_train.values.reshape(-1, 1)
y_train = scaler.fit_transform(y_train)

#y_train = scaler.fit_transform(y_train)
y_test = y_test.values.reshape(-1,1)
y_test = scaler.transform(y_test)


# Define the hyperparameter space
'''
search_space = {
    'alpha': [1e-6, 1e-5, 1e-4, 1e-3, 1e-2,1e-1,1, 2,3,4,5,6,7,8,9,10, 100, 200, 300, 400, 500],
    'tol': Real(1e-6, 1e-2, prior='log-uniform'),
    'positive': [True, False]
}
'''
search_space = {
    'alpha': Real(1e-6, 5, prior='log-uniform'),  # broadening the search around 0.1
    'tol': Real(1e-6, 1e-2, prior='log-uniform'),
    'positive': [True, False]
}
lasso = Lasso(max_iter=500000)  # Increasing max_iter to ensure convergence

bayes_search = BayesSearchCV(
    estimator=lasso,
    search_spaces=search_space,
    n_iter=50,  # number of iterations
    cv=5,  # 5-fold cross-validation  # Use all CPU cores
    scoring='neg_mean_squared_error',
    random_state=42
)

bayes_search.fit(X_train, y_train)
print(f"Best parameters: {bayes_search.best_params_}")
print(f"Best score (negative MSE): {bayes_search.best_score_}")
best_lasso = bayes_search.best_estimator_
selected_features = np.where(best_lasso.coef_ != 0)[0]
print(f"Selected features using best Lasso model: {selected_features}")
y_pred = best_lasso.predict(X_test)
y_pred_original_scale = scaler.inverse_transform(y_pred.reshape(-1, 1))
mse = mean_squared_error(y_test, y_pred_original_scale)
r2 = r2_score(y_test, y_pred_original_scale)
print(f"Mean Squared Error on the test set: {mse}")
print(f"R-squared on the test set: {r2}")
# Predict on the training set using the best Lasso model
y_train_pred = best_lasso.predict(X_train)
# Evaluate the performance on the training set
mse_train = mean_squared_error(y_train, y_train_pred)
r2_train = r2_score(y_train, y_train_pred)
print(f"Mean Squared Error on the training set: {mse_train}")
print(f"R-squared on the training set: {r2_train}")


from sklearn.model_selection import cross_val_score
# For Training set
train_scores = -cross_val_score(best_lasso, X_train, y_train, cv=5, scoring='neg_mean_squared_error')  # Getting MSEs
train_avg_mse = np.mean(train_scores)
train_std_mse = np.std(train_scores)

# For Test set
test_scores = -cross_val_score(best_lasso, X_test, y_test, cv=5, scoring='neg_mean_squared_error')  # Getting MSEs
test_avg_mse = np.mean(test_scores)
test_std_mse = np.std(test_scores)

print(f"Cross-validated MSE on training set: {train_avg_mse} ± {train_std_mse}")
print(f"Cross-validated MSE on test set: {test_avg_mse} ± {test_std_mse}")
