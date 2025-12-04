from skopt import gp_minimize
from skopt.space import Real, Integer, Categorical
from sklearn.model_selection import cross_val_score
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
data1 = pd.concat([onecolumn, feature_data_1], axis='columns')
data11 = pd.concat([data1, data_group1], axis= 'columns')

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

'''
from sklearn.preprocessing import MinMaxScaler
transformer = MinMaxScaler()
data_scaled = pd.DataFrame(transformer.fit_transform(dataas),columns=dataas.columns)

from sklearn.preprocessing import RobustScaler
transformer = RobustScaler()
data_scaled = pd.DataFrame(transformer.fit_transform(dataas), columns=dataas.columns)
'''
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


from sklearn.pipeline import Pipeline

# 1. Define your objective function
def objective(params):
    # Unpack the parameters (you should customize this part based on your actual hyperparameters)
    alpha, l1_ratio = params

    # Setup your pipeline with given parameters
    pipeline = Pipeline([
        #('scaler', StandardScaler()),
        ('en', ElasticNet(alpha=alpha, l1_ratio=l1_ratio))
    ])

    # Compute cross-validated score (using negative mean squared error)
    score = -cross_val_score(pipeline, X, y, cv=10, scoring='neg_mean_squared_error', n_jobs=-1).mean()
    return score

# 2. Define the space for your hyperparameters
# This is just an example; adjust the space according to your actual hyperparameters in `param_dist`
from skopt.space import Real, Integer, Categorical

'''
space = [
    Real(0.0001, 0.001, name='tol'),
    Integer(10000, 25000, name='max_iter'),
    Categorical([0.0002, 0.0001, 0.001, 0.01, 0.1, 10, 15], name='alpha'),
    Categorical([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 1], name='l1_ratio')
]
'''
space = [
    Real(0.0001, 0.001, name='tol'),
    Integer(10000, 25000, name='max_iter'),
    Real(0.0002, 15, name='alpha'),
    Real(0.1, 1, name='l1_ratio')
]
# 3. Use gp_minimize to run the optimization
result = gp_minimize(objective, space, n_calls=50, random_state=42, acq_func='LCB')

# Best hyperparameters
print("Best parameters:", result.x)
