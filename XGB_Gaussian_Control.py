import numpy as np
import numpy as np
import pandas as pd
import skopt
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.model_selection import KFold, learning_curve
from sklearn.preprocessing import StandardScaler, RobustScaler, PowerTransformer
from sklearn.neighbors import KNeighborsRegressor, NearestNeighbors
from sklearn.metrics import r2_score, mean_squared_error, explained_variance_score
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import BayesianRidge
from sklearn.feature_selection import RFE
from sklearn.datasets import load_diabetes
from sklearn.model_selection import KFold, GridSearchCV, cross_val_score
from sklearn.linear_model import BayesianRidge
from sklearn.feature_selection import RFECV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import BayesianRidge
from sklearn.model_selection import KFold
from sklearn.feature_selection import RFECV
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import BaggingRegressor
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.metrics import mean_squared_error, explained_variance_score, r2_score, mean_absolute_error, median_absolute_error
from sklearn.preprocessing import PowerTransformer
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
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
data11 = pd.concat([data1,data_group1], axis= 'columns')

selected_features= pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Patient_T1_MI_kfold.txt', sep ='\s+')
selected_predictors = pd.concat([data11[selected_features.iloc[:,0]], data11['BMI']], axis='columns')

constant = 0.0000009
data11 = data11.fillna(constant)
#data = np.log(data11_.replace(0,constant))
dataas = (data11.replace(0,constant))
list_of_feature = []
scaler = StandardScaler()
data_scaled = pd.DataFrame(scaler.fit_transform(dataas), columns=dataas.columns)
#X = data11.drop(['BMI'], axis= 1)
#y = data11['BMI']
mean_vector = np.mean(data_scaled, axis=0)
covariance_matrix = np.cov(data_scaled, rowvar=False)
num_samples = 1000
np.random.seed(42)
multivariate_samples = np.random.multivariate_normal(mean_vector, covariance_matrix, num_samples)
samples_df = pd.DataFrame(multivariate_samples, columns=data_scaled.columns)
#print(samples_df)
X = samples_df.drop(['BMI'], axis= 1)
y = samples_df['BMI']
# VIF-based feature selection

#vif_data = pd.DataFrame()
#vif_data["feature"] = X.columns
#vif_data["VIF"] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
#selected_features = vif_data[vif_data["VIF"] < 5]["feature"].tolist()
#X = X[selected_features]


from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
#kf = KFold(n_splits=10, shuffle=True, random_state=42)
#param_dist = {'tol': [1e-5,1e-4,1e-3,1e-1], 'max_iter': [300,800], 'lambda_2': [1e-6,1e-5,1e-4,1e-3,1e-2,1e-1,10,100,150,200,500,800,1000,1200,1500,1700,2000], 'lambda_1': [1e-6,1e-5,1e-4,1e-3,1e-2,1e-1,10,100,150,200,500,800,1000,1200,1500,1700,2000], 'compute_score': [True], 'alpha_2': [1e-6,1e-5,1e-4,1e-3,1e-2,1e-1,10,100,150,200,500,800,1000,1200,1500,1700,2000], 'alpha_1': [1e-6,1e-5,1e-4,1e-3,1e-2,1e-1,10,100,150,200,500,800,1000,1200,1500,1700,2000]}
param_dist_xgb = {
    'learning_rate': (0.0001, 0.001, 0.1),
    'min_child_weight': (0, 10),
    'max_depth': (4, 10),
    'max_delta_step': (0, 20),
    'subsample': (0.01, 1.0),
    'colsample_bytree': (0.01, 1.0),
    'colsample_bylevel': (0.01, 1.0),
    'reg_lambda': (1e-9, 1000),
    'reg_alpha': (1e-9, 1.0),
    'gamma': (1e-9, 0.5),
    'n_estimators': (50, 3000),
}
#xgb_param_dist = {
#    'n_estimators': (50, 200),
#    'max_depth': (1, 20),
#    'min_child_weight': (1, 10),
#    'learning_rate': (0.0001, 0.001, 0.1, 1, 1.2, 1.3, 1.4, 1.5),
#    'subsample': (0.5, 1.0),
#    'gamma': (0, 1.0),
#    'reg_alpha': (0, 1.0),
#    'reg_lambda': (0, 1.0),
#}


from sklearn.pipeline import Pipeline
fold_results = []
pipeline = Pipeline([
        #('scaler', StandardScaler()),
        ('xgb', XGBRegressor())
    ])
param_dist_pipeline = {'xgb__' + key: value for key, value in param_dist_xgb.items()}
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
random_search.fit(X, y)
print(random_search.best_score_) # I removed the test and train
#print(random_search.cv_results_)
print(random_search.best_estimator_)
## validation of grid search
best_estimator_model = random_search.best_estimator_
X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=42)
best_estimator_model.fit(X_train, y_train)
y_pred_from_best_model = best_estimator_model.predict(X_test)
sore_r2 = r2_score(y_test, y_pred_from_best_model)
exp_var = explained_variance_score(y_test,y_pred_from_best_model)
print("Score R^2    :",  sore_r2)
print("Explained Variance: ", exp_var)
#######
scores = cross_val_score(best_estimator_model, X, y, cv=10, scoring='neg_mean_squared_error')
print("Validation Mean MSE:", -scores.mean())
print("Standard Deviation:", scores.std())
########
scores_r2 = cross_val_score(best_estimator_model, X, y, cv=10, scoring='r2')
print("Validation Mean R^2:", scores_r2.mean())
print("Standard Deviation:", scores_r2.std())
#######
scores_ev = cross_val_score(best_estimator_model, X, y, cv=10, scoring='explained_variance')
print("Validation Mean Explained Variance:", scores_ev.mean())
print("Standard Deviation:", scores_ev.std())