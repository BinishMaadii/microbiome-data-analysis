
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import ElasticNetCV
from sklearn.metrics import r2_score, mean_squared_error, explained_variance_score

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
from sklearn.experimental import enable_iterative_imputer
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import ElasticNet
from skopt import BayesSearchCV


data_group2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T1.txt',sep='\s+')
#data_group2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_patient_T1.txtt',sep='\s+')
feature_data_2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')
data2_ = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')
#data_group2.insert(0,"Condition",1)
onecolumn = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/one_column_patient1.csv', sep ='\s+')
data2 = pd.concat([onecolumn, feature_data_2], axis='columns')
data11 = pd.concat([data2,  data_group2], axis= 'columns')
#selected_features= pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Patient_T1_MI_kfold.txt', sep ='\s+')
#selected_predictors = pd.concat([data11[selected_features.iloc[:,0]], data11['BMI']], axis='columns')

print(feature_data_2.columns)
'''
constant = 0.0000009
data11_ = data11.fillna(constant)
dataas = (data11_.replace(0,constant))
from sklearn.preprocessing import PowerTransformer
scaler = PowerTransformer(method='yeo-johnson')
data_scaled= pd.DataFrame(scaler.fit_transform(dataas), columns=dataas.columns)
'''

from sklearn.impute import IterativeImputer
constant = 0.0000009
imputer = IterativeImputer(random_state=0)
data11_imputed = imputer.fit_transform(data11)
data11_ = pd.DataFrame(data11_imputed, columns=data11.columns)
dataas = (data11_.replace(0,constant))
data_s= dataas
#dataas_1 = np.log1p(dataas)
#dataas_1

#constant = 0.0000009
#data11_ = data11.fillna(constant)
#dataas = (data11_.replace(0,constant))
#data_s = np.log1p(dataas)



#constant = 0.0000009
#data11_ = data2.fillna(constant)
#dataas = (data11_.replace(0,constant))
#data_s = np.log1p(dataas)


#data_scaled = data_s
#from sklearn.preprocessing import StandardScaler
#scaler = StandardScaler()
#data_scaled = pd.DataFrame(scaler.fit_transform(data_s),columns=dataas.columns)
#data_scaled = pd.DataFrame(scaler.fit_transform(data_s),columns=data_s.columns)
#data_s = pd.DataFrame(scaler.fit_transform(dataas),columns=dataas.columns)


from sklearn.preprocessing import PowerTransformer
scaler = PowerTransformer(method = 'yeo-johnson') #(method='yeo-johnson')
#data_scaled_= pd.DataFrame(scaler.fit_transform(dataas), columns=dataas.columns)
data_scaled= pd.DataFrame(scaler.fit_transform(data_s), columns=dataas.columns)


#from sklearn.preprocessing import StandardScaler
#scaler = StandardScaler() # PowerTransformer(method = 'yeo-johnson') #(method='yeo-johnson')
#data_scaled= pd.DataFrame(scaler.fit_transform(data_patient_T1), columns=data_patient_T1.columns)
#data_scaled= pd.DataFrame(scaler.fit_transform(data_s), columns=dataas.columns)


'''
import pandas as pd
data_patient_T1= pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Simulated_data_Patient_T1.csv')

from sklearn.preprocessing import PowerTransformer
scaler = PowerTransformer(method = 'yeo-johnson') #(method='yeo-johnson')
data_scaled= pd.DataFrame(scaler.fit_transform(data_patient_T1), columns=data_patient_T1.columns)

#from sklearn.preprocessing import QuantileTransformer
#scaler = PowerTransformer(method = 'yeo-johnson') #(method='yeo-johnson')
#data_scaled= pd.DataFrame(scaler.fit_transform(data_scaled_), columns=data_scaled_.columns)

from sklearn.preprocessing import QuantileTransformer
transformer = QuantileTransformer(output_distribution='normal', random_state=42,n_quantiles=100) # quantile  = 67
data_scaled = pd.DataFrame(transformer.fit_transform(data_patient_T1), columns=data_patient_T1.columns)


from sklearn.preprocessing import StandardScaler
scaler = StandardScaler() # PowerTransformer(method = 'yeo-johnson') #(method='yeo-johnson')
#data_scaled= pd.DataFrame(scaler.fit_transform(data_patient_T1), columns=data_patient_T1.columns)
data_scaled= pd.DataFrame(scaler.fit_transform(data_scaled_), columns=data_scaled_.columns)



X = data_scaled.drop(['BMI'], axis= 1)
y = data_scaled['BMI']

X_main, X_val, y_main, y_val = train_test_split(X, y, test_size=0.15, random_state=42) # it was 0.15
# Split the data into train and validation sets
X_train, X_test, y_train, y_test = train_test_split(X_main, y_main, test_size=0.25, random_state=42) # it was 0.1
y_train_scaled = y_train

'''

#data_scaled_s= pd.DataFrame(scaler.fit_transform(dataas), columns=dataas.columns)

#from sklearn.preprocessing import MaxAbsScaler # first StandardScaler then this
#transformer = MaxAbsScaler()
#data_scaled = pd.DataFrame(transformer.fit_transform(data_scaled_s), columns=data_scaled_s.columns

#from sklearn.preprocessing import QuantileTransformer
#transformer = QuantileTransformer(output_distribution='normal', random_state=42,n_quantiles=50)
#data_scaled = pd.DataFrame(transformer.fit_transform(data_scaled_s), columns=data_scaled_s.columns)
#data_scaled = pd.DataFrame(transformer.fit_transform(data11_), columns=data11_.columns)

mean_vector = np.mean(data_scaled, axis=0)
covariance_matrix = np.cov(data_scaled, rowvar=False)
num_samples = 5000
np.random.seed(42)
multivariate_samples = np.random.multivariate_normal(mean_vector, covariance_matrix, num_samples)
samples_df = pd.DataFrame(multivariate_samples, columns=data_scaled.columns)


import seaborn as sns
sns.pairplot(samples_df)
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/pairplot_ENET_CV_patient_T1.pdf')
samples_df.to_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/sample_df_ENET_CV_patient_T1.csv", index=False)


microbiome_names = [
    'Akkermansia', 'Alistipes', 'Anaerostipes', 'Bacteroides', 'Barnesiella',
    'Bifidobacterium', 'Blautia', 'Collinsella', 'Dialister', 'Erysipelatoclostridium',
    'Eubacterium', 'Faecalibacterium', 'Lachnoclostridium', 'Oscillibacter',
    'Parabacteroides', 'Prevotella', 'Ruminiclostridium', 'Ruminococcus'
]

microbiome = samples_df[microbiome_names]
microbiome.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/microbiome_ENET_CV_patient_T1.txt', sep='\t',index=False)

metabolite = samples_df.drop(microbiome_names,axis=1)
metabolite
metabolite.to_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/metabolite_ENET_CV_patient_T1.txt",sep='\t' ,index=False)









list_of_features = samples_df.columns
len(list_of_features)
X = samples_df.drop(['BMI'], axis= 1)
y = samples_df['BMI']


X.to_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Features_ENET_CV_patient_T1.csv", index=False)

X_main, X_val, y_main, y_val = train_test_split(X, y, test_size=0.15, random_state=42) # it was 0.15   # this gives 60%
# Split the data into train and validation sets
X_train, X_test, y_train, y_test = train_test_split(X_main, y_main, test_size=0.15, random_state=42) # it was 0.1 # this gives 60%
#y_train_scaled = y_train


#X_main, X_val, y_main, y_val = train_test_split(X, y, test_size=0.2, random_state=42) # it was 0.15   # this gives 60%
## Split the data into train and validation sets
#X_train, X_test, y_train, y_test = train_test_split(X_main, y_main, test_size=0.2, random_state=42) # it was 0.1 # this gives 60%
#y_train_scaled = y_train


#X_main, X_val, y_main, y_val = train_test_split(X, y, test_size=0.15, random_state=42) # it was 0.15
# Split the data into train and validation sets
#X_train, X_test, y_train, y_test = train_test_split(X_main, y_main, test_size=0.25, random_state=42) # it was 0.1
#y_train_scaled = y_train



'''

########## Including Grid Search

pipeline = Pipeline([
    ('en', ElasticNetCV(l1_ratio=[0.1,0.2,0.4,0.5,0.55,0.57,0.6,0.7,0.8, 0.85,0.9,0.95,0.96,0.97,0.98,0.99,1],
                        n_alphas=500, max_iter=1000000, cv=10, n_jobs=-1, selection='cyclic', random_state=42))
])
# Define the parameter grid
param_grid = {
    'en__tol': [ 1e-3, 1e-2, 1e-1],  # Varying tolerance values
    # Add other parameters here if needed
}
# Define GridSearchCV
search = GridSearchCV(pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1)
search.fit(X_train, y_train)
# Print the best parameters
print("Best parameters:", search.best_params_)
search.best_estimator_

#pipeline.fit(X_train, y_train_scaled)
y_pred_train_scaled = search.predict(X_train)
y_pred_test_scaled = search.predict(X_test)

# Compute metrics for the train set
train_r2_scaled = r2_score(y_train_scaled, y_pred_train_scaled)
train_mse_scaled = mean_squared_error(y_train_scaled, y_pred_train_scaled)
train_ev_scaled = explained_variance_score(y_train_scaled, y_pred_train_scaled)

# Compute metrics for the test set
test_r2_scaled = r2_score(y_test, y_pred_test_scaled)
test_mse_scaled = mean_squared_error(y_test, y_pred_test_scaled)
test_ev_scaled = explained_variance_score(y_test, y_pred_test_scaled)

print("##### Results #####")
print("Best Parameters:", pipeline.named_steps['en'].alpha_)
print("l1_ratio", pipeline.named_steps['en'].l1_ratio_)
print("Train R^2 (scaled):", train_r2_scaled)
print("Train MSE (scaled):", train_mse_scaled)
print("Train Exp. Variance (scaled):", train_ev_scaled)
print("Test R^2 (scaled):", test_r2_scaled)
print("Test MSE (scaled):", test_mse_scaled)
print("Test Exp. Variance (scaled):", test_ev_scaled)


best_alpha = pipeline.named_steps['en'].alpha_
best_l1_ratio = pipeline.named_steps['en'].l1_ratio_
feature_coefficients = pipeline.named_steps['en'].coef_
intercept = pipeline.named_steps['en'].intercept_

print(f'Best alpha: {best_alpha}')
print(f'Best l1_ratio: {best_l1_ratio}')
print(f'Feature coefficients: {feature_coefficients}')
print(f'Intercept: {intercept}')


############  Including Optuna

import optuna
def objective(trial):
    l1_ratio = trial.suggest_float('l1_ratio', 0.1, 1)
    tol = trial.suggest_float('tol', 1e-5, 1e-1, log=True)
    alpha = trial.suggest_float('alpha', 1e-5, 10, log=True)
    model = ElasticNet(l1_ratio=l1_ratio, tol=tol, alpha=alpha)
    model.fit(X_train, y_train_scaled)
    y_pred = model.predict(X_test)
    return mean_squared_error(y_test, y_pred)
study = optuna.create_study(direction='minimize')  # for regression tasks, we typically aim to minimize error
study.optimize(objective, n_trials=10)
print(study.best_params)





import optuna
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
optuna.logging.set_verbosity(optuna.logging.WARNING)
np.random.seed(0)
def objective(trial):
    # Hyperparameters to be optimized
    alpha = trial.suggest_float('alpha', 1e-3, 10, log=True)
    l1_ratio = trial.suggest_float('l1_ratio', 0, 1)
    tol = trial.suggest_float('tol', 1e-3, 1e-1, log=True)
    # Define the pipeline
    pipeline = Pipeline([
        ('en', ElasticNet(alpha=alpha, l1_ratio=l1_ratio, tol=tol, warm_start=True, random_state=42))
    ])

    #mse_scaled = mean_squared_error(y_test, y_pred_test_scaled)
    mse_scaled = -cross_val_score(pipeline, X_train, y_train_scaled, cv=10, scoring='neg_mean_squared_error').mean()

    # Train on full training set and evaluate on test set
    pipeline.fit(X_train, y_train_scaled)
    y_pred_test_scaled = pipeline.predict(X_test)
    mse_test = mean_squared_error(y_test, y_pred_test_scaled)

    r2 = r2_score(y_test, y_pred_test_scaled)
    ev = explained_variance_score(y_test, y_pred_test_scaled)

    # Store the additional metrics using trial's set_user_attr function
    trial.set_user_attr("MSE on Test Set", mse_test)
    trial.set_user_attr("R^2", r2)
    trial.set_user_attr("Explained Variance", ev)
    return mse_scaled

# Create a study object and specify the direction is 'minimize'.
study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=0))
study.optimize(objective, n_trials=200)
# Results
best_params = study.best_params
best_mse = study.best_value

print(f"Best Parameters: {best_params}")
print(f"Best MSE (scaled): {best_mse}")

best_trial = study.best_trial
print(f"MSE on Test Set of best trial: {best_trial.user_attrs['MSE on Test Set']}")
print(f"R^2 of best trial: {best_trial.user_attrs['R^2']}")
print(f"Explained Variance of best trial: {best_trial.user_attrs['Explained Variance']}")




pipeline.fit(X_train, y_train_scaled)
y_pred_train_scaled = pipeline.predict(X_train)
y_pred_test_scaled = pipeline.predict(X_test)

# Compute metrics for the train set
train_r2_scaled = r2_score(y_train_scaled, y_pred_train_scaled)
train_mse_scaled = mean_squared_error(y_train_scaled, y_pred_train_scaled)
train_ev_scaled = explained_variance_score(y_train_scaled, y_pred_train_scaled)

# Compute metrics for the test set
test_r2_scaled = r2_score(y_test, y_pred_test_scaled)
test_mse_scaled = mean_squared_error(y_test, y_pred_test_scaled)
test_ev_scaled = explained_variance_score(y_test, y_pred_test_scaled)

print("##### Results #####")
print("Best Parameters:", pipeline.named_steps['en'].alpha_)
print("l1_ratio", pipeline.named_steps['en'].l1_ratio_)
print("Train R^2 (scaled):", train_r2_scaled)
print("Train MSE (scaled):", train_mse_scaled)
print("Train Exp. Variance (scaled):", train_ev_scaled)
print("Test R^2 (scaled):", test_r2_scaled)
print("Test MSE (scaled):", test_mse_scaled)
print("Test Exp. Variance (scaled):", test_ev_scaled)


best_alpha = pipeline.named_steps['en'].alpha_
best_l1_ratio = pipeline.named_steps['en'].l1_ratio_
feature_coefficients = pipeline.named_steps['en'].coef_
intercept = pipeline.named_steps['en'].intercept_

print(f'Best alpha: {best_alpha}')
print(f'Best l1_ratio: {best_l1_ratio}')
print(f'Feature coefficients: {feature_coefficients}')
print(f'Intercept: {intercept}')
'''



############## Older Model ###########
'''
from statsmodels.stats.outliers_influence import variance_inflation_factor
vif_data  = pd.DataFrame()
vif_data['Feature'] = data_scaled.columns
# calculating VIF for each feature
vif_data["VIF"] = [variance_inflation_factor(data_scaled.values, i) for i in range(len(data_scaled.columns))]
vif_data
'''

scaler_y = PowerTransformer(method = 'yeo-johnson')
y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).ravel()

pipeline = Pipeline([('scaler', PowerTransformer(method = 'yeo-johnson')),
    ('en', ElasticNetCV(l1_ratio=[0.1,0.2,0.3,0.4,0.45,0.5,0.55,0.6,0.7,0.8,0.9,0.95,1],
                        n_alphas=100, max_iter=300000, tol=0.00002, cv=10, n_jobs=-1, selection='cyclic', random_state=42)) # alpha was 100 and 50 sets
])

pipeline.fit(X_train, y_train_scaled)
y_pred_train_scaled = pipeline.predict(X_train)
y_test_scaled = scaler_y.transform(y_test.values.reshape(-1, 1)).ravel()
y_pred_test_scaled = pipeline.predict(X_test)

y_pred_train_original = scaler_y.inverse_transform(y_pred_train_scaled.reshape(-1, 1)).ravel()
y_pred_test_original = scaler_y.inverse_transform(y_pred_test_scaled.reshape(-1, 1)).ravel()

# Compute metrics for the train set
train_r2_scaled = r2_score(y_train_scaled, y_pred_train_scaled)
train_mse_scaled = mean_squared_error(y_train_scaled, y_pred_train_scaled)
train_ev_scaled = explained_variance_score(y_train_scaled, y_pred_train_scaled)

# Compute metrics for the test set
test_r2_scaled = r2_score(y_test_scaled, y_pred_test_scaled)
test_mse_scaled = mean_squared_error(y_test_scaled, y_pred_test_scaled)
test_ev_scaled = explained_variance_score(y_test_scaled, y_pred_test_scaled)

train_r2_original =  r2_score(y_train, y_pred_train_original)
train_mse_original =  mean_squared_error(y_train, y_pred_train_original)
train_ev_original =  explained_variance_score(y_train, y_pred_train_original)

test_r2_original = r2_score(y_test, y_pred_test_original)
test_mse_original= mean_squared_error(y_test, y_pred_test_original)
test_ev_original = explained_variance_score(y_test, y_pred_test_original)

print("##### Results #####")

print("Train R^2 (scaled):", train_r2_scaled)
print("Train MSE (scaled):", train_mse_scaled)
print("Train Exp. Variance (scaled):", train_ev_scaled)
print("Test R^2 (scaled):", test_r2_scaled)
print("Test MSE (scaled):", test_mse_scaled)
print("Test Exp. Variance (scaled):", test_ev_scaled)
print("##### ORIGINAL #####")
print("Train R^2 (original):", train_r2_original)
print("Train MSE (original):", train_mse_original)
print("Train Exp. Variance (original):", train_ev_original)
print("Test R^2 (original):", test_r2_original)
print("Test MSE (original):", test_mse_original)
print("Test Exp. Variance (original):", test_ev_original)

best_alpha = pipeline.named_steps['en'].alpha_
best_l1_ratio = pipeline.named_steps['en'].l1_ratio_
feature_coefficients = pipeline.named_steps['en'].coef_
intercept = pipeline.named_steps['en'].intercept_

print(f'Best alpha: {best_alpha}')
print(f'Best l1_ratio: {best_l1_ratio}')
print(f'Feature coefficients: {feature_coefficients}')
print(f'Intercept: {intercept}')

scores_r2 = cross_val_score(ElasticNet(alpha=best_alpha,l1_ratio=best_l1_ratio,max_iter=30000,tol=0.00001), X_val, y_val, cv=10, scoring='r2')
print("Validation Mean R^2 5:", (scores_r2.mean()))
print("Standard Deviation:", (scores_r2.std()))
#######
scores_ev = cross_val_score(ElasticNet(alpha=best_alpha,l1_ratio=best_l1_ratio,max_iter=30000,tol=0.00001), X_val, y_val, cv=5, scoring='explained_variance')
print("Validation Mean Explained Variance 5:", (scores_ev.mean()))
print("Standard Deviation:", (scores_ev.std()))

scores_mse = -cross_val_score(ElasticNet(alpha=best_alpha,l1_ratio=best_l1_ratio,max_iter=30000,tol=0.00001), X_val, y_val, cv=5, scoring='neg_mean_squared_error')
print("Validation MSE 5:", (scores_mse.mean()))
print("Standard Deviation:", (scores_mse.std()))

n= X.shape[0]
p= X.shape[1]
adjusted_r2 = 1-(1-scores_r2) * (n-1)/(n-p-1)
print(adjusted_r2.mean())
n_val =X_val.shape[0]
p_val =X_val.shape[1]
adjusted_r2_val = 1-(1-scores_r2.mean()) * (n_val-1)/(n_val-p_val-1)
print(adjusted_r2_val.mean())

########## Bagging regressor ##############
from sklearn.ensemble import BaggingRegressor

bagging = BaggingRegressor(estimator=ElasticNetCV(
    l1_ratio=[0.1,0.2,0.4,0.3,0.5,0.55,0.57,0.6,0.7,0.8,0.9,1],
    n_alphas=50, max_iter=1000000, tol=0.00001, cv=10, n_jobs=-1,
    selection='random', random_state=42),
    n_estimators=200, random_state=42,max_features=0.999,max_samples=0.999,warm_start=True)

bagging.fit(X_train, y_train_scaled)
y_pred_train_scaled = bagging.predict(X_train)
y_pred_test_scaled = bagging.predict(X_test)

# Compute metrics for the train set
train_r2_scaled = r2_score(y_train_scaled, y_pred_train_scaled)
train_mse_scaled = mean_squared_error(y_train_scaled, y_pred_train_scaled)
train_ev_scaled = explained_variance_score(y_train_scaled, y_pred_train_scaled)

# Compute metrics for the test set
test_r2_scaled = r2_score(y_test, y_pred_test_scaled)
test_mse_scaled = mean_squared_error(y_test, y_pred_test_scaled)
test_ev_scaled = explained_variance_score(y_test, y_pred_test_scaled)

print("##### Results #####")
print("Best Parameters:", pipeline.named_steps['en'].alpha_)
print("l1_ratio", pipeline.named_steps['en'].l1_ratio_)
print("Train R^2 (scaled):", train_r2_scaled)
print("Train MSE (scaled):", train_mse_scaled)
print("Train Exp. Variance (scaled):", train_ev_scaled)
print("Test R^2 (scaled):", test_r2_scaled)
print("Test MSE (scaled):", test_mse_scaled)
print("Test Exp. Variance (scaled):", test_ev_scaled)

print(bagging.estimator_)
best_alpha = pipeline.named_steps['en'].alpha_
best_l1_ratio = pipeline.named_steps['en'].l1_ratio_
feature_coefficients = pipeline.named_steps['en'].coef_
intercept = pipeline.named_steps['en'].intercept_

print(f'Best alpha: {best_alpha}')
print(f'Best l1_ratio: {best_l1_ratio}')
print(f'Feature coefficients: {feature_coefficients}')
print(f'Intercept: {intercept}')


scores_r2 = cross_val_score(ElasticNet(alpha=best_alpha,l1_ratio=best_l1_ratio,max_iter=100000,tol=0.00001), X_val, y_val, cv=5, scoring='r2')
print("Validation Mean R^2 5:", (scores_r2.mean()))
print("Standard Deviation:", (scores_r2.std()))
#######
scores_ev = cross_val_score(ElasticNet(alpha=best_alpha,l1_ratio=best_l1_ratio,max_iter=100000,tol=0.00001), X_val, y_val, cv=5, scoring='explained_variance')
print("Validation Mean Explained Variance 5:", (scores_ev.mean()))
print("Standard Deviation:", (scores_ev.std()))

scores_r2 = -cross_val_score(ElasticNet(alpha=best_alpha,l1_ratio=best_l1_ratio,max_iter=100000,tol=0.00001), X_val, y_val, cv=5, scoring='neg_mean_squared_error')
print("Validation MSE 5:", (scores_r2.mean()))
print("Standard Deviation:", (scores_r2.std()))


#################


feature_weights = pipeline.named_steps['en'].coef_
feature_weights
import matplotlib.pyplot as plt
import numpy as np
# Create a DataFrame for feature weights
feature_names = X.columns
feature_weights_df = pd.DataFrame({
    'Feature': feature_names,
    'Weight': feature_weights  # You should have this from previous steps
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
                 round(yval, 4), ha='center', va='bottom', color='k', rotation=50, fontsize=12)
    else:
        ax.text(bar.get_x() + bar.get_width()/2, yval - 0.1,
                 round(yval, 4), ha='center', va='bottom', color='k', rotation=50, fontsize=12)

ax.set_title('Features Weight (Patients at $T_1$)', fontsize=20)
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
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Feature_weights_ENET_CV_patient_T1_plot.pdf')
feature_weights_df.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Feature_weights_ENET_CV_patient_T1.csv', index=False)





# Compute the learning curve
train_sizes, train_scores, test_scores = learning_curve(
    pipeline, X_main, y_main, cv=10, n_jobs=-1,
    train_sizes=np.linspace(0.1, 1.0, 10), random_state=42)

# Compute mean and standard deviation for training set sizes
train_mean = np.mean(train_scores, axis=1)
train_std = np.std(train_scores, axis=1)
test_mean = np.mean(test_scores, axis=1)
test_std = np.std(test_scores, axis=1)

# Plot the learning curve
plt.figure(figsize=(10,6))
plt.plot(train_sizes, train_mean, label='Training score', color='blue')
plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, color='blue', alpha=0.1)
plt.plot(train_sizes, test_mean, label='Cross-validation score', color='red')
plt.fill_between(train_sizes, test_mean - test_std, test_mean + test_std, color='red', alpha=0.1)

plt.title('Learning Curve for ElasticNetCV')
plt.xlabel('Number of Training Samples')
plt.ylabel('R2 Score')
plt.legend(loc='best')
plt.grid()
plt.show()
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Learning_Curve_ENET_CV_patient_T1_plot.pdf')





residuals = y_test - y_pred_test_scaled
plt.figure(figsize=(10,6))
plt.scatter(y_pred_test_scaled, residuals, alpha=0.5)
plt.title('Residual Plot Patient T1')
plt.xlabel('Predicted Values')
plt.ylabel('Residuals')
plt.axhline(y=0, color='r', linestyle='--') # This draws the line y=0
plt.show()
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Residuals_ENET_CV_patient_T1_plot.pdf')




import statsmodels.api as sm
residuals_train = y_train - y_pred_train_scaled
residuals_test = y_test - y_pred_test_scaled

sm.qqplot(residuals_test, line='45')
plt.title("Q-Q plot for test residuals Patient T1")
plt.show()
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/QQ_ENET_CV_patient_T1_plot.pdf')



import shap
# Initialize explainer
explainer = shap.Explainer(pipeline.named_steps['en'], X_train)
# Compute SHAP values for X_train
shap_values = explainer(X_train)
print("Shape of SHAP values:", shap_values.shape)
print("Shape of X_train:", X_train.shape)
shap.summary_plot(shap_values, X_train)
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/SHAP_ENET_CV_Patient_T1.pdf')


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
plt.title('SHAP Values per Feature Patient T1')
plt.xlabel('SHAP Value')
plt.ylabel('Features')
plt.show()
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/SHAP_ENET_CV_Patient_T1_quanitification.pdf')



######### Random Forest with ENET #########

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.metrics import mean_squared_error

# Define the parameter grid for GradientBoostingRegressor
param_grid_gbr = {
    'n_estimators': [100, 200, 300],
    'learning_rate': [0.001, 0.01, 0.1],
    'max_depth': [3, 4, 5],
    'subsample': [0.8, 0.9, 1.0],
    'min_samples_split': [2, 3, 4],
    'min_samples_leaf': [1, 2, 3]
}

# Initialize GradientBoostingRegressor
gbr = GradientBoostingRegressor(random_state=42)

# Initialize KFold cross-validation
kf = KFold(n_splits=5, shuffle=True, random_state=42)

# Initialize GridSearchCV
grid_search = GridSearchCV(gbr, param_grid_gbr, cv=kf, scoring='r2', n_jobs=-1)

# Fit the model using the whole dataset; GridSearchCV will take care of splitting
grid_search.fit(X_train, y_train_scaled)

# Extract the best estimator from GridSearchCV
best_gbr = grid_search.best_estimator_

# Predict
y_pred_train_scaled = best_gbr.predict(X_train)
y_pred_test_scaled = best_gbr.predict(X_test)

# Compute metrics for the train set
train_r2_scaled = r2_score(y_train_scaled, y_pred_train_scaled)
train_mse_scaled = mean_squared_error(y_train_scaled, y_pred_train_scaled)
train_ev_scaled = explained_variance_score(y_train_scaled, y_pred_train_scaled)

# Compute metrics for the test set
test_r2_scaled = r2_score(y_test_scaled, y_pred_test_scaled)
test_mse_scaled = mean_squared_error(y_test_scaled, y_pred_test_scaled)
test_ev_scaled = explained_variance_score(y_test_scaled, y_pred_test_scaled)

print("##### Gradient Boosting Results #####")
print("Best Parameters:", grid_search.best_params_)
print("Train R^2 (scaled):", train_r2_scaled)
print("Train MSE (scaled):", train_mse_scaled)
print("Train Exp. Variance (scaled):", train_ev_scaled)
print("Test R^2 (scaled):", test_r2_scaled)
print("Test MSE (scaled):", test_mse_scaled)
print("Test Exp. Variance (scaled):", test_ev_scaled)
