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
import warnings
warnings.filterwarnings("ignore", category=UserWarning)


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
data11 = pd.concat([data1, data_group1], axis= 'columns')


data_group2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T1.txt',sep='\s+')
#data_group2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_patient_T1.txtt',sep='\s+')
feature_data_2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')
data2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')
#data_group2.insert(0,"Condition",1)
onecolumn = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/one_column_patient1.csv', sep ='\s+')
data2 = pd.concat([onecolumn, feature_data_2], axis='columns')
data11 = pd.concat([data2,  data_group2], axis= 'columns')


'''
C = pd.concat([feature_data_2['BMI'], data_group2], axis='columns')
scaler= StandardScaler()
#scaled_C = scaler.fit_transform(C)
scaled_C = scaler.fit_transform(data2)
scaled_C_df = pd.DataFrame(scaled_C, columns=data2.columns)
import seaborn as sns
plt=sns.pairplot(scaled_C_df)
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/After_scaler_transformation_Patient_T1_plots_metabolites.pdf")
'''


#data11 = pd.concat([data_group2, feature_data_2, onecolumn], axis='columns')

data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T2.txt',sep='\s+')

#data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_patient_T2.txtt',sep='\s+')
feature_data_3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T2_Metadata.txt',sep='\s+')
onecolumn = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/one_column_patient2.csv', sep ='\s+')
#group4 = pd.concat([data_group3, feature_data_3], axis=0)
data2 = pd.concat([onecolumn, feature_data_3], axis='columns')
data11 = pd.concat([data2,  data_group3], axis= 'columns')

#constant = 0.0000009
#data1 = data11.fillna(constant)
#data = np.log10(data1.replace(0, constant))
#data = data1.replace(0,constant)
#X = data.drop('BMI', axis= 1)
#y = data['BMI']


constant = 0.0000009
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
imputer = IterativeImputer(random_state=0)
data11_imputed = imputer.fit_transform(data11)
data11_ = pd.DataFrame(data11_imputed, columns=data11.columns)
#data = np.log(data11_.replace(0,constant))
dataa = (data11_.replace(0,constant))

power = PowerTransformer(method='yeo-johnson', standardize=True) # No I did not power transform it
data = pd.DataFrame(power.fit_transform(dataa), columns=dataa.columns) # No I did not


#X = dataa.drop(['BMI','dopamine'], axis= 1)
X = dataa.drop(['BMI'], axis= 1)
y = dataa['BMI']


feature_names = X.columns
outer_scores = []
mse_scores = []
explained_var_scores = []
rsquare_score = []
rmse_scores = []
mae_scores = []
medae_scores = []

#features_list = ['EDE-Q', 'serotonin', 'dopamine', 'kynurenine', 'hydroxytryptophan', 'GABA', 'tyramine', 'Akkermansia', 'Anaerostipes', 'Barnesiella', 'Dialister', 'Lachnoclostridium', 'Oscillibacter', 'Parabacteroides', 'Prevotella', 'Ruminiclostridium']
#X = X[features_list]

#list = ['kynurenine', 'hydroxytryptophan', 'tyramine', 'Akkermansia', 'Dialister', 'Lachnoclostridium', 'Parabacteroides', 'Prevotella', 'Ruminiclostridium']
#X =X[list]
#plt.plot(y)



#from pandas_profiling import ProfileReport
#report = ProfileReport(X) # , title = "Control_group_report")
#report.to_file("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/data_report.html")

kf = KFold(n_splits=25, shuffle=True, random_state=42) # I found something better on 25 fols
scores = []

mse_scores = []
explained_var_scores = []
outer_scores = []
rmse_scores = []
mae_scores = []
medae_scores = []

tenth_fold_data = None
for ids, (train_index, test_index) in enumerate(kf.split(X)):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y[train_index], y[test_index]
    X_train_fold, X_val_fold, y_train_fold, y_val_fold = train_test_split(X_train, y_train, test_size=0.1,random_state=42)
    # Scale the data
    #scaler = RobustScaler()
    #X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    #X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)

    #power = PowerTransformer(method='yeo-johnson', standardize=True)
    #X_train_scaled = pd.DataFrame(power.fit_transform(X_train_scaled), columns=X.columns)
    #X_test_scaled = pd.DataFrame(power.transform(X_test_scaled), columns=X.columns)
    #X_train_scaled = pd.DataFrame(power.fit_transform(X_train), columns=X.columns)
    #X_test_scaled = pd.DataFrame(power.transform(X_test), columns=X.columns)
    #X_train_scaled = pd.DataFrame(power.fit_transform(X_train))
    #X_test_scaled = pd.DataFrame(power.transform(X_test))
    # Compute VIF
    #vif_data = pd.DataFrame()
    #vif_data["feature"] = X_train_scaled.columns
    #vif_data["VIF"] = [variance_inflation_factor(X_train_scaled.values, i) for i in range(X_train_scaled.shape[1])]
    #selected_features = vif_data[vif_data["VIF"] < 3]["feature"].tolist()

    #X_train_selected = X_train_scaled[selected_features]
    #X_test_selected = X_test_scaled[selected_features]

    # Apply RFE with cross-validation
    #estimator = BayesianRidge()
    #selector = RFECV(estimator, step=1, cv=5)
    #selector.fit(X_train_selected, y_train)
    #selected_features_rfe = np.array(selected_features)[selector.support_].tolist()
    #print("Selected features", selected_features_rfe)
    # Create a base BayesianRidge model
    #base_model = BayesianRidge(alpha_2=0.001, lambda_1=0.001, lambda_2=0.001)
    base_estimator = BayesianRidge()
    # Create a Bagging Regressor with the base model
    estimator  = BaggingRegressor(estimator= base_estimator, n_estimators=100, random_state=42)
    #bagging_model = BaggingRegressor(base_model, n_estimators=50, random_state=42)
    # Fit the Bagging Regressor
    #bagging_model.fit(X_train_scaled, y_train)
    '''
    param_grid = {
        'alpha_1': [ 1e-6, 1e-5, 1e-4, 1e-3,1e-2, 1e-1], # 1e-6
        'alpha_2': [ 1e-6, 1e-5, 1e-4, 1e-3,1e-2, 1e-1], # 1e-6
        'lambda_1': [ 1e-6, 1e-5, 1e-4, 1e-3,1e-2, 1e-1], # 1e-6
        'lambda_2': [ 1e-6, 1e-5, 1e-4, 1e-3,1e-2, 1e-1], # 1e-6
        'max_iter': [400], # default 300
        'tol': [1.e-3, 1.e-5, 1.e-4] # default 1e-3
    }
    '''
    param_grid = {
        'estimator__alpha_1': [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 2,3,4,5,6,7,8,9, 10, 50, 100,150,  200, 250, 300, 315, 330, 350, 370, 400],
        'estimator__alpha_2': [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 2,3,4,5,6,7,8,9, 10, 50, 100, 150, 200, 250, 300, 315, 330, 350, 370, 400],
        'estimator__lambda_1': [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 2,3,4,5,6,7,8,9, 10, 50, 100, 150, 200, 250, 300, 315, 330,  350, 370, 400],
        'estimator__lambda_2': [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1,2,3,4,5,6,7,8,9, 10, 50,  100, 150, 200, 250, 300, 315, 330, 350, 370, 400],
        'estimator__max_iter': np.arange(300,800,10),  #[400, 500, 600, 700, 800, 900, 1000, 1100],
        'estimator__tol': [1.e-2, 1.e-3, 1.e-5, 1.e-4, 1e-6], # I added 1.e-2 at 25 folds this was nice
        'estimator__compute_score':[True]
        #'max_samples': [4, 5, 6],
        #'bootstrap': [True],
        #'bootstrap_features': [True]
    }
    print(" Printing for the grid search")
    grid = skopt.BayesSearchCV(estimator, param_grid, cv=5, n_iter=10, scoring='neg_mean_squared_error', random_state=42 ,return_train_score=True)
    grid.fit(X_train, y_train)
    print(" Printing for the cross validation")
    best_estimator = grid.best_estimator_
    print("best estimators ", best_estimator, '\n')
    y_pred = best_estimator.predict(X_test)
    all_preds = np.array([est.predict(X_test) for est in best_estimator.estimators_])
    y_pred_mean = np.mean(all_preds, axis=0)
    y_test = y_test.values
    y_pred_std = np.std(all_preds, axis=0)
    mse = mean_squared_error(y_test, y_pred_mean)
    mse_scores.append(mse)
    explained_var_scores.append(explained_variance_score(y_test, y_pred_mean))
    outer_scores.append(r2_score(y_test, y_pred_mean))
    rmse_scores.append(np.sqrt(mse))
    mae_scores.append(mean_absolute_error(y_test, y_pred_mean))
    medae_scores.append(median_absolute_error(y_test, y_pred_mean))
    print(f"Fold {len(outer_scores)}:")
    print(f"Number of training samples: {len(X_train)}")
    print(f'Number of test samples: {len(X_test)}')
    print(f"R^2 Score: {r2_score(y_test, y_pred_mean)}")
    print(f"Mean Squared Error: {mse}")
    print(f"Explained Variance: {explained_variance_score(y_test, y_pred_mean)}")
    print(f'Uncertainty in standard deviation (avg over test set): {np.mean(y_pred_std)}')
    print("-" * 50)
    # Visualize the distribution of predictions for the current fold
    plt.figure()
    plt.hist(y_pred, bins=20, alpha=0.5, label='Predictions')
    plt.hist(y_test, bins=20, alpha=0.5, label='True Values')
    plt.title(f'Fold {ids} Prediction Distribution')
    plt.xlabel('Value')
    plt.ylabel('Frequency')
    plt.legend()
    plt.show()
    plt.close()

print("mse", np.mean(mse_scores))
print("exp variance", np.mean(explained_var_scores))
print('rsquare', np.mean(outer_scores))


# After the for-loop ends, you can print out the sixth_fold_data
print("X_train from sixth iteration:\n", tenth_fold_data["X_train"])
print("\nX_test from sixth iteration:\n", tenth_fold_data["X_test"])
print("\ny_train from sixth iteration:\n", tenth_fold_data["y_train"])
print("\ny_test from sixth iteration:\n", tenth_fold_data["y_test"])




 ################# This code works for Control perfectly ################### # This code has started to capture linear relation ####

mse_scores = []
outer_scores = []
explained_var_scores = []
rmse_scores = []
mae_scores = []
medae_scores = []
kf = KFold(n_splits=10, shuffle=True, random_state=42) # I had 10 (25) splits that gave me one model for controls  with best option. 20 is not fine, 15 is also good
scores = []
for train_index, test_index in kf.split(X):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y[train_index], y[test_index]
    # Scale the training data and transform the test data
    scaler = StandardScaler() # with 25
    #scaler = RobustScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)
    scaler_y = StandardScaler()
    #scaler_y = RobustScaler()
    y_train = scaler_y.fit_transform(y_train.values.reshape(-1, 1))
    y_test = scaler_y.transform(y_test.values.reshape(-1, 1))
    # Compute VIF
    vif_data = pd.DataFrame()
    vif_data["feature"] = X_train_scaled.columns
    vif_data["VIF"] = [variance_inflation_factor(X_train_scaled.values, i) for i in range(X_train_scaled.shape[1])]
    selected_features = vif_data[vif_data["VIF"] < 5]["feature"].tolist() # for control less than 5
    #print(selected_features, 'selected by VIF', "The VIF", vif_data['VIF'])
    X_train_selected = X_train_scaled[selected_features]
    X_test_selected = X_test_scaled[selected_features]
    # Apply RFE with cross-validation
    estimator = BayesianRidge()
    selector = RFECV(estimator, step=1, cv=5)
    #print(selector, "RFECV estimator")
    selector.fit(X_train_scaled[selected_features], y_train)
    selected_features_rfe = np.array(selected_features)[selector.support_].tolist()
    # Hyperparameter tuning
    param_grid = {
        'alpha_1': [ 1e-2, 1e-1,1,100,200,300],
        'alpha_2': [ 1e-2, 1e-1,1,100,200,300],
        'lambda_1': [ 1e-2, 1e-1,1,100,200,300],
        'lambda_2': [1e-2, 1e-1,1,100,200,300]
    }
    '''
    param_grid = {
        'alpha_1': [ 1e-6, 1e-5, 1e-4, 1e-3,1e-2, 1e-1], # 1e-6
        'alpha_2': [ 1e-6, 1e-5, 1e-4, 1e-3,1e-2, 1e-1], # 1e-6
        'lambda_1': [ 1e-6, 1e-5, 1e-4, 1e-3,1e-2, 1e-1], # 1e-6
        'lambda_2': [ 1e-6, 1e-5, 1e-4, 1e-3,1e-2, 1e-1], # 1e-6
        #'max_iter': [400,500], # default 300
        #'tol': [1e-3,1.e-5, 1.e-4] # default 1e-3
    }
    '''
    ### I used this below set with 10, 20 fold and noticed that linear pattern has started to be picked
    #param_grid = {
    #    'alpha_1': [ 1e-3,1e-2, 1e-1], # 1e-6
    #    'alpha_2': [  1e-3,1e-2, 1e-1], # 1e-6
    #    'lambda_1': [ 1e-3,1e-2, 1e-1], # 1e-6
    #    'lambda_2': [ 1e-3,1e-2, 1e-1], # 1e-6
    #    #'max_iter': [400,500], # default 300
    #    #'tol': [1e-3,1.e-5, 1.e-4, 1e-6] # default 1e-3
    #}
    '''
    param_grid = {
        'alpha_1': [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 2,3,4,5,6,7,8,9, 10, 50, 100,150,  200, 220, 250, 270, 300, 315, 330, 350, 370, 400],
        'alpha_2': [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 2,3,4,5,6,7,8,9, 10, 50, 100, 150, 200, 220, 250, 270, 300, 315, 330, 350, 370, 400],
        'lambda_1': [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 2,3,4,5,6,7,8,9, 10, 50, 100, 150, 200, 220, 250, 270, 300, 315, 330,  350, 370, 400],
        'lambda_2': [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1,2,3,4,5,6,7,8,9, 10, 50,  100, 150, 200, 220, 250, 270, 300, 315, 330, 350, 370, 400],
        'max_iter': np.arange(300,800,10),  #[400, 500, 600, 700, 800, 900, 1000, 1100],
        'tol': [1.e-2, 1.e-3, 1.e-5, 1.e-4, 1e-6], # I added 1.e-2 at 25 folds this was nice
        'compute_score':[True]
        #'max_samples': [4, 5, 6],
        #'bootstrap': [True],
        #'bootstrap_features': [True]
    }
    '''
    print(" Printing for the grid search")
    #grid = GridSearchCV(estimator, param_grid, cv=5, n_jobs=-1)
    grid = skopt.BayesSearchCV(estimator, param_grid, cv=5, n_iter=50, scoring='neg_mean_squared_error', random_state=42 ,return_train_score=True)
    #grid.fit(X_train, y_train)
    grid.fit(X_train_scaled[selected_features_rfe], y_train)
    print(" Printing for the cross validation")
    best_estimator = grid.best_estimator_
    print("best estimators ", best_estimator, '\n')
    X_test_final = X_test_scaled[selected_features_rfe]
    print(X_test_final, "selected features are", selected_features_rfe)
    y_pred = best_estimator.predict(X_test_final)
    y_std = np.sqrt(1/best_estimator.alpha_)

    y_pred_original = scaler_y.inverse_transform(y_pred.reshape(-1, 1))
    y_test_original = scaler_y.inverse_transform(y_test.reshape(-1,1))
    mse_original = mean_squared_error(y_test_original, y_pred_original)
    rsquare_original = r2_score(y_test_original, y_pred_original)
    exp_var_original = explained_variance_score(y_test_original, y_pred_original)

    # Calculate metrics
    mse = mean_squared_error(y_test, y_pred)
    explained_var = explained_variance_score(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    # Store the metrics
    mse_scores.append(mse)
    explained_var_scores.append(explained_var)
    outer_scores.append(r2)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    medae = median_absolute_error(y_test, y_pred)
    rmse_scores.append(rmse)
    mae_scores.append(mae)
    medae_scores.append(medae)
    print(f"Fold {len(outer_scores)}:")
    print(f"R^2 Score: {r2}", "rsqaure original ", rsquare_original)
    print(f"Mean Squared Error: {mse}", "original mse  = ", mse_original)
    print(f"Explained Variance: {explained_var}", "explained var original ", exp_var_original)
    print(f'Uncertainty in standard deviation : {y_std}')
    print("-" * 50)


print("explained_Variance :", np.mean(explained_var_scores))
print("Mean square Error: ", np.mean(mse_scores))
print("R square: ", np.mean(outer_scores))







from sklearn.feature_selection import SelectKBest, f_regression

kf = KFold(n_splits=5, shuffle=True, random_state=42)
scores = []

# Deciding number of top features to select
num_features_to_select = 20  # For example, adjust based on your needs

for train_index, test_index in kf.split(X):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y[train_index], y[test_index]

    # Scale the training data and transform the test data
    #scaler = RobustScaler()
    #X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    #X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)

    power = PowerTransformer(method='yeo-johnson', standardize=True)
    X_train_scaled = pd.DataFrame(power.fit_transform(X_train), columns=X.columns)
    X_test_scaled = pd.DataFrame(power.transform(X_test), columns=X.columns)

    # SelectKBest
    selector_kbest = SelectKBest(f_regression, k=num_features_to_select)
    X_train_kbest = selector_kbest.fit_transform(X_train_scaled, y_train)
    X_test_kbest = selector_kbest.transform(X_test_scaled)

    # Convert back to dataframe for consistency
    selected_kbest_features = X_train_scaled.columns[selector_kbest.get_support()]
    X_train_kbest = pd.DataFrame(X_train_kbest, columns=selected_kbest_features)
    X_test_kbest = pd.DataFrame(X_test_kbest, columns=selected_kbest_features)

    # Compute VIF on selected features
    vif_data = pd.DataFrame()
    vif_data["feature"] = X_train_kbest.columns
    vif_data["VIF"] = [variance_inflation_factor(X_train_kbest.values, i) for i in range(X_train_kbest.shape[1])]
    selected_features = vif_data[vif_data["VIF"] < 7]["feature"].tolist()

    # Filter your data based on VIF selection
    X_train_vif_selected = X_train_kbest[selected_features]
    X_test_vif_selected = X_test_kbest[selected_features]

    # Apply RFE with cross-validation on VIF selected features
    estimator = BayesianRidge()
    selector = RFECV(estimator, step=1, cv=5)
    selector.fit(X_train_vif_selected, y_train)
    selected_features_rfe = np.array(selected_features)[selector.support_].tolist()

    # Hyperparameter tuning on RFE selected features
    param_grid = {
        'alpha_1': [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
        'alpha_2': [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
        'lambda_1': [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
        'lambda_2': [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
        'max_iter': [400],
        'tol': [1.e-3, 1.e-5, 1.e-4]
    }

    grid = GridSearchCV(estimator, param_grid, cv=5, n_jobs=-1)
    grid.fit(X_train_vif_selected[selected_features_rfe], y_train)
    best_estimator = grid.best_estimator_

    X_test_final = X_test_vif_selected[selected_features_rfe]
    y_pred = best_estimator.predict(X_test_final)
    y_std = np.sqrt(1 / best_estimator.alpha_)
    # Calculate metrics
    mse = mean_squared_error(y_test, y_pred)
    explained_var = explained_variance_score(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    # Store the metrics
    mse_scores.append(mse)
    explained_var_scores.append(explained_var)
    outer_scores.append(r2)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    medae = median_absolute_error(y_test, y_pred)
    rmse_scores.append(rmse)
    mae_scores.append(mae)
    medae_scores.append(medae)
    print(f"Fold {len(outer_scores)}:")
    print(f"R^2 Score: {r2}")
    print(f"Mean Squared Error: {mse}")
    print(f"Explained Variance: {explained_var}")
    print(f'Uncertainty in standard deviation : {y_std}')
    print("-" * 50)



########### One by One model #################


from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.metrics import mean_squared_error, explained_variance_score, r2_score, mean_absolute_error, median_absolute_error
from sklearn.linear_model import BayesianRidge
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.feature_selection import  RFECV
from sklearn.preprocessing import PowerTransformer
from statsmodels.stats.outliers_influence import variance_inflation_factor

kf = KFold(n_splits=5, shuffle=True, random_state=42)
num_features_to_select = 20

from sklearn.impute  import SimpleImputer

imputer = SimpleImputer(strategy='mean')
data11_imputed = imputer.fit_transform(data11)
data11_ = pd.DataFrame(data11_imputed, columns=data11.columns)

from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
imputer = IterativeImputer(random_state=0)
data11_imputed = imputer.fit_transform(data11)
data11_ = pd.DataFrame(data11_imputed, columns=data11.columns)

#data11_.isnull().sum(axis=0)
#(data11 ==0).sum(axis=0)
constant = 0.0000009
data1 = data11.fillna(constant)
#data = np.log10(data1.replace(0, constant))
data = data1.replace(0,constant)
X = data.drop('BMI', axis= 1)
y = data['BMI']



# Initial placeholders for metrics
mse_scores = []
explained_var_scores = []
outer_scores = []
rmse_scores = []
mae_scores = []
medae_scores = []

for train_index, test_index in kf.split(X):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y[train_index], y[test_index]

    # Scaling using Power Transformer
    power = PowerTransformer(method='yeo-johnson', standardize=True)
    X_train_scaled = pd.DataFrame(power.fit_transform(X_train), columns=X.columns)
    X_test_scaled = pd.DataFrame(power.transform(X_test), columns=X.columns)

    # ------------------ SelectKBest ------------------
    selector_kbest = SelectKBest(f_regression, k=num_features_to_select)
    X_train_selected_kbest = selector_kbest.fit_transform(X_train_scaled, y_train)
    X_test_selected_kbest = selector_kbest.transform(X_test_scaled)

    selected_features_kbest = X_train_scaled.columns[selector_kbest.get_support()]
    X_train_selected_kbest = pd.DataFrame(X_train_selected_kbest, columns=selected_features_kbest)
    X_test_selected_kbest = pd.DataFrame(X_test_selected_kbest, columns=selected_features_kbest)

    # ------------------ VIF ------------------
    vif_data = pd.DataFrame()
    vif_data["feature"] = X_train_scaled.columns
    vif_data["VIF"] = [variance_inflation_factor(X_train_scaled.values, i) for i in range(X_train_scaled.shape[1])]
    selected_features_vif = vif_data[vif_data["VIF"] < 7]["feature"].tolist()

    X_train_selected_vif = X_train_scaled[selected_features_vif]
    X_test_selected_vif = X_test_scaled[selected_features_vif]

    # ------------------ RFECV ------------------
    estimator_rfe = BayesianRidge()
    selector_rfe = RFECV(estimator_rfe, step=1, cv=5)
    selector_rfe.fit(X_train_scaled, y_train)
    selected_features_rfe = X_train_scaled.columns[selector_rfe.support_]

    X_train_selected_rfe = X_train_scaled[selected_features_rfe]
    X_test_selected_rfe = X_test_scaled[selected_features_rfe]

    # Now, let's train and evaluate models for each feature selection method
    for method, X_train_selected, X_test_selected in [("SelectKBest", X_train_selected_kbest, X_test_selected_kbest),
                                                      ("VIF", X_train_selected_vif, X_test_selected_vif),
                                                      ("RFECV", X_train_selected_rfe, X_test_selected_rfe)]:

        estimator = BayesianRidge()
        param_grid = {
            'alpha_1': [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
            'alpha_2': [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
            'lambda_1': [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
            'lambda_2': [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
            'max_iter': [400],
            'tol': [1.e-3, 1.e-5, 1.e-4]
        }

        grid = GridSearchCV(estimator, param_grid, cv=5, n_jobs=-1)
        grid.fit(X_train_selected, y_train)
        best_estimator = grid.best_estimator_

        y_pred = best_estimator.predict(X_test_selected)
        y_std = np.sqrt(1 / best_estimator.alpha_)

        # Calculate and store metrics
        mse = mean_squared_error(y_test, y_pred)
        mse_scores.append(mse)
        explained_var_scores.append(explained_variance_score(y_test, y_pred))
        outer_scores.append(r2_score(y_test, y_pred))
        rmse_scores.append(np.sqrt(mse))
        mae_scores.append(mean_absolute_error(y_test, y_pred))
        medae_scores.append(median_absolute_error(y_test, y_pred))

        print(f"Using Feature Selection Method: {method}")
        print(f"Fold {len(outer_scores)}:")
        print(f"R^2 Score: {r2_score(y_test, y_pred)}")
        print(f"Mean Squared Error: {mse}")
        print(f"Explained Variance: {explained_variance_score(y_test, y_pred)}")
        print(f'Uncertainty in standard deviation : {y_std}')
        print("-" * 50)




folds = list(range(1, len(mse_scores) + 1))

# Function to plot metrics to avoid repetition
def plot_metric(folds, scores, color, metric_name):
    plt.figure(figsize=(12, 6))
    plt.plot(folds, scores, marker='o', color=color, label=f'{metric_name} per Fold')
    plt.title(f'{metric_name} over KFolds')
    plt.xlabel('Folds')
    plt.ylabel(metric_name)
    plt.legend()
    plt.grid(True)
    plt.show()

plot_metric(folds, mse_scores, 'blue', 'Mean Squared Error (MSE)')
plot_metric(folds, rmse_scores, 'cyan', 'Root Mean Squared Error (RMSE)')
plot_metric(folds, mae_scores, 'magenta', 'Mean Absolute Error (MAE)')
plot_metric(folds, medae_scores, 'yellow', 'Median Absolute Error (MedAE)')
plot_metric(folds, outer_scores, 'red', 'R^2 Score')
plot_metric(folds, explained_var_scores, 'green', 'Explained Variance')


def plot_learning_curve(estimator, title, X, y, cv=None):
    train_sizes, train_scores, test_scores = learning_curve(estimator, X, y, cv=cv, train_sizes=np.linspace(0.1, 1.0, 5))
    plt.figure()
    plt.title(title)
    plt.xlabel("Training examples")
    plt.ylabel("Score")
    train_scores_mean = np.mean(train_scores, axis=1)
    test_scores_mean = np.mean(test_scores, axis=1)
    plt.grid()
    plt.plot(train_sizes, train_scores_mean, 'o-', color="r", label="Training score")
    plt.plot(train_sizes, test_scores_mean, 'o-', color="g", label="Cross-validation score")
    plt.legend(loc="best")
    plt.show()

plot_learning_curve(BayesianRidge(), "Learning Curve - Bayesian Ridge", X, y, cv=5)

# 2. Feature Importance (Using Coefficients as Importance)
best_coef = best_estimator.coef_
plt.figure(figsize=(15, 5))
plt.bar(selected_features_rfe, best_coef)
plt.title("Feature Importance via Coefficients")
plt.xticks(rotation=45)
plt.ylabel("Coefficient Magnitude")
plt.show()

# 3. Standard Error (Already captured as `y_std` in your loop)

# If you want to plot the standard error, you can do so like this:
plt.figure()
plt.plot(folds, y_std, 'o-', color="purple", label="Standard Error across folds")
plt.title("Standard Error across folds")
plt.xlabel("Fold")
plt.ylabel("Standard Error")
plt.legend(loc="best")
plt.grid()
plt.show()





##### Simple RidgeRegression ########


from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.metrics import mean_squared_error, explained_variance_score, r2_score, mean_absolute_error, median_absolute_error
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, RFECV, GridSearchCV
from sklearn.preprocessing import PowerTransformer
from statsmodels.stats.outliers_influence import variance_inflation_factor

kf = KFold(n_splits=5, shuffle=True, random_state=42)
num_features_to_select = 20

from sklearn.impute  import SimpleImputer

imputer = SimpleImputer(strategy='mean')
data11_imputed = imputer.fit_transform(data11)
data11_ = pd.DataFrame(data11_imputed, columns=data11.columns)

#data11_.isnull().sum(axis=0)
#(data11 ==0).sum(axis=0)
constant = 0.0000009
data1 = data11.fillna(constant)
#data = np.log10(data1.replace(0, constant))
data = data1.replace(0,constant)
X = data.drop('BMI', axis= 1)
y = data['BMI']


feature_names = X.columns
outer_scores = []
mse_scores = []
explained_var_scores = []
rsquare_score = []
rmse_scores = []
mae_scores = []
medae_scores = []





from sklearn.impute  import SimpleImputer

imputer = SimpleImputer(strategy='mean')
data11_imputed = imputer.fit_transform(data11)
data11_ = pd.DataFrame(data11_imputed, columns=data11.columns)

#data11_.isnull().sum(axis=0)
#(data11 ==0).sum(axis=0)
constant = 0.0000009
data1 = data11.fillna(constant)
#data = np.log10(data1.replace(0, constant))
data = data1.replace(0,constant)
X = data.drop('BMI', axis= 1)
y = data['BMI']


feature_names = X.columns
outer_scores = []
mse_scores = []
explained_var_scores = []
rsquare_score = []
rmse_scores = []
mae_scores = []
medae_scores = []



from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.metrics import mean_squared_error, explained_variance_score, r2_score, mean_absolute_error, median_absolute_error
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.feature_selection import RFECV
from sklearn.preprocessing import PowerTransformer
from statsmodels.stats.outliers_influence import variance_inflation_factor

kf = KFold(n_splits=10, shuffle=True, random_state=42)
num_features_to_select = 20

# Initial placeholders for metrics
mse_scores = []
explained_var_scores = []
outer_scores = []
rmse_scores = []
mae_scores = []
medae_scores = []

for train_index, test_index in kf.split(X):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y[train_index], y[test_index]

    # Scaling using Power Transformer
    power = PowerTransformer(method='yeo-johnson', standardize=True)
    X_train_scaled = pd.DataFrame(power.fit_transform(X_train), columns=X.columns)
    X_test_scaled = pd.DataFrame(power.transform(X_test), columns=X.columns)

    # SelectKBest
    selector_kbest = SelectKBest(f_regression, k=num_features_to_select)
    X_train_selected_kbest = selector_kbest.fit_transform(X_train_scaled, y_train)
    X_test_selected_kbest = selector_kbest.transform(X_test_scaled)

    selected_features_kbest = X_train_scaled.columns[selector_kbest.get_support()]
    X_train_selected_kbest = pd.DataFrame(X_train_selected_kbest, columns=selected_features_kbest)
    X_test_selected_kbest = pd.DataFrame(X_test_selected_kbest, columns=selected_features_kbest)

    # VIF
    vif_data = pd.DataFrame()
    vif_data["feature"] = X_train_scaled.columns
    vif_data["VIF"] = [variance_inflation_factor(X_train_scaled.values, i) for i in range(X_train_scaled.shape[1])]
    selected_features_vif = vif_data[vif_data["VIF"] < 5]["feature"].tolist()

    X_train_selected_vif = X_train_scaled[selected_features_vif]
    X_test_selected_vif = X_test_scaled[selected_features_vif]

    # RFECV
    estimator_rfe = Ridge()
    selector_rfe = RFECV(estimator_rfe, step=1, cv=5)
    selector_rfe.fit(X_train_scaled, y_train)
    selected_features_rfe = X_train_scaled.columns[selector_rfe.support_]

    X_train_selected_rfe = X_train_scaled[selected_features_rfe]
    X_test_selected_rfe = X_test_scaled[selected_features_rfe]

    # Train and evaluate models for each feature selection method
    for method, X_train_selected, X_test_selected in [("SelectKBest", X_train_selected_kbest, X_test_selected_kbest),
                                                      ("VIF", X_train_selected_vif, X_test_selected_vif),
                                                      ("RFECV", X_train_selected_rfe, X_test_selected_rfe)]:

        estimator = Ridge()
        param_grid = {
            'alpha': [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000],
            'max_iter': [400],
            'tol': [1.e-3, 1.e-5, 1.e-4]
        }

        grid = GridSearchCV(estimator, param_grid, cv=5, n_jobs=-1)
        grid.fit(X_train_selected, y_train)
        best_estimator = grid.best_estimator_
        print(best_estimator)

        y_pred = best_estimator.predict(X_test_selected)

        # Calculate and store metrics
        mse = mean_squared_error(y_test, y_pred)
        mse_scores.append(mse)
        explained_var_scores.append(explained_variance_score(y_test, y_pred))
        outer_scores.append(r2_score(y_test, y_pred))
        rmse_scores.append(np.sqrt(mse))
        mae_scores.append(mean_absolute_error(y_test, y_pred))
        medae_scores.append(median_absolute_error(y_test, y_pred))

        print(f"Using Feature Selection Method: {method}")
        print(f"Fold {len(outer_scores)}:")
        print(f"R^2 Score: {r2_score(y_test, y_pred)}")
        print(f"Mean Squared Error: {mse}")
        print(f"Explained Variance: {explained_variance_score(y_test, y_pred)}")
        print("-" * 50)


print ("mse", np.mean(mse))
print("exp variance", np.mean(explained_var_scores))
print("medae", np.mean(outer_scores))



