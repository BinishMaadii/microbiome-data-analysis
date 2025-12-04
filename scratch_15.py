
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
from sklearn.feature_selection import mutual_info_regression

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

################

constant = 0.0000009
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
imputer = IterativeImputer(random_state=0)
data11_imputed = imputer.fit_transform(data11)
data11_ = pd.DataFrame(data11_imputed, columns=data11.columns)
#data = np.log(data11_.replace(0,constant))
dataas = (data11_.replace(0,constant))

#power = PowerTransformer(method='yeo-johnson', standardize=True) # No I did not power transform it
#data = pd.DataFrame(power.fit_transform(dataa), columns=dataa.columns) # No I did not

list = ['BMI', 'EDE-Q', 'serotonin', 'dopamine', 'kynurenine', 'hydroxytryptophan', 'GABA', 'tyramine', 'Akkermansia', 'Alistipes', 'Anaerostipes', 'Bacteroides', 'Barnesiella', 'Dialister', 'Eubacterium', 'Lachnoclostridium', 'Oscillibacter', 'Parabacteroides', 'Prevotella', 'Ruminiclostridium', 'Ruminococcus']
dataa = dataas[list]
total_features = dataas.columns
len(total_features)

#X = dataa.drop(['BMI','dopamine'], axis= 1)
X = dataas.drop(['BMI'], axis= 1)
y = dataas['BMI']
# Bootstrap parameters
n_iterations = 3000
n_samples = len(y)
bootstrap_mi_scores = np.zeros((n_iterations, X.shape[1]))
# Bootstrapping loop
for i in range(n_iterations):
    # Resample data with replacement
    sample_indices = np.random.choice(n_samples, n_samples, replace=True)
    X_resampled = X.iloc[sample_indices]
    y_resampled = y[sample_indices]
    # Compute MI scores on resampled data
    bootstrap_mi_scores[i] = mutual_info_regression(X_resampled, y_resampled)
# Compute mean, standard deviation, and 95% confidence intervals of bootstrapped MI scores
mean_mi_scores = np.mean(bootstrap_mi_scores, axis=0)
std_mi_scores = np.std(bootstrap_mi_scores, axis=0)
lower_bound = np.percentile(bootstrap_mi_scores, 2.5, axis=0)
upper_bound = np.percentile(bootstrap_mi_scores, 97.5, axis=0)
# Sorting indices based on mean MI scores
sorted_indices = np.argsort(mean_mi_scores)[::-1]
sorted_mean_scores = pd.Series(mean_mi_scores[sorted_indices], index=X.columns[sorted_indices])
sorted_std_scores = pd.Series(std_mi_scores[sorted_indices], index=X.columns[sorted_indices])
sorted_lower_bound = pd.Series(lower_bound[sorted_indices], index=X.columns[sorted_indices])
sorted_upper_bound = pd.Series(upper_bound[sorted_indices], index=X.columns[sorted_indices])
#print("Mean MI Scores:")
print("Mean MI Scores:", sorted_mean_scores, "lower bound", sorted_lower_bound, "upper bound", sorted_upper_bound)
print("\nStandard Deviation of MI Scores:")
print(sorted_std_scores)
print("\n95% Confidence Lower Bound:")
print(sorted_lower_bound)
print("\n95% Confidence Upper Bound:")
print(sorted_upper_bound)










features = X.columns
len(features)
Scalerr = StandardScaler()
dataas = pd.DataFrame(Scalerr.fit_transform(dataas), columns=dataas.columns)
from sklearn.feature_selection import mutual_info_regression
mi = mutual_info_regression(X, y)
mi_series = pd.Series(mi, index=X.columns).sort_values(ascending=False)
import matplotlib.pyplot as plt
plt.figure(figsize=(12, 8))
mi_series.plot(kind='bar')
plt.title('Mutual Information with target variable')
plt.show()

###################
# Compute MI scores
from sklearn.feature_selection import mutual_info_regression
mi_scores = mutual_info_regression(X, y)
sorted_indices = np.argsort(mi_scores)[::-1]
sorted_scores = pd.Series(mi_scores[sorted_indices], index=X.columns[sorted_indices])
print(sorted_scores)
plt.figure(figsize=(10, 8))
bars = plt.bar(sorted_scores.index, sorted_scores)
# Annotate bars with the percentage of the maximum MI score
max_score = max(mi_scores)
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width() / 2, height/2, f'{100 * height / max_score:.4f}%', ha='center',va='bottom', rotation=90)
plt.ylabel('MI Score')
plt.title('Feature Importance based on MI Scores')
plt.xticks(rotation=270)
plt.tight_layout()
plt.show()


####### Kfold Cross validation
#=====================
kf = KFold(n_splits=40, shuffle=True, random_state=42)
mi_scores_cv = pd.DataFrame(columns=X.columns)
fold_num = 0
for train_index, test_index in kf.split(X):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y[test_index]
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_train.columns)
    scaler_y = StandardScaler()
    y_train_scaled = pd.DataFrame(scaler_y.fit_transform(y_train.to_numpy().reshape(-1,1)).ravel())
    y_test_scaled = scaler_y.transform(y_test.to_numpy().reshape(-1, 1)).ravel()
    vif_data = pd.DataFrame()
    vif_data["feature"] = X_train.columns
    vif_data["VIF"] = [variance_inflation_factor(X_train_scaled.values, i) for i in range(X_train_scaled.shape[1])]
    selected_features_vif = vif_data[vif_data["VIF"] < 5]["feature"].tolist()
    #print(selected_features_vif)
    X_train_selected_vif = X_train_scaled[selected_features_vif]
    X_test_selected_vif = X_test_scaled[selected_features_vif]
    #y_train_selected_vif = y_train_scaled[selected_features_vif]
    mi_scores = mutual_info_regression(X_train_selected_vif, y_train_scaled)
    # Store scores only for selected features
    mi_scores_cv.loc[len(mi_scores_cv)] = np.nan  # add a new row with NaN values
    mi_scores_cv.loc[len(mi_scores_cv) - 1, selected_features_vif] = mi_scores  # populate the selected features with MI scores
# Average MI scores across all folds
mean_mi_scores = mi_scores_cv.mean()
mean_mi_scores = mean_mi_scores[(mean_mi_scores !=0) & (mean_mi_scores.notnull())]

# Sort features by their mean MI scores
sorted_scores = mean_mi_scores.sort_values(ascending=False)
print(sorted_scores)

colors = plt.cm.viridis(np.linspace(0, 1, len(sorted_scores)))
plt.figure(figsize=(10, 8))
bars = plt.bar(sorted_scores.index, sorted_scores, color = colors)
# Annotate bars with the percentage of the maximum MI score
max_score = max(mi_scores)
for idx, bar in enumerate(bars):
    height = bar.get_height()
    #plt.text(-5, 60, "Control Group", fontsize=15)
    plt.text(bar.get_x() + bar.get_width() / 2, height/2, f'{sorted_scores[idx]:.4f}', ha='center',va='bottom', rotation=90)
#plt.text(len(sorted_scores) - 0.5, 0, "Control Group", ha='right', va='bottom', fontsize=12)
y_upper_limit = max(sorted_scores) + 0.08 * max(sorted_scores)  # 5% above the highest bar
# Adjust the y-axis limits
plt.ylim(0, y_upper_limit)
# Adding "Control Group" text to the upper right corner
plt.text(len(sorted_scores)-0.9, y_upper_limit - 0.2 * y_upper_limit, "Control Group", ha='right', va='top', fontsize=20)  # placing it slightly below the top
plt.ylabel('Mutual Information (MI) Score', fontsize= 15)
plt.title('Features Selection  (VIF < 5 and MI Score)', fontsize=20)
plt.xticks(rotation=80, fontsize = 10)
plt.xlabel('Microbiome $&$ Metabolites', fontsize=15)
plt.tight_layout()
plt.show()
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/VIF_MI_score_control.pdf')




############################            Patient at Time 1 #######################


data_group2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T1.txt',sep='\s+')
#data_group2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_patient_T1.txtt',sep='\s+')
feature_data_2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')
data2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')
#data_group2.insert(0,"Condition",1)
onecolumn = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/one_column_patient1.csv', sep ='\s+')
data2 = pd.concat([onecolumn, feature_data_2], axis='columns')
data11 = pd.concat([data2,  data_group2], axis= 'columns')

constant = 0.0000009
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
imputer = IterativeImputer(random_state=0)
data11_imputed = imputer.fit_transform(data11)
data11_ = pd.DataFrame(data11_imputed, columns=data11.columns)
#data = np.log(data11_.replace(0,constant))
dataas = (data11_.replace(0,constant))

X = dataas.drop(['BMI'], axis= 1)
y = dataas['BMI']
##########
# Bootstrap parameters
n_iterations = 3000
n_samples = len(y)
bootstrap_mi_scores = np.zeros((n_iterations, X.shape[1]))
# Bootstrapping loop
for i in range(n_iterations):
    # Resample data with replacement
    sample_indices = np.random.choice(n_samples, n_samples, replace=True)
    X_resampled = X.iloc[sample_indices]
    y_resampled = y[sample_indices]
    # Compute MI scores on resampled data
    bootstrap_mi_scores[i] = mutual_info_regression(X_resampled, y_resampled)
# Compute mean, standard deviation, and 95% confidence intervals of bootstrapped MI scores
mean_mi_scores = np.mean(bootstrap_mi_scores, axis=0)
std_mi_scores = np.std(bootstrap_mi_scores, axis=0)
lower_bound = np.percentile(bootstrap_mi_scores, 2.5, axis=0)
upper_bound = np.percentile(bootstrap_mi_scores, 97.5, axis=0)
# Sorting indices based on mean MI scores
sorted_indices = np.argsort(mean_mi_scores)[::-1]
sorted_mean_scores = pd.Series(mean_mi_scores[sorted_indices], index=X.columns[sorted_indices])
sorted_std_scores = pd.Series(std_mi_scores[sorted_indices], index=X.columns[sorted_indices])
sorted_lower_bound = pd.Series(lower_bound[sorted_indices], index=X.columns[sorted_indices])
sorted_upper_bound = pd.Series(upper_bound[sorted_indices], index=X.columns[sorted_indices])
#print("Mean MI Scores:")
print("Mean MI Scores Patient at T1:", sorted_mean_scores, "lower bound", sorted_lower_bound, "upper bound", sorted_upper_bound)








kf = KFold(n_splits=40, shuffle=True, random_state=42)
mi_scores_cv = pd.DataFrame(columns=X.columns)
fold_num = 0
for train_index, test_index in kf.split(X):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y[test_index]
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_train.columns)
    scaler_y = StandardScaler()
    y_train_scaled = pd.DataFrame(scaler_y.fit_transform(y_train.to_numpy().reshape(-1,1)).ravel())
    y_test_scaled = scaler_y.transform(y_test.to_numpy().reshape(-1, 1)).ravel()
    vif_data = pd.DataFrame()
    vif_data["feature"] = X_train.columns
    vif_data["VIF"] = [variance_inflation_factor(X_train_scaled.values, i) for i in range(X_train_scaled.shape[1])]
    selected_features_vif = vif_data[vif_data["VIF"] < 5]["feature"].tolist()
    #print(selected_features_vif)
    X_train_selected_vif = X_train_scaled[selected_features_vif]
    X_test_selected_vif = X_test_scaled[selected_features_vif]
    #y_train_selected_vif = y_train_scaled[selected_features_vif]
    mi_scores = mutual_info_regression(X_train_selected_vif, y_train_scaled)
    # Store scores only for selected features
    mi_scores_cv.loc[len(mi_scores_cv)] = np.nan  # add a new row with NaN values
    mi_scores_cv.loc[len(mi_scores_cv) - 1, selected_features_vif] = mi_scores  # populate the selected features with MI scores
# Average MI scores across all folds
mean_mi_scores = mi_scores_cv.mean()
mean_mi_scores = mean_mi_scores[(mean_mi_scores !=0) & (mean_mi_scores.notnull())]
# Sort features by their mean MI scores
sorted_scores = mean_mi_scores.sort_values(ascending=False)
print(sorted_scores)
colors = plt.cm.viridis(np.linspace(0, 1, len(sorted_scores)))
plt.figure(figsize=(10, 8))
bars = plt.bar(sorted_scores.index, sorted_scores, color = colors)
# Annotate bars with the percentage of the maximum MI score
max_score = max(mi_scores)
for idx, bar in enumerate(bars):
    height = bar.get_height()
    #plt.text(-5, 60, "Control Group", fontsize=15)
    plt.text(bar.get_x() + bar.get_width() / 2, height/2, f'{sorted_scores[idx]:.4f}', ha='center',va='bottom', rotation=90)
#plt.text(len(sorted_scores) - 0.5, 0, "Control Group", ha='right', va='bottom', fontsize=12)
y_upper_limit = max(sorted_scores) + 0.08 * max(sorted_scores)  # 5% above the highest bar
# Adjust the y-axis limits
plt.ylim(0, y_upper_limit)
# Adding "Control Group" text to the upper right corner
plt.text(len(sorted_scores)-0.9, y_upper_limit - 0.2 * y_upper_limit, "Patient ($T_1$) Group", ha='right', va='top', fontsize=20)  # placing it slightly below the top
plt.ylabel('Mutual Information (MI) Score', fontsize= 15)
plt.title('Features Selection  (VIF < 5 and MI Score)', fontsize=20)
plt.xticks(rotation=80, fontsize = 10)
plt.xlabel('Microbiome $&$ Metabolites', fontsize=15)
plt.tight_layout()
plt.show()
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/VIF_MI_score_patient_T1.pdf')

################ Patient at Time T2 #####################


data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T2.txt',sep='\s+')
#data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_patient_T2.txtt',sep='\s+')
feature_data_3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T2_Metadata.txt',sep='\s+')
onecolumn = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/one_column_patient2.csv', sep ='\s+')
#group4 = pd.concat([data_group3, feature_data_3], axis=0)
data2 = pd.concat([onecolumn, feature_data_3], axis='columns')
data11 = pd.concat([data2,  data_group3], axis= 'columns')
constant = 0.0000009
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
imputer = IterativeImputer(random_state=0)
data11_imputed = imputer.fit_transform(data11)
data11_ = pd.DataFrame(data11_imputed, columns=data11.columns)
#data = np.log(data11_.replace(0,constant))
dataas = (data11_.replace(0,constant))

X = dataas.drop(['BMI'], axis= 1)
y = dataas['BMI']

########## Bootstrapping #######
n_iterations = 3000
n_samples = len(y)
bootstrap_mi_scores = np.zeros((n_iterations, X.shape[1]))
# Bootstrapping loop
for i in range(n_iterations):
    # Resample data with replacement
    sample_indices = np.random.choice(n_samples, n_samples, replace=True)
    X_resampled = X.iloc[sample_indices]
    y_resampled = y[sample_indices]
    # Compute MI scores on resampled data
    bootstrap_mi_scores[i] = mutual_info_regression(X_resampled, y_resampled)
# Compute mean, standard deviation, and 95% confidence intervals of bootstrapped MI scores
mean_mi_scores = np.mean(bootstrap_mi_scores, axis=0)
std_mi_scores = np.std(bootstrap_mi_scores, axis=0)
lower_bound = np.percentile(bootstrap_mi_scores, 2.5, axis=0)
upper_bound = np.percentile(bootstrap_mi_scores, 97.5, axis=0)
# Sorting indices based on mean MI scores
sorted_indices = np.argsort(mean_mi_scores)[::-1]
sorted_mean_scores = pd.Series(mean_mi_scores[sorted_indices], index=X.columns[sorted_indices])
sorted_std_scores = pd.Series(std_mi_scores[sorted_indices], index=X.columns[sorted_indices])
sorted_lower_bound = pd.Series(lower_bound[sorted_indices], index=X.columns[sorted_indices])
sorted_upper_bound = pd.Series(upper_bound[sorted_indices], index=X.columns[sorted_indices])
#print("Mean MI Scores:")
print("Mean MI Scores Patient at T2:", sorted_mean_scores, "lower bound", sorted_lower_bound, "upper bound", sorted_upper_bound)
kf = KFold(n_splits=40, shuffle=True, random_state=42)
mi_scores_cv = pd.DataFrame(columns=X.columns)
fold_num = 0
for train_index, test_index in kf.split(X):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y[test_index]
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_train.columns)
    scaler_y = StandardScaler()
    y_train_scaled = pd.DataFrame(scaler_y.fit_transform(y_train.to_numpy().reshape(-1,1)).ravel())
    y_test_scaled = scaler_y.transform(y_test.to_numpy().reshape(-1, 1)).ravel()
    vif_data = pd.DataFrame()
    vif_data["feature"] = X_train.columns
    vif_data["VIF"] = [variance_inflation_factor(X_train_scaled.values, i) for i in range(X_train_scaled.shape[1])]
    selected_features_vif = vif_data[vif_data["VIF"] < 5]["feature"].tolist()
    #print(selected_features_vif)
    X_train_selected_vif = X_train_scaled[selected_features_vif]
    X_test_selected_vif = X_test_scaled[selected_features_vif]
    #y_train_selected_vif = y_train_scaled[selected_features_vif]
    mi_scores = mutual_info_regression(X_train_selected_vif, y_train_scaled)
    # Store scores only for selected features
    mi_scores_cv.loc[len(mi_scores_cv)] = np.nan  # add a new row with NaN values
    mi_scores_cv.loc[len(mi_scores_cv) - 1, selected_features_vif] = mi_scores  # populate the selected features with MI scores
# Average MI scores across all folds
mean_mi_scores = mi_scores_cv.mean()
mean_mi_scores = mean_mi_scores[(mean_mi_scores !=0) & (mean_mi_scores.notnull())]
# Sort features by their mean MI scores
sorted_scores = mean_mi_scores.sort_values(ascending=False)
print(sorted_scores)
colors = plt.cm.viridis(np.linspace(0, 1, len(sorted_scores)))
plt.figure(figsize=(10, 8))
bars = plt.bar(sorted_scores.index, sorted_scores, color = colors)
# Annotate bars with the percentage of the maximum MI score
max_score = max(mi_scores)
for idx, bar in enumerate(bars):
    height = bar.get_height()
    #plt.text(-5, 60, "Control Group", fontsize=15)
    plt.text(bar.get_x() + bar.get_width() / 2, height/2, f'{sorted_scores[idx]:.4f}', ha='center',va='bottom', rotation=90)
#plt.text(len(sorted_scores) - 0.5, 0, "Control Group", ha='right', va='bottom', fontsize=12)
y_upper_limit = max(sorted_scores) + 0.08 * max(sorted_scores)  # 5% above the highest bar
# Adjust the y-axis limits
plt.ylim(0, y_upper_limit)
# Adding "Control Group" text to the upper right corner
plt.text(len(sorted_scores)-0.9, y_upper_limit - 0.2 * y_upper_limit, "Patient ($T_2$) Group", ha='right', va='top', fontsize=20)  # placing it slightly below the top
plt.ylabel('Mutual Information (MI) Score', fontsize= 15)
plt.title('Features Selection  (VIF < 5 and MI Score)', fontsize=20)
plt.xticks(rotation=80, fontsize = 10)
plt.xlabel('Microbiome $&$ Metabolites', fontsize=15)
plt.tight_layout()
plt.show()
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/VIF_MI_score_patient_T2.pdf')














from statsmodels.stats.outliers_influence import variance_inflation_factor
vif_data = pd.DataFrame()
vif_data["feature"] = dataas.columns
vif_data["VIF"] = [variance_inflation_factor(dataas.values, i) for i in range(dataas.shape[1])]
print(vif_data)


feature_names = X.columns
outer_scores = []
mse_scores = []
explained_var_scores = []
rsquare_score = []
rmse_scores = []
mae_scores = []
medae_scores = []

X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=10,random_state=42)

import numpy as np
from sklearn.model_selection import RandomizedSearchCV
import xgboost as xgb
param_dist = {
    'alpha_1': [0.001,1200], #[1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 50, 100, 150, 200, 250,
                           #300, 315, 330, 350, 370, 400,500,600,700,800,900,1000,1050,1100,1200,1300],
    'alpha_2': [1e-6, 1000], #[1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 50, 100, 150, 200, 250,
                           #300, 315, 330, 350, 370, 400,500,600,700,800,900,1000,1050,1100,1200,1300],
    'lambda_1':  [4, 1200], #[1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 50, 100, 150, 200, 250,
                            #300, 315, 330, 350, 370, 400,500,600,700,800,900,1000,1050,1100,1200,1300],
    'lambda_2': [ 1e-5, 800 ], #[1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 50, 100, 150, 200, 250,
                            #300, 315, 330, 350, 370, 400,500,600,700,800,900,1000,1050,1100,1200,1300],
    'max_iter': [700,1800],  # [400, 500, 600, 700, 800, 900, 1000, 1100],
    'tol': [1.e-6, 1e-1],  # I added 1.e-2 at 25 folds this was nice
    'compute_score': [True],
}

# Define the XGBRegressor model
#xgb_model = xgb.XGBRegressor()
baysianRidge_model = BayesianRidge()
# Define the RandomizedSearchCV
random_search = RandomizedSearchCV(
    baysianRidge_model,
    param_distributions=param_dist,
    n_iter=1000,  # Number of parameter settings that are sampled (change this based on your computational capacity)
    scoring='neg_mean_squared_error',  # or whatever metric you want to use
    cv=10,  # Number of cross-validation folds (adjust based on your dataset size)
    verbose=1,
    n_jobs=-1,  # Use all CPU cores
    random_state=42
)
scaler = StandardScaler()  # with 25
# scaler = RobustScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)
scaler_y = StandardScaler()
# scaler_y = RobustScaler()
y_train = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).ravel()
y_test = scaler_y.transform(y_test.values.reshape(-1, 1)).ravel()
# Assuming X_train and y_train are your data
random_search.fit(X_train_scaled, y_train)
print("Best Parameters:", random_search.best_params_)
print("Best Score:", -random_search.best_score_)  # Since we used negative MSE, negate it to get the actual MSE



from sklearn.model_selection import train_test_split
X_trainval, X_test, y_trainval, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()  # with 25
# scaler = RobustScaler()
X_trainval = pd.DataFrame(scaler.fit_transform(X_trainval), columns=X_trainval.columns)
X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)
scaler_y = StandardScaler()
# scaler_y = RobustScaler()
y_trainval = scaler_y.fit_transform(y_trainval.values.reshape(-1, 1)).ravel()
y_test = scaler_y.transform(y_test.values.reshape(-1, 1)).ravel()

random_search.fit(X_trainval, y_trainval)
best_model = random_search.best_estimator_
predictions = best_model.predict(X_test_scaled)
# Now evaluate the performance on the test set
from sklearn.metrics import mean_squared_error, r2_score

#y_pred_original = scaler_y.inverse_transform(predictions)
#y_test_original = scaler_y.inverse_transform(y_test)
#mse_original = mean_squared_error(y_test_original, y_pred_original)
#rsquare_original = r2_score(y_test_original, y_pred_original)
#exp_var_original = explained_variance_score(y_test_original, y_pred_original)

mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)
expt = explained_variance_score(y_test, predictions)
print(f"Mean Squared Error on Test Set: {mse}")
print(f"R^2 Score on Test Set: {r2}", "exp_variance", expt)

