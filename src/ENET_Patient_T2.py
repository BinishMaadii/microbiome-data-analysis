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
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import ElasticNet
from skopt import BayesSearchCV

data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T2.txt',sep='\s+')
#data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_patient_T2.txtt',sep='\s+')
feature_data_3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T2_Metadata.txt',sep='\s+')
onecolumn = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/one_column_patient2.csv', sep ='\s+')
#group4 = pd.concat([data_group3, feature_data_3], axis=0)
data2 = pd.concat([onecolumn, feature_data_3], axis='columns')
data11 = pd.concat([data2,  data_group3], axis= 'columns')
#data11.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Patients_after_therapy.txt', sep='\t', index=False)
selected_features= pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Patient_T2_MI_kfold.txt', sep ='\s+')
selected_predictors = pd.concat([data11[selected_features.iloc[:,0]], data11['BMI']], axis='columns')

len(feature_data_3.columns)
#constant = 0.000009
#data11_ = data11.fillna(constant)
#dataas = (data11_.replace(0,constant))

from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
constant = 0.0000009
imputer = IterativeImputer(random_state=0)
data11_imputed = imputer.fit_transform(data11)
data11_ = pd.DataFrame(data11_imputed, columns=data11.columns)
dataas = (data11_.replace(0,constant))




#from sklearn.preprocessing import PowerTransformer
#scaler = PowerTransformer(method='yeo-johnson')
#data_scaled= pd.DataFrame(scaler.fit_transform(dataas), columns=dataas.columns)


#from sklearn.preprocessing import StandardScaler
#scaler = StandardScaler()
#data_scaled = pd.DataFrame(scaler.fit_transform(data_patient_T2),columns=data_patient_T2.columns)
#data_scaled = pd.DataFrame(scaler.fit_transform(dataas),columns=dataas.columns)

#from sklearn.preprocessing import MinMaxScaler
#scaler = MinMaxScaler()
#data_scaled = pd.DataFrame(scaler.fit_transform(data_patient_T2),columns=data_patient_T2.columns)
#data_scaled = pd.DataFrame(scaler.fit_transform(data_scaled_),columns=data_scaled_.columns)

from sklearn.preprocessing import QuantileTransformer # this works for T2
transformer = QuantileTransformer(output_distribution='normal', random_state=42,n_quantiles=1000)
data_scaled = pd.DataFrame(transformer.fit_transform(dataas), columns=dataas.columns)
#data_scaled = pd.DataFrame(transformer.fit_transform(data11_), columns=data11_.columns)


#from sklearn.preprocessing import MinMaxScaler
#scaler = MinMaxScaler()
#data_scaled = pd.DataFrame(scaler.fit_transform(data_patient_T2),columns=data_patient_T2.columns)
#data_scaled = pd.DataFrame(scaler.fit_transform(data_scaled_),columns=data_scaled_.columns)


mean_vector = np.mean(data_scaled, axis=0)
covariance_matrix = np.cov(data_scaled, rowvar=False)
num_samples = 5000
np.random.seed(42)
multivariate_samples = np.random.multivariate_normal(mean_vector, covariance_matrix, num_samples)
samples_df = pd.DataFrame(multivariate_samples, columns=data_scaled.columns)

list_of_features = samples_df.columns
len(list_of_features)
X = samples_df.drop(['BMI'], axis= 1)
y = samples_df['BMI']

X.to_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/k_fold_Features_ENET_Patient_T2.csv", index=False)


X_main, X_val, y_main, y_val = train_test_split(X, y, test_size=0.15, random_state=42) # it was 0.15

kf = KFold(n_splits=10, shuffle=True, random_state=42)
#param_dist = {'tol': [1e-3,1e-1], 'max_iter': [300,800], 'lambda_2': [1e-4,10,100,500,800,1000], 'lambda_1': [0.00001,10,100,500,800,1000], 'compute_score': [True], 'alpha_2': [1e-4,10,100,500,800,1000], 'alpha_1': [1e-4,10,100,500,800,1000]}
#param_dist = {'tol': [1e-5,1e-4,1e-3,1e-2,1e-1], 'max_iter': [300,900], 'lambda_2': [1e-6,1e-5,1e-4,1e-3,1e-2,1e-1], 'lambda_1': [1e-6,1e-5,1e-4,1e-3,1e-2,1e-1], 'compute_score': [True], 'alpha_2': [1e-6,1e-5,1e-4,1e-3,1e-2,1e-1], 'alpha_1': [1e-6,1e-5,1e-4,1e-3,1e-2,1e-1]}
#param_dist = {'tol': [0.001, 0.01, 0.1, 0.5], 'max_iter': [300,900], 'lambda_2': [1e-6,1e-5,1e-4,1e-3,1e-2,1e-1], 'lambda_1': [1e-07, 1e-06, 1e-05, 0.0001, 0.001], 'compute_score': [True], 'alpha_2': [1e-07, 1e-06, 1e-05, 0.001, 0.01, 0.1], 'alpha_1': [0.05, 0.1, 0.15]}
'''
param_dist = {
    'tol': [0.0001,0.001, 0.01],
    'max_iter': [300,1000],
    'alpha': [1e-03, 0.0002, 0.001, 0.01, 0.1, 0.5, 1, 2, 5],
    'l1_ratio': np.linspace(0.01, 1, 10)
}
'''
from skopt.space import Real
param_dist = {
    #'tol': Real(0.0001, 0.001, prior='log-uniform'),
    'max_iter': [1000, 5000],  # This is integer and discrete
    'tol': [0.0001, 0.001, 0.0015, 0.002, 0.0025, 0.01, 0.1],
    #'alpha': Real(1e-03, 5, prior='log-uniform'),
    'alpha': [0.0001, 0.0002, 0.001, 0.01, 0.1, 0.5, 1, 2, 5],
    'l1_ratio': Real(0.01, 1, prior='uniform')
}

from sklearn.pipeline import Pipeline
fold_results = []
for train_index, test_index in kf.split(X):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]
    y_train_scaled = y_train
    # Scale the target variable for training set and keep the transformer
    #y_scaler =  QuantileTransformer(output_distribution='normal', random_state=42,n_quantiles=3500)
    #y_train_scaled = y_scaler.fit_transform(y_train.values.reshape(-1, 1)).ravel()
    y_train_scaled = y_train
    pipeline = Pipeline([
        #('scaler', QuantileTransformer(output_distribution='normal', random_state=42,n_quantiles=3500)),
        ('en', ElasticNet(max_iter=10000))
    ])
    param_dist_pipeline = {'en__' + key: value for key, value in param_dist.items()}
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
    #y_pred_train_original = y_pred_train_scaled
    #y_pred_train_original = y_scaler.inverse_transform(y_pred_train_scaled.reshape(-1, 1)).ravel()
    y_pred_train_original = y_pred_train_scaled
    # Transform y_test using the transformer fitted on y_train
    #y_test_scaled = y_test
    #y_test_scaled = y_scaler.transform(y_test.values.reshape(-1, 1)).ravel()
    y_test_scaled = y_test
    y_pred_test_scaled = random_search.predict(X_test)
    y_pred_test_original = y_pred_test_scaled

    #y_pred_test_original = y_scaler.inverse_transform(y_pred_test_scaled.reshape(-1, 1)).ravel()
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




####  For making combined effect



# Creating a list of dictionaries to simulate the fold_results from the provided data

fold_results_different_set = [
    {"best_params": {"en__alpha": 0.0002, "en__l1_ratio": 0.18695920914062034, "en__max_iter": 5000, "en__tol": 0.1}},
    {"best_params": {"en__alpha": 0.0002, "en__l1_ratio": 0.01, "en__max_iter": 5000, "en__tol": 0.0001}},
    {"best_params": {"en__alpha": 0.0002, "en__l1_ratio": 0.01, "en__max_iter": 1000, "en__tol": 0.0001}},
    {"best_params": {"en__alpha": 0.0002, "en__l1_ratio": 0.01, "en__max_iter": 1000, "en__tol": 0.0001}},
    {"best_params": {"en__alpha": 0.0001, "en__l1_ratio": 0.01, "en__max_iter": 5000, "en__tol": 0.1}},
    {"best_params": {"en__alpha": 0.0002, "en__l1_ratio": 0.6854785035967633, "en__max_iter": 1000, "en__tol": 0.0001}},
    {"best_params": {"en__alpha": 0.0001, "en__l1_ratio": 0.01, "en__max_iter": 5000, "en__tol": 0.1}},
    {"best_params": {"en__alpha": 0.0002, "en__l1_ratio": 0.01, "en__max_iter": 3511, "en__tol": 0.0001}},
    {"best_params": {"en__alpha": 0.0002, "en__l1_ratio": 0.01, "en__max_iter": 1000, "en__tol": 0.0001}},
    {"best_params": {"en__alpha": 0.0001, "en__l1_ratio": 1.0, "en__max_iter": 1000, "en__tol": 0.0001}}
]

# Initialize lists to store hyperparameters from each fold
alphas = []
l1_ratios = []
max_iters = []
tols = []

# Extracting the best parameters from each fold
for fold in fold_results_different_set:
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

print(mean_alpha," " , mean_l1_ratio, " " ,mean_max_iter, " " ,mean_tol)



scores = cross_val_score(ElasticNet(alpha=mean_alpha, l1_ratio=mean_l1_ratio, tol=mean_tol, max_iter=2851), X_val, y_val, cv=5, scoring='neg_mean_squared_error')
print(f"Validation Mean MSE: , {-scores.mean():.4f}")
print(f"Standard Deviation: , {scores.std():.4f}")
########
scores_r2 = cross_val_score(ElasticNet(alpha=mean_alpha, l1_ratio=mean_l1_ratio, tol=mean_tol, max_iter=2851), X_val, y_val, cv=5, scoring='r2')
print(f"Validation Mean R^2: , {scores_r2.mean():.4f}")
print(f"Standard Deviation: , {scores_r2.std():.4f}")
#######
scores_ev = cross_val_score(ElasticNet(alpha=mean_alpha, l1_ratio=mean_l1_ratio, tol=mean_tol, max_iter=2851), X_val, y_val, cv=5, scoring='explained_variance')
print(f"Validation Mean Explained Variance:, {scores_ev.mean():.4f}")
print(f"Standard Deviation: , {scores_ev.std():.4f}")



#Found it
print(random_search.best_estimator_)
print(random_search.best_params_)
estimator_best = random_search.best_estimator_
intercept = estimator_best.named_steps['en'].intercept_
print("intercept", intercept)

scores = cross_val_score(random_search.best_estimator_, X_val, y_val, cv=5, scoring='neg_mean_squared_error')
print("Validation Mean MSE:", -scores.mean())
print("Standard Deviation:", scores.std())
########
scores_r2 = cross_val_score(random_search.best_estimator_, X_val, y_val, cv=5, scoring='r2')
print("Validation Mean R^2:", scores_r2.mean())
print("Standard Deviation:", scores_r2.std())
#######
scores_ev = cross_val_score(random_search.best_estimator_, X_val, y_val, cv=5, scoring='explained_variance')
print("Validation Mean Explained Variance:", scores_ev.mean())
print("Standard Deviation:", scores_ev.std())


n= X.shape[0]
p= X.shape[1]

print(p)
print(n)
adjusted_r2 = 1-(1-scores_r2) * (n-1)/(n-p-1)
print(adjusted_r2.mean())



# Assuming 'random_search' is your BayesSearchCV object

best_model = ElasticNet(alpha=mean_alpha, l1_ratio=mean_l1_ratio, tol=mean_tol, max_iter=2851) # random_search.best_estimator_.named_steps['en']
best_model.fit(X_val, y_val)
feature_weights = best_model.coef_
feature_weights
'''

feature_names = X.columns
feature_weights_df = pd.DataFrame({
    'Feature': feature_names,
    'Weight': feature_weights
}).sort_values(by='Weight', ascending=False)
import matplotlib.pyplot as plt
feature_weights_df.set_index('Feature').plot(kind='bar', figsize=(12, 6))
plt.title('Feature Weights from ElasticNet')
plt.ylabel('Weight')
plt.show()
'''

import matplotlib.pyplot as plt
import numpy as np
# Create a DataFrame for feature weights
feature_names = X.columns
feature_weights_df = pd.DataFrame({
    'Feature': feature_names,
    'Weight': best_model.coef_  # You should have this from previous steps
}).sort_values(by='Weight', ascending=False)
print("Feature weights  = ", feature_weights_df)

df_weight = {
    "Name": ["dopamine", "Alistipes", "Faecalibacterium", "hydroxytryptophan", "Bacteroides",
             "Collinsella", "Blautia", "Dialister", "Prevotella", "GABA",
             "acetate", "Bifidobacterium", "Anaerostipes", "Akkermansia", "EDE-Q",
             "tyramine", "Ruminiclostridium", "Oscillibacter", "propionate", "butyrate",
             "serotonin", "Barnesiella", "Lachnoclostridium", "Parabacteroides", "Ruminococcus",
             "Eubacterium", "Erysipelatoclostridium", "kynurenine"],
    "Value": [0.850291, 0.590453, 0.492982, 0.453552, 0.362038, 0.248724, 0.206992, 0.200538,
              0.168732, 0.144662, 0.139828, 0.137012, 0.107792, 0.047936, 0.031669, -0.021041,
              -0.041684, -0.106701, -0.156505, -0.194080, -0.196206, -0.224249, -0.256717,
              -0.267811, -0.271470, -0.273765, -0.420678, -1.470792]
}
weight_feature = pd.DataFrame(df_weight)
feature_weights_df.to_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/valid_k_fold_Weights_model_ENET_Patient_T2.csv", index=False)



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
                 round(yval, 4), ha='center', va='bottom', color='k', rotation=50, fontsize=12)
    else:
        ax.text(bar.get_x() + bar.get_width()/2, yval - 0.1,
                 round(yval, 4), ha='center', va='bottom', color='k', rotation=50, fontsize=12)

ax.set_title('Features Weight  (Patients at $T_2$)', fontsize=20)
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
fig.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/valid_k_fold_Elastic_Net_Model_feature_Patient_T2.pdf")

fig.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/k_fold_Elastic_Net_Model_feature_Patient_T2.pdf")


import shap
# Initialize explainer
#best_model = random_search.best_estimator_.named_steps['en']
#explainer = shap.Explainer(random_search.best_estimator_.named_steps['en'], X_main)
explainer = shap.Explainer(best_model,X_val)
# Compute SHAP values for X_train
plt.figure()
shap_values = explainer(X_val)
#print("Shape of SHAP values:", shap_values.shape)
#print("Shape of X_train:", X_main.shape)
plt.figure(figsize=(10, 8))
#sns.swarmplot(data=shap_df, orient='h', size=2)
#plt.title('Swarm Plot of SHAP Values per Feature')
#plt.xlabel('SHAP Value', fontsize = 17)
plt.ylabel('Features', fontsize = 17)
plt.xlabel("SHAP value (Impact on model output)", fontsize =17)
#plt.show()
shap.summary_plot(shap_values, X_val)
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/valid_k_fold_SHAP_ENET_CV_Patient_T2.pdf')



fig = plt.figure(figsize=(15, 13))  # Adjust the figure size as needed
shap.plots.waterfall(shap_values[0],max_display=15)
plt.subplots_adjust(left=0.3, bottom=0.1, right=1, top=0.9, wspace=None, hspace=None)
#plt.title("Predictors contribution per instance (Control)", fontsize = 20)
plt.tight_layout()  # This can also help
plt.show()
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/valid_k_fold_SHAP_ENET_Patient_T2_percent.pdf')



fig = plt.figure(figsize=(15, 13))  # Adjust the figure size as needed
shap.plots.waterfall(shap_values[0],max_display=X_val.shape[1])
plt.subplots_adjust(left=0.3, bottom=0.1, right=1, top=0.9, wspace=None, hspace=None)
#plt.title("Predictors contribution per instance (Control)", fontsize = 20)
plt.tight_layout()  # This can also help
plt.show()
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/all_valid_k_fold_SHAP_ENET_Patient_T2_percent.pdf')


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






import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
# Convert the SHAP values to a format suitable for Seaborn
shap_values_array = shap_values.values  # this extracts the array of SHAP values
shap_feature_names = shap_values.feature_names  # this gets the feature names
# Create a DataFrame with the SHAP values and feature names
shap_df = pd.DataFrame(shap_values_array, columns=shap_feature_names)

sampled_shap_df = shap_df.sample(frac=0.1, random_state=1)

# Now you can create a swarmplot with the correct DataFrame
plt.figure(figsize=(14, 10))
sns.stripplot(data=shap_df, orient='h', size=1.0, marker='*', linewidth=0.01, palette='Spectral') # swarmplot sampled_shap_df, shap_df, smaller marker size = 2
#sns.violinplot(data=sampled_shap_df, orient='h')
#plt.title('SHAP Values per Feature Patient T1')
plt.xlabel('SHAP Value', fontsize=17)
plt.ylabel('Features', fontsize=17)
plt.tight_layout()
plt.show()
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/k_fold_SHAP_ENET_CV_Patient_T2_quanitification.pdf')

