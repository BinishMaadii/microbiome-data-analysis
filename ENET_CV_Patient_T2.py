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
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import ElasticNetCV
from sklearn.metrics import r2_score, mean_squared_error, explained_variance_score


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

#len(feature_data_3.columns)
#constant = 0.0000009
#data11_ = data11.fillna(constant)
#dataas = (data11_.replace(0,constant))

#from sklearn.preprocessing import PowerTransformer
#scaler = PowerTransformer(method='yeo-johnson')
#data_scaled= pd.DataFrame(scaler.fit_transform(dataas), columns=dataas.columns)

#from sklearn.preprocessing import QuantileTransformer
#transformer = QuantileTransformer(output_distribution='normal', random_state=42,n_quantiles=67)
##data_scaled = pd.DataFrame(transformer.fit_transform(dataas), columns=dataas.columns)
#data_scaled = pd.DataFrame(transformer.fit_transform(data11_), columns=data11_.columns)

constant = 0.0000009
data11_ = data11.fillna(constant)
dataas = (data11_.replace(0,constant))
#data_s = np.log1p(dataas)


data_patient_T2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Simulated_data_Patient_T2.csv')
data_patient_T2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Simulated_data_Patient_T2_original.csv')
data_patient_T2

data_scaled= data_patient_T2

import seaborn as sns
sns.pairplot(data_patient_T2)
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/pairplot_ENET_CV_patient_T2_simulated.pdf')


#from sklearn.preprocessing import StandardScaler
#scaler = StandardScaler()
#data_scaled = pd.DataFrame(scaler.fit_transform(data_patient_T2),columns=data_patient_T2.columns)
#data_scaled_ = pd.DataFrame(scaler.fit_transform(dataas),columns=dataas.columns)


#data_s = pd.DataFrame(scaler.fit_transform(dataas),columns=dataas.columns)

#from sklearn.preprocessing import PowerTransformer
#scaler = PowerTransformer(method='yeo-johnson')
#data_scaled= pd.DataFrame(scaler.fit_transform(dataas), columns=dataas.columns)

from sklearn.preprocessing import QuantileTransformer
transformer = QuantileTransformer(output_distribution='normal', random_state=42,n_quantiles=5000) # quantile  = 67
#data_scaled = pd.DataFrame(transformer.fit_transform(data_patient_T2), columns=data_patient_T2.columns)
data_scaled = pd.DataFrame(transformer.fit_transform(dataas), columns=dataas.columns)

#from sklearn.preprocessing import MaxAbsScaler # first StandardScaler then this
#transformer = MaxAbsScaler()
#data_scaled = pd.DataFrame(transformer.fit_transform(data_s), columns=data_s.columns)

mean_vector = np.mean(data_scaled, axis=0)
covariance_matrix = np.cov(data_scaled, rowvar=False)
num_samples = 5000
np.random.seed(42)
multivariate_samples = np.random.multivariate_normal(mean_vector, covariance_matrix, num_samples)
samples_df = pd.DataFrame(multivariate_samples, columns=data_scaled.columns)


#scaler_std = StandardScaler()
#samples_df_std = pd.DataFrame(scaler_std.fit_transform(samples_df), columns=samples_df.columns)

list_of_features = samples_df.columns
len(list_of_features)
X = samples_df.drop(['BMI'], axis= 1)
y = samples_df['BMI']

microbiome_names = [
    'Akkermansia', 'Alistipes', 'Anaerostipes', 'Bacteroides', 'Barnesiella',
    'Bifidobacterium', 'Blautia', 'Collinsella', 'Dialister', 'Erysipelatoclostridium',
    'Eubacterium', 'Faecalibacterium', 'Lachnoclostridium', 'Oscillibacter',
    'Parabacteroides', 'Prevotella', 'Ruminiclostridium', 'Ruminococcus'
]
# Create a new DataFrame with columns selected from the original DataFrame
microbiome = samples_df[microbiome_names]
microbiome.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/microbiome_ENET_CV_patient_T2.txt', sep='\t',index=False)

metabolite = samples_df.drop(microbiome_names,axis=1)
metabolite

metabolite.to_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/metabolite_ENET_CV_patient_T2.csv",sep='\t' ,index=False)

X.to_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Features_ENET_CV_patient_T2.csv", index=False)

#X= data_scaled.drop(['BMI'],axis=1)
#y=data_scaled['BMI']

X_main, X_val, y_main, y_val = train_test_split(X, y, test_size=0.2, random_state=42) # it is 0.2
# Split the data into train and validation sets
X_train, X_test, y_train, y_test = train_test_split(X_main, y_main, test_size=0.2, random_state=42) # 0.2
y_train_scaled = y_train



###############  OLD MODEL without inverse Transformation ###########
pipeline = Pipeline([
    ('en', ElasticNetCV(l1_ratio=[0.1,0.2,0.4,0.3,0.4,0.5,0.6,0.7,0.8, 0.9,0.95,1],
                        n_alphas=500, max_iter=10000, tol=0.0001, cv=10, n_jobs=-1, selection='random', random_state=42, fit_intercept=False)) # alpha was 100 and 50 sets
])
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

###########

best_alpha = pipeline.named_steps['en'].alpha_
best_l1_ratio = pipeline.named_steps['en'].l1_ratio_
feature_coefficients = pipeline.named_steps['en'].coef_
intercept = pipeline.named_steps['en'].intercept_

print(f'Best alpha: {best_alpha}')
print(f'Best l1_ratio: {best_l1_ratio}')
print(f'Feature coefficients: {feature_coefficients}')
print(f'Intercept: {intercept}')


scores_r2 = cross_val_score(ElasticNet(alpha=best_alpha,l1_ratio=best_l1_ratio,max_iter=10000,tol=0.0001), X_val, y_val, cv=10, scoring='r2')
print("Validation Mean R^2:", np.round((scores_r2.mean())*100))
print("Standard Deviation:", np.round((scores_r2.std())*100))
#######
scores_ev = cross_val_score(ElasticNet(alpha=best_alpha,l1_ratio=best_l1_ratio,max_iter=10000,tol=0.0001), X_val, y_val, cv=10, scoring='explained_variance')
print("Validation Mean Explained Variance:", np.round((scores_ev.mean())*100))
print("Standard Deviation:", np.round((scores_ev.std())*100))


scores_r2 = cross_val_score(ElasticNet(alpha=best_alpha,l1_ratio=best_l1_ratio,max_iter=10000,tol=0.0001), X_val, y_val, cv=10, scoring='r2')
print("Validation Mean R^2:", (scores_r2.mean()))
print("Standard Deviation:", (scores_r2.std()))
#######
scores_ev = cross_val_score(ElasticNet(alpha=best_alpha,l1_ratio=best_l1_ratio,max_iter=10000,tol=0.0001), X_val, y_val, cv=10, scoring='explained_variance')
print("Validation Mean Explained Variance:", (scores_ev.mean()))
print("Standard Deviation:", (scores_ev.std()))


scores_r2 = cross_val_score(ElasticNet(alpha=best_alpha,l1_ratio=best_l1_ratio,max_iter=10000,tol=0.0001), X_val, y_val, cv=5, scoring='r2')
print("Validation Mean R^2:", (scores_r2.mean()))
print("Standard Deviation:", (scores_r2.std()))
#######
scores_ev = cross_val_score(ElasticNet(alpha=best_alpha,l1_ratio=best_l1_ratio,max_iter=10000,tol=0.0001), X_val, y_val, cv=5, scoring='explained_variance')
print("Validation Mean Explained Variance:", (scores_ev.mean()))
print("Standard Deviation:", (scores_ev.std()))

#########   Updated Model  #######


scaler_y = QuantileTransformer(output_distribution='normal', random_state=42,n_quantiles=5000)
y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).ravel()


pipeline = Pipeline([('scaler', QuantileTransformer(output_distribution='normal', random_state=42,n_quantiles=5000)),
    ('en', ElasticNetCV(l1_ratio=[0.1,0.2,0.3,0.4,0.45,0.5,0.55,0.6,0.7,0.8,0.9,0.95,1],
                        n_alphas=100, max_iter=3000000, tol=0.00001, cv=10, n_jobs=-1, selection='cyclic', random_state=42)) # alpha was 100 and 50 sets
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

scores_r2 = cross_val_score(ElasticNet(alpha=best_alpha,l1_ratio=best_l1_ratio,max_iter=300000,tol=0.0001), X_val, y_val, cv=10, scoring='r2')
print("Validation Mean R^2 5:", (scores_r2.mean()))
print("Standard Deviation:", (scores_r2.std()))
#######
scores_ev = cross_val_score(ElasticNet(alpha=best_alpha,l1_ratio=best_l1_ratio,max_iter=300000,tol=0.0001), X_val, y_val, cv=10, scoring='explained_variance')
print("Validation Mean Explained Variance 5:", (scores_ev.mean()))
print("Standard Deviation:", (scores_ev.std()))

scores_mse = -cross_val_score(ElasticNet(alpha=best_alpha,l1_ratio=best_l1_ratio,max_iter=300000,tol=0.0001), X_val, y_val, cv=10, scoring='neg_mean_squared_error')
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

####################

feature_weights = pipeline.named_steps['en'].coef_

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
                 round(yval, 4), ha='center', va='bottom', color='k', rotation=50, fontsize=10)
    else:
        ax.text(bar.get_x() + bar.get_width()/2, yval - 0.1,
                 round(yval, 4), ha='center', va='bottom', color='k', rotation=50, fontsize=10)

ax.set_title('Features Weight (Patients at $T_2$)', fontsize=20)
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

plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Feature_weights_ENET_CV_patient_T2_plot.pdf')
feature_weights_df.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Feature_weights_ENET_CV_patient_T2.csv', index=False)

###############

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

plt.title('Learning Curve for ElasticNetCV Patient 2')
plt.xlabel('Number of Training Samples')
plt.ylabel('R2 Score')
plt.legend(loc='best')
plt.grid()
plt.show()
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Learning_curve_ENET_CV_patient_T2_plot.pdf')


#############

residuals = y_test - y_pred_test_scaled
plt.figure(figsize=(10,6))
plt.scatter(y_pred_test_scaled, residuals, alpha=0.5)
plt.title('Residual Plot Patient T2')
plt.xlabel('Predicted Values')
plt.ylabel('Residuals')
plt.axhline(y=0, color='r', linestyle='--') # This draws the line y=0
plt.show()
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Residual_ENET_CV_patient_T2_plot.pdf')


#############

import statsmodels.api as sm
residuals_train = y_train - y_pred_train_scaled
residuals_test = y_test - y_pred_test_scaled

sm.qqplot(residuals_test, line='45')
plt.title("Q-Q plot Patient T2 ")
plt.show()

plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/QQ_ENET_CV_patient_T2_plot.pdf')

#####################


import shap
# Initialize explainer
explainer = shap.Explainer(pipeline.named_steps['en'], X_train)
# Compute SHAP values for X_train
shap_values = explainer(X_train)
print("Shape of SHAP values:", shap_values.shape)
print("Shape of X_train:", X_train.shape)
shap.summary_plot(shap_values, X_train)
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/SHAP_ENET_CV_Patient_T2.pdf')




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
plt.title('Plot of SHAP Values per Feature Patient T2')
plt.xlabel('SHAP Value')
plt.ylabel('Features')
#plt.show()
plt.tight_layout()
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/SHAP_ENET_CV_Patient_T2_quanitification.pdf')







##### Error Analysis
from sklearn.cluster import KMeans
# Perform KMeans clustering
kmeans = KMeans(n_clusters=15, n_init=10, random_state=42)
kmeans.fit(X_train)
# Get cluster centers
X_train_summary = kmeans.cluster_centers_
#X_train_summary = shap.kmeans(X_train, 15)  # use 50 clusters, larger clusters, larger information
explainer = shap.KernelExplainer(pipeline.named_steps['en'].predict, X_train_summary)
#explainer = shap.KernelExplainer(pipeline.named_steps['en'].predict, X_train) # using full size of Xtrain can be computationally exausting
shap_values_test = explainer.shap_values(X_test) # this step takes longer time

#### After this identification of error starts  #####

residuals = y_test - y_pred_test_scaled

large_errors = residuals.abs() > 2  # this 2 is fully subjective choice, I need to check with domain experts of SHAP
error_indices = large_errors[large_errors].index #

#### ONce identified error, next step is to pin point which feature is causing error

#### Adding all errors for global insight of features
shap.summary_plot(shap_values_test[large_errors], X_test.loc[error_indices])

### This plot will tell whether features when combined with other features lead to an increase of error?
feature_names = X.columns
feature_names
shap.dependence_plot("Ruminococcus", shap_values_test, X_test)  # I can run this for all of features

feature_names = X.columns
# Set the number of rows and columns for the subplots
n_cols = 10
n_rows = len(feature_names) // n_cols + (len(feature_names) % n_cols > 0)
# Create a larger figure to hold all the subplots
fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 5 * n_rows))
# Ensure axes is always a 2D array, even if there's only one row
if n_rows == 1:
    axes = axes.reshape(1, -1)
for idx, feature in enumerate(feature_names):
    row_idx = idx // n_cols
    col_idx = idx % n_cols
    ax = axes[row_idx, col_idx]
    # Create the SHAP dependence plot for the feature, using the specified axis
    shap.dependence_plot(feature, shap_values_test, X_test, ax=ax)
# If there are any leftover axes (due to an odd number of features), remove them
for idx in range(len(feature_names), n_rows * n_cols):
    row_idx = idx // n_cols
    col_idx = idx % n_cols
    fig.delaxes(axes[row_idx, col_idx])

plt.tight_layout()
plt.show()


########## Dependence plot ###########

feature_names = X.columns
# Set the number of rows and columns for the subplots
n_cols = 7
n_rows = len(feature_names) // n_cols + (len(feature_names) % n_cols > 0)
# Create a larger figure to hold all the subplots
fig, axes = plt.subplots(n_rows, n_cols, figsize=(40, 3 * n_rows))
# Ensure axes is always a 2D array, even if there's only one row
if n_rows == 1:
    axes = axes.reshape(1, -1)

for idx, feature in enumerate(feature_names):
    row_idx = idx // n_cols
    col_idx = idx % n_cols
    ax = axes[row_idx, col_idx]
    ax.tick_params(axis='x', which='major', pad=10)
    # Create the SHAP dependence plot for the feature, using the specified axis
    shap.dependence_plot(feature, shap_values_test, X_test, ax=ax)
# If there are any leftover axes (due to an odd number of features), remove them
for idx in range(len(feature_names), n_rows * n_cols):
    row_idx = idx // n_cols
    col_idx = idx % n_cols
    fig.delaxes(axes[row_idx, col_idx])
# Adjust spacing between subplots
plt.subplots_adjust(wspace=0.6, hspace=1.2)  # spacing between each plot
plt.tight_layout()
plt.show()
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/SHAP_all_values.pdf')







 ########### Final Attempt
valid_error_indices = [i for i in error_indices if 0 <= i < len(X_test)]
shap.initjs()
force_plot = shap.force_plot(explainer.expected_value, shap_values_test[i], X_test.iloc[i], show=False)
shap_html = shap.getjs() + force_plot.html()
with open("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/shap_htm.html", 'r') as file:
    canvas_content = file.read()
# Insert the SHAP force plot in the placeholder
canvas_content = canvas_content.replace("<!-- SHAP content will be inserted here -->", shap_html)

with open("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/force_plot_standalone.html", "w") as f:
    f.write(canvas_content)

