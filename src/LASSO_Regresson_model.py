import numpy as np
import pandas as pd
import scipy.stats as stats
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler,  MinMaxScaler, RobustScaler
from autofeatselect import CorrelationCalculator, FeatureSelector, AutoFeatureSelect
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import LassoCV
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score, roc_curve, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import seaborn as sns
import os


'''
output_directory = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training'
# Example dataset (replace with your data)
#data = pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt", delimiter='\s+')
data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')
data_group2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T1.txt',sep='\s+')
#data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/log10_scaled_relative_abundance_control.txt', sep='\s+')
#data_group2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/log10_scaled_relative_abundance_patient_T1.txt', sep = '\s+')
data_group1.insert(0,"Condition",10)
data_group1.head()

#data_group2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T1.txt',sep='\s+')
data_group2.insert(0,"Condition",11)

data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T2.txt',sep='\s+')
data_group3.insert(0,"Condition",2)
#data1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')
#data1.insert(0,"Condition",0)
data1 = pd.concat([data_group1,data_group2])
constant = 1e-10
data = data1.fillna(constant)
#print(data)
# Separate features (X) and target (y)
X_non_train = data.drop('Condition', axis=1)
X_pd = pd.DataFrame(data.drop('Condition', axis=1))
print(X_pd)
features = X_non_train.columns   # ['feature_names']
print(features)
'''

output_directory = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training'
data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')
feature_data_1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
group1 = pd.concat([data_group1, feature_data_1])

data_group2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T1.txt',sep='\s+')
feature_data_2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')
#data_group2.insert(0,"Condition",1)
group2 = pd.concat([data_group2, feature_data_2])

data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T2.txt',sep='\s+')
feature_data_3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T2_Metadata.txt',sep='\s+')
#data_group3.insert(0,"Condition",2)
#feature_data_1.insert(0,"Condition",0)
#feature_data_2.insert(0,"Condition",1)
#feature_data_3.insert(0,"Condition",2)

#data1 = pd.concat([data_group1,data_group2])
data1 = pd.concat([group1,group2])
#print(data1)
constant = 1e-10
data = data1.fillna(constant)
data2 = data1.fillna(constant)
print(data2)
#X = data.drop('Condition', axis=1)
X_non_train = data.drop('BMI', axis=1)
#print(X_non_train)
#print(X.shape)
features = X_non_train.columns   # ['feature_names']
#print(features)
#y = data['Condition']
#y_un_scalled = data['BMI']
y = data['BMI']
#y_un_scalled = data['Condition']
#y_un_scalled = np.array(y_un_scalled)
# Split the data into training and testing sets
#X_train, X_test, y_train, y_test = train_test_split(X, y_binary, test_size=0.2, random_state=42)
#X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)
# Standardize features using StandardScaler
#scaler = StandardScaler()
scaler = RobustScaler()
#scaler=MinMaxScaler()
X = pd.DataFrame(scaler.fit_transform(X_non_train))
#y = pd.DataFrame(scaler.fit_transform(y_un_scalled.reshape(-1,1)))
#type(X)
#print(X)
'''
# Define the columns you want to plot
column1 = "Akkermansia"
column2 = "Alistipes"
# Create a jointplot
j = sns.jointplot(data=X_pd, x=column1, y=column2, kind="reg")
# Calculate and annotate Pearson correlation coefficient
pearsonr, _ = stats.pearsonr(X_pd[column1], X_pd[column2])
j.ax_joint.annotate(f"Pearsonr = {pearsonr:.2f}", xy=(0.6, 0.85), xycoords="axes fraction", fontsize=10)
plt.show()

#####
columns_to_plot = ["Akkermansia", "Alistipes"]  # Replace with your desired columns

# Create a pairplot
pairplot = sns.pairplot(X_pd[columns_to_plot], kind="reg")

# Add Pearson correlation coefficients to the plots
for i, j in zip(*plt.np.triu_indices_from(pairplot.axes, 1)):
    pairplot.axes[i, j].annotate(
        f"Pearsonr = {X_pd[columns_to_plot[i]].corr(X_pd[columns_to_plot[j]]):.2f}",
        (0.5, 0.85),
        xycoords="axes fraction",
        ha="center",
        fontsize=10,
    )

plt.show()
'''
#X_test_scaled = scaler.transform(X_test)
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_absolute_error,r2_score,mean_squared_error
def construct_model():
    # the list of classifiers to use
    regression_models = [
        LinearRegression(),
        Lasso(),
    ]
    linear_model_parameters = {}
    lasso_parameters = {
        'alpha': np.arange(0.00001, 1.0, 0.01),
        'max_iter':[1000000,2000000,3000000, 4000000, 5000000]
    }
    parameters = [
        linear_model_parameters,
        lasso_parameters
    ]
    data['estimators'] = []
    # iterate through each classifier and use GridSearchCV
    for i, regressor in enumerate(regression_models):
        clf = GridSearchCV(regressor,              # model
                  param_grid = parameters[i], # hyperparameters
                  scoring='neg_mean_absolute_error',         # metric for scoring
                  cv=10,
                  n_jobs=-1, error_score='raise', verbose=3)
        clf.fit(X_train, y_train)
        # add the clf to the estimators list
        data['estimators'].append((regressor.__class__.__name__, clf))

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
data = {}
construct_model()
for estimator in data['estimators']:
  print('Best Score for %s: %s' % (estimator[0], estimator[1].best_score_))
  print('Best Hyperparameters for %s: %s' % (estimator[0], estimator[1].best_params_))
  print("\n")
pd.DataFrame(data['estimators'][1][1].cv_results_)

# Detect the correlation between features and predicting variable
#print(X_train.head())

# Identify numeric columns
numeric_columns = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
print(numeric_columns)
corr_df_num, num_remove_list = CorrelationCalculator.numeric_correlations(X_train,features=numeric_columns,static_features=None, threshold=0.9)
print(features)
print(numeric_columns)
print(num_remove_list)
# Remove correlated features
num_feat = [c for c in features if c not in num_remove_list]
#feat_selection = FeatureSelector(modeling_type='Regressor', X_train=X_train, y_train=y_train, X_test=X_test,y_test=y_test, numeric_columns=num_feat, seed=24)
feat_selection = FeatureSelector(modeling_type='Regressor', X_train=X_train, y_train=y_train, X_test=X_test,y_test=y_test, numeric_columns=numeric_columns,categorical_columns=[], seed=24)
print(data)

estimator[1].fit(X_train[numeric_columns], y_train)

print(estimator[1])

lasso_importance = estimator[1].coef_
LASSO_feat_selection = feat_selection.lasso_importance_df(features=features, importance_threshold = 0.001)


for estimator in data['estimators']:
  print('Best Score for %s: %s' % (estimator[0], estimator[1].best_score_))
  print('Best Hyperparameters for %s: %s' % (estimator[0], estimator[1].best_params_))
  print("\n")
pd.DataFrame(data['estimators'][1][1].cv_results_)


for estimator in data['estimators']:
    print(estimator[0], "estimator = ", estimator[1], "<= estiamtor ")
    y_pred = estimator[1].predict(X_test)
    print("R^2 for %s: %s" %(estimator[0], r2_score(y_test, y_pred) ))
    print("MAE %s: %s"%(estimator[0], mean_absolute_error(y_test,y_pred)))
    print("RMSE %s: %s"%(   estimator[0], np.sqrt(mean_squared_error(y_test, y_pred))  ))
    mse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    mae = np.sqrt(mean_absolute_error(y_test, y_pred))
    print("\n")

# Labels for the metrics
metrics = ['R-squared', 'MAE', 'MSE']
# Corresponding values
values = [r2, mae, mse]
# Create a bar plot
bars = plt.bar(metrics, values, color=['blue', 'green', 'orange'])
# Add labels and title
plt.xlabel('Metrics')
plt.ylabel('Values')
plt.title('Model Evaluation Metrics')
# Add annotations to the bars
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.01, round(yval, 3), ha='center', va='bottom', fontsize=10)
# Show the plot
plt.show()

