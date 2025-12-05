import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import LassoCV
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score, roc_curve, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import seaborn as sns
import os

output_directory = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training'
# Example dataset (replace with your data)
#data = pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt", delimiter='\s+')
data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')
data_group2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T1.txt',sep='\s+')
data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T2.txt',sep='\s+')

feature_data_1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
feature_data_2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')
feature_data_3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T2_Metadata.txt',sep='\s+')

# Get the number of columns in the dataset
      ############## Scatter Plot ############
#subset = data_group1.iloc[1:,:]
#subset = data_group2.iloc[1:,:]
subset3 = data_group3.iloc[1:,:]
num_columns = subset3.shape[1]
#print(num_columns)
subset1 = pd.DataFrame(data_group1.iloc[1:,:])
num_columns1 = subset1.shape[1]

subset2 = pd.DataFrame(data_group2.iloc[1:,:])
num_columns2 = subset2.shape[1]


feature_subset1 = pd.DataFrame(feature_data_1.iloc[1:,:])
num_feature_subset = feature_subset1.shape[1]

feature_subset2 = pd.DataFrame(feature_data_2.iloc[1:,:])
num_feature_subset2 = feature_subset2.shape[1]

feature_subset3 = pd.DataFrame(feature_data_3.iloc[1:,:])
num_feature_subset3 = feature_subset3.shape[1]

'''
# Create scatter plots between different pairs of columns  For the self-scatter plotting ####
for i in range(num_columns):
    for j in range(i + 1, num_columns):  # Start from i+1 to avoid duplicate pairs
        plt.figure(figsize=(8, 6))  # Adjust the figure size as needed
        plt.scatter(subset.iloc[:, i], subset.iloc[:, j])
        #plt.xlabel(f'Column {i + 1}')
        #plt.ylabel(f'Column {j + 1}')
        #plt.title(f'Scatter Plot: Column {i + 1} vs Column {j + 1}')
        plt.xlabel(subset.columns[i])
        plt.ylabel(subset.columns[j])
        plot_figure = os.path.join(output_directory,  f"Scatter_plot:_patient_T2_{subset.columns[i]}_vs_{subset.columns[j]}.pdf")
        plt.savefig(plot_figure)
        #######################################
# Create scatter plots between different pairs of columns  For the self-scatter plotting ####
    for j in range(num_feature_subset1):
        for i in range(num_columns):
            plt.figure(figsize=(8, 6))  # Adjust the figure size as needed
            plt.scatter(subset.iloc[:, i], feature_subset1.iloc[:, i])
            plt.xlabel(subset.columns[i])
            plt.ylabel(feature_subset1.columns[i])
            plot_figure = os.path.join(output_directory,  f"Scatter_plot_patient_T1_{subset.columns[i]}_vs_{feature_subset1.columns[j]}.pdf")
            plt.savefig(plot_figure)

'''
        ############################### Microbiome vs Metabolites control   ###################
import os
from itertools import product
# Create a directory to save the scatter plots
#output_directory = "scatter_plots_output"
output_directory = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training'
os.makedirs(output_directory, exist_ok=True)
for para1, para2 in product(subset1.columns,feature_subset1.columns):
    plt.figure(figsize=(8, 6))
    plt.scatter(subset1[para1], feature_subset1[para2])
    plt.xlabel(para1)
    plt.ylabel(para2)
    plt.title(f"Scatter Plot: {para1} vs {para2}")
        # Save the scatter plot with a descriptive filename
    plot_filename = f"Scatter_control_{para1}_vs_{para2}.pdf"
    plot_filepath = os.path.join(output_directory, plot_filename)
    plt.savefig(plot_filepath)
    plt.close()

############################### Microbiome vs Metabolites Patient at T1 ###################

import os
from itertools import product
# Create a directory to save the scatter plots
#output_directory = "scatter_plots_output"
output_directory = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training'
os.makedirs(output_directory, exist_ok=True)
for para1, para2 in product(subset2.columns,feature_subset2.columns):
    print(para1, para2)
    plt.figure(figsize=(8, 6))
    plt.scatter(subset2[para1], feature_subset2[para2])
    plt.xlabel(para1)
    plt.ylabel(para2)
    plt.title(f"Scatter Plot: {para1} vs {para2}")
        # Save the scatter plot with a descriptive filename
    plot_filename = f"Scatter_patient_T1_{para1}_vs_{para2}.pdf"
    plot_filepath = os.path.join(output_directory, plot_filename)
    plt.savefig(plot_filepath)
    plt.close()
############################### Microbiome vs Metabolites Patient at T2 ###################
import os
from itertools import product
# Create a directory to save the scatter plots
#output_directory = "scatter_plots_output"
output_directory = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training'
os.makedirs(output_directory, exist_ok=True)
for para1, para2 in product(subset3.columns,feature_subset3.columns):
    plt.figure(figsize=(8, 6))
    plt.scatter(subset3[para1], feature_subset3[para2])
    plt.xlabel(para1)
    plt.ylabel(para2)
    plt.title(f"Scatter Plot: {para1} vs {para2}")
        # Save the scatter plot with a descriptive filename
    plot_filename = f"Scatter_patient_T2_{para1}_vs_{para2}.pdf"
    plot_filepath = os.path.join(output_directory, plot_filename)
    plt.savefig(plot_filepath)
    plt.close()
###############################



data_group1.insert(0,"Condition",0)
data_group1.head()

data_group2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T1.txt',sep='\s+')
data_group2.insert(0,"Condition",1)
data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T2.txt',sep='\s+')
data_group3.insert(0,"Condition",2)
feature_data_1.insert(0,"Condition",0)
feature_data_2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')
feature_data_2.insert(0,"Condition",1)
feature_data_3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T2_Metadata.txt',sep='\s+')
feature_data_3.insert(0,"Condition",2)

data1 = pd.concat([data_group1,data_group2])

constant = 1e-10

controls  = pd.concat([data_group1,feature_data_1])
patient_T1 = pd.concat([data_group2,feature_data_2])
patient_T2 = pd.concat([feature_data_3,feature_data_3])

#controls.head()
#print (controls)

data = data1.fillna(constant)
#data = controls.fillna(constant)

'''
from sklearn.impute import KNNImputer
imputer = KNNImputer(n_neighbors=2)
imputed_controls = imputer.fit_transform(controls)
'''

                                ###########################################################################
                                  ####################### Feature Selection ############################
                                ###########################################################################
'''
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import Lasso
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, roc_curve, auc, confusion_matrix
from sklearn.datasets import load_diabetes
# Separate features (X) and target (y)
X = data.drop('Condition', axis=1)
features = X.columns   # ['feature_names']
print(features)

y = data['Condition']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', Lasso(max_iter=10000000))
])

search = GridSearchCV(pipeline,
                      {'model__alpha': np.arange(0.001, 10, 0.1)},
                      cv=5, scoring="neg_mean_squared_error", verbose=3
                      )
search.fit(X_train, y_train)
print(search.best_params_)
coefficients = search.best_estimator_.named_steps['model'].coef_
importance = np.abs(coefficients)
print(importance)
print("Selected ", np.array(features)[importance > 0])
print("Dropped  ", np.array(features)[importance == 0])

'''

                                ###########################################################################
#imputed_controls.head()
#data_group1.head()

# Separate features (X) and target (y)
X = data.drop('Condition', axis=1)
features = X.columns   # ['feature_names']
print(features)
y = data['Condition']

'''
# Example dataset
data = pd.read_csv("Metadata.txt", delimiter='\s+')

# Separate features (X) and target (y)
X = data.drop('dopamine', axis=1)
y = data['dopamine']
'''
# Convert y to binary classification (example threshold, adjust as needed)
#y_binary = np.where(y > y.median(), 1, 0)

# Split the data into training and testing sets
#X_train, X_test, y_train, y_test = train_test_split(X, y_binary, test_size=0.2, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)
# Standardize features using StandardScaler
#scaler = StandardScaler() #
#scaler = MinMaxScaler()
scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
'''
# Hyperparameter tuning using cross-validation
from sklearn.model_selection import GridSearchCV
loglinear = LogisticRegression (max_iter = 10000) # {'C': [0.001, 0.01, 0.1, 1, 10, 100]
param_grid = [{'C': np.logspace(-4,4,20), 'penalty': ['l1', 'l2', 'elasticnet'], 'solver': ['lbfgs', 'newton=cg', 'sag', 'saga', 'liblinear', 'newton-cholesky'], 'max_iter': [10000,200000,100000,50000000] }]
#clf = GridSearchCV(LogisticRegression(penalty='l1', solver='liblinear'), param_grid, cv=5)
clf  =GridSearchCV (loglinear, param_grid=param_grid, cv =5,verbose=True,n_jobs=-1)
#clf.fit(X_train_scaled, y_train)
#best_clf=clf.fit(X,y)
best_clf = clf.fit(X_train, y_train)
# Best hyperparameters
print (best_clf.best_estimator_)
print(f'accuracy - : {best_clf.score(X_train,y_train):.3f}')
best_C = clf.best_params_['C']
best_penalty = clf.best_params_['penalty']
best_solver = clf.best_params_['max_iter']
print ("best_C  = ",best_C, " best penalty =  ", best_penalty, "best solver  = ", best_solver)
'''

# Create a Logistic Regression model with L1 regularization
lasso_model = LogisticRegression(penalty='l1', solver='liblinear', random_state=42,C=1, max_iter=1000000,fit_intercept=True,class_weight=None,multi_class='auto')
# Train the model on the training data
lasso_model.fit(X_train_scaled, y_train)
# Make predictions on the testing data
y_pred = lasso_model.predict(X_test_scaled)
y_prob = lasso_model.predict_proba(X_test_scaled)[:, 1]  # Probabilities for ROC curve
# Evaluate the model
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)
#print("Mean Squared Error:", mse)
#print("R-squared:", r2)
#print("ROC-AUC:", roc_auc)
# Labels for the metrics
metrics = ['Mean Squared Error', 'R-squared', 'ROC-AUC']
# Corresponding values
values = [mse, r2, roc_auc]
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
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Model_Metric.pdf")


# Visualize feature coefficients
plt.figure(figsize=(8, 6))
plt.barh(X.columns, lasso_model.coef_[0])
plt.xlabel('Coefficient Value')
plt.ylabel('Feature')
plt.title('Feature Coefficients used in training')
plt.tight_layout()
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Feature_Coefficients.pdf")



# ROC curve
roc_auc = roc_auc_score(y_test, y_prob)
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (AUC = %0.2f)' % roc_auc)
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic')
plt.legend(loc="lower right")
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Roc_CURVE.pdf")

# Learning rate and cost function relation
learning_rates = np.logspace(-5, 0, num=6)
costs = []

for lr in learning_rates:
    model = LogisticRegression(penalty='l1', solver='liblinear', random_state=42, C=1/lr)
    model.fit(X_train_scaled, y_train)
    costs.append(model.score(X_train_scaled, y_train))

plt.figure(figsize=(8, 6))
plt.plot(learning_rates, costs, marker='o')
plt.xscale('log')
plt.xlabel('Learning Rate')
plt.ylabel('Accuracy')
plt.title('Learning Rate vs Accuracy')
plt.tight_layout()
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Learning_Rate.pdf")

# Ensemble Method: Random Forest Classifier
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train_scaled, y_train)

# Make predictions on the testing data
y_pred_rf = rf_model.predict(X_test_scaled)
y_prob_rf = rf_model.predict_proba(X_test_scaled)[:, 1]

# Evaluate the Random Forest model
roc_auc_rf = roc_auc_score(y_test, y_prob_rf)
print("Random Forest ROC-AUC:", roc_auc_rf)

# Confusion matrix for Random Forest
cm_rf = confusion_matrix(y_test, y_pred_rf)

# Convert confusion matrix values to percentages
cm_percentage_rf = (cm_rf / cm_rf.sum(axis=1)[:, np.newaxis]) * 100

print("Random Forest Confusion Matrix (Percentage):")
print(cm_percentage_rf)

# Visualize confusion matrix for Random Forest
plt.figure(figsize=(6, 6))
sns.heatmap(cm_percentage_rf, annot=True, fmt='.1f', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Random Forest Confusion Matrix (Percentage)')
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Confustion_Matrix.pdf")


#### Regularization path plot#######

from sklearn.linear_model import lasso_path
alphas_lasso, coefs_lasso, _ = lasso_path(X_train, y_train)

plt.figure(figsize=(10, 6))
for i in range(coefs_lasso.shape[0]):
    plt.plot(-np.log10(alphas_lasso), coefs_lasso[i], label=X_train.columns[i])

plt.xlabel('-log(alpha)')
plt.ylabel('Coefficient Value')
plt.title('LASSO Regularization Path')
plt.legend()
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Regularization_path.pdf")

######## Variance Inflation Factor #####

from statsmodels.stats.outliers_influence import variance_inflation_factor

vif = pd.DataFrame()
vif['Feature'] = X_train.columns
vif['VIF'] = [variance_inflation_factor(X_train.values, i) for i in range(X_train.shape[1])]

plt.figure(figsize=(10, 6))
plt.barh(vif['Feature'], vif['VIF'])
plt.xlabel('VIF Value')
plt.ylabel('Feature')
plt.title('VIF Values')
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Variance_inflation_factor.pdf")



#########   Residual Plot for  LASSO learning pattern  ######## I am not sure whether that makes sense or not


# Initialize LASSO regression with cross-validated alpha selection
lasso = LassoCV(cv=5)

# Fit the LASSO model on the training data
lasso.fit(X_train_scaled, y_train)

# Get the optimal alpha value
optimal_alpha = lasso.alpha_

# Get the selected features
selected_features = X.columns[lasso.coef_ != 0]

# Make predictions on the test data
y_pred = lasso.predict(X_test_scaled)

# Calculate Mean Squared Error
mse = mean_squared_error(y_test, y_pred)


y_pred = lasso.predict(X_test)
residuals = y_test - y_pred

plt.figure(figsize=(8, 6))
plt.scatter(y_pred, residuals)
plt.axhline(y=0, color='red', linestyle='--')
plt.xlabel('Predicted Values')
plt.ylabel('Residuals')
plt.title('Residual Plot')
plt.show()



############   CooK's Distance Plot ############

from statsmodels.graphics.regressionplots import plot_leverage_resid2
import statsmodels.api as sm
#plot_leverage_resid2(lasso)

# Calculate predictions and residuals
y_pred = lasso.predict(X_test_scaled)
residuals = y_test - y_pred

# Cook's Distance Calculation
influence = lasso.get_influence()
cooks_d = influence.cooks_distance[0]

# Plot Cook's Distance
plt.figure(figsize=(8, 6))
plt.stem(cooks_d, markerfmt=".")
plt.xlabel('Observation Index')
plt.ylabel("Cook's Distance")
plt.title("Cook's Distance Plot")
plt.show()

plt.show()




##################### Correct but without Ensemble Method ######




import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score, roc_curve, confusion_matrix
import matplotlib.pyplot as plt



# Example dataset (replace with your data)
data = pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt", delimiter='\s+')

# Separate features (X) and target (y)
X = data.drop('dopamine', axis=1)
y = data['dopamine']

'''
# Example dataset (replace with your data)
data = pd.read_csv("Metadata.txt", delimiter='\s+')

# Separate features (X) and target (y)
X = data.drop('dopamine', axis=1)
y = data['dopamine']
'''

# Convert y to binary classification (example threshold, adjust as needed)
y_binary = np.where(y > y.median(), 1, 0)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y_binary, test_size=0.2, random_state=42)

# Standardize features using StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Create a Logistic Regression model with L1 regularization
lasso_model = LogisticRegression(penalty='l1', solver='liblinear', random_state=42)

# Train the model on the training data
lasso_model.fit(X_train_scaled, y_train)

# Make predictions on the testing data
y_pred = lasso_model.predict(X_test_scaled)
y_prob = lasso_model.predict_proba(X_test_scaled)[:, 1]  # Probabilities for ROC curve

# Evaluate the model
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)
print("Mean Squared Error:", mse)
print("R-squared:", r2)
print("ROC-AUC:", roc_auc)

# Visualize feature coefficients
plt.figure(figsize=(8, 6))
plt.barh(X.columns, lasso_model.coef_[0])
plt.xlabel('Coefficient Value')
plt.ylabel('Feature')
plt.title('Feature Coefficients')
plt.tight_layout()
plt.show()

# ROC curve
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (AUC = %0.2f)' % roc_auc)
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic')
plt.legend(loc="lower right")
plt.show()

# Learning rate and cost function relation
learning_rates = np.logspace(-5, 0, num=6)
costs = []

for lr in learning_rates:
    model = LogisticRegression(penalty='l1', solver='liblinear', random_state=42, C=1/lr)
    model.fit(X_train_scaled, y_train)
    costs.append(model.score(X_train_scaled, y_train))

plt.figure(figsize=(8, 6))
plt.plot(learning_rates, costs, marker='o')
plt.xscale('log')
plt.xlabel('Learning Rate')
plt.ylabel('Accuracy')
plt.title('Learning Rate vs Accuracy')
plt.tight_layout()
plt.show()

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
#print("Confusion Matrix:")
#print(cm)

import seaborn as sns
# Visualize confusion matrix
plt.figure(figsize=(6, 6))
#sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
sns.heatmap(((cm / cm.sum(axis=1)[:, np.newaxis]) * 100), annot=True, fmt='.4f', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.show()

# Convert confusion matrix values to percentages
#cm_percentage = (cm / cm.sum(axis=1)[:, np.newaxis]) * 100

#print("Confusion Matrix (Percentage):")
#print(cm_percentage)

# Visualize confusion matrix
#plt.figure(figsize=(6, 6))
#sns.heatmap(cm_percentage, annot=True, fmt='.1f', cmap='Blues')
#plt.xlabel('Predicted')
#plt.ylabel('True')
#plt.title('Confusion Matrix (Percentage)')
#plt.show()

################## This works well##### This works well##### This works well##### This works well
 ##### This works well##### This works well##### This works well##### This works well##### This works well

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score, roc_curve
import matplotlib.pyplot as plt

# Example dataset (replace with your data)
#data = pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt", delimiter='\s+')

data = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')
#print(data)
# Separate features (X) and target (y)
X = data.drop('Akkermansia', axis=1)
y = data['Akkermansia']

# Convert y to binary classification (example threshold, adjust as needed)
y_binary = np.where(y > y.median(), 1, 0)
print(y.median())
print(y_binary)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y_binary, test_size=0.2, random_state=42)

# Standardize features using StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Create a Logistic Regression model with L1 regularization
lasso_model = LogisticRegression(penalty='l1', solver='liblinear', random_state=42)

# Train the model on the training data
lasso_model.fit(X_train_scaled, y_train)

# Make predictions on the testing data
y_pred = lasso_model.predict(X_test_scaled)
y_prob = lasso_model.predict_proba(X_test_scaled)[:, 1]  # Probabilities for ROC curve

# Evaluate the model
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)
print("Mean Squared Error:", mse)
print("R-squared:", r2)
print("ROC-AUC:", roc_auc)

# Visualize feature coefficients
plt.figure(figsize=(8, 6))
plt.barh(X.columns, lasso_model.coef_[0])
plt.xlabel('Coefficient Value')
plt.ylabel('Feature')
plt.title('Feature Coefficients')
plt.tight_layout()
plt.show()

# ROC curve
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (AUC = %0.2f)' % roc_auc)
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic')
plt.legend(loc="lower right")
plt.show()

##### ############## LASSO  does not out put coefficient ##############


import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LassoCV
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# Example dataset (replace with your data)
data = pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt", delimiter='\s+')

# Separate features (X) and target (y)
X = data.drop('dopamine', axis=1)
y = data['dopamine']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize features using StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Create a LASSO regression model using cross-validation
lasso_model = LassoCV(cv=KFold(n_splits=5, shuffle=True, random_state=42), alphas=np.logspace(-6, 6, 13))

# Train the model on the training data
lasso_model.fit(X_train_scaled, y_train)

# Make predictions on the testing data
y_pred = lasso_model.predict(X_test_scaled)

# Evaluate the model
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print("Mean Squared Error:", mse)
print("R-squared:", r2)

# Visualize feature coefficients
plt.figure(figsize=(8, 6))
plt.barh(X.columns, lasso_model.coef_[0])
plt.xlabel('Coefficient Value')
plt.ylabel('Feature')
plt.title('Feature Coefficients')
plt.tight_layout()
plt.show()


################### Above code works LASSO  does not out put coefficient ##############
############################################################################
############################################################################



import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_predict, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LassoCV
from sklearn.metrics import mean_squared_error, r2_score, roc_curve, auc, confusion_matrix
import matplotlib.pyplot as plt

# Example dataset (replace with your data)
#data = pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/diabetic.csv") # ('https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv')
data = pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt",delimiter = '\s+')
# Separate features (X) and target (y)
X = data.drop('dopamine', axis=1)
y = data['dopamine']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize features using StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Create a LASSO regression model using cross-validation
lasso_model = LassoCV(cv=KFold(n_splits=5, shuffle=True, random_state=42), alphas=np.logspace(-6, 6, 13))

# Train the model on the training data
lasso_model.fit(X_train_scaled, y_train)

# Make predictions on the testing data
y_pred = lasso_model.predict(X_test_scaled)

# Evaluate the model
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print("Mean Squared Error:", mse)
print("R-squared:", r2)

# Calculate and plot ROC curve
y_prob = cross_val_predict(lasso_model, X_train_scaled, y_train, cv=5, method='predict_proba')[:, 1] #### problem
fpr, tpr, thresholds = roc_curve(y_train, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = %0.2f)' % roc_auc)
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic')
plt.legend(loc="lower right")
plt.show()

# Confusion matrix
y_pred_bin = np.where(y_pred > 0.5, 1, 0)
cm = confusion_matrix(y_test, y_pred_bin)
print("Confusion Matrix:")
print(cm)

# Visualize feature coefficients before and after selection
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.barh(X.columns, lasso_model.coef_)
plt.xlabel('Coefficient Value')
plt.ylabel('Feature')
plt.title('Feature Coefficients (Before Selection)')

# Select non-zero coefficient features
selected_features = X.columns[lasso_model.coef_ != 0]
X_train_selected = X_train_scaled[:, lasso_model.coef_ != 0]
X_test_selected = X_test_scaled[:, lasso_model.coef_ != 0]

# Retrain the model on selected features
lasso_model_selected = LassoCV(cv=KFold(n_splits=5, shuffle=True, random_state=42), alphas=np.logspace(-6, 6, 13))
lasso_model_selected.fit(X_train_selected, y_train)

plt.subplot(1, 2, 2)
plt.barh(selected_features, lasso_model_selected.coef_)
plt.xlabel('Coefficient Value')
plt.ylabel('Feature')
plt.title('Feature Coefficients (After Selection)')
plt.tight_layout()
plt.show()



'''
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Lasso
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LassoCV


# Generate random data
np.random.seed(1)
n_samples = 100
n_features = 10
X = np.random.rand(n_samples, n_features)
y = np.random.rand(n_samples)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#Scaling of data

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test =scaler.transform(X_test)

# Create a Lasso regressor
lasso = Lasso(alpha=0.1)  # Specify the regularization parameter alpha

# Fit the model to the training data
lasso.fit(X_train, y_train)

# Predict on the testing data to evaluate the model performance
y_pred = lasso.predict(X_test)

# Implementation of Lasso Regression Implementation
lasso_cv = LassoCV(cv =5)

#Fitting Lasso Model
lasso_cv.fit(X,y)

# Model score checking
lasso_cv.score(X,y)

from sklearn.model_selection import GridSearchCV

# Define parameter grid
param_grid = {'alpha': [0.0001, 0.001, 0.01, 0.1, 1, 10]}


# Perform grid search with cross-validation
lasso_cv = GridSearchCV(Lasso(), param_grid, cv=5)
lasso_cv.fit(X_train, y_train)

# Print best parameter values and score
print("Best Parameters:", lasso_cv.best_params_)
print("Best Score:", lasso_cv.best_score_)


# Calculate the mean squared error
mse = mean_squared_error(y_test, y_pred)
print("Mean Squared Error:", mse)

# Get the coefficients of the LASSO model
coefficients = lasso.coef_
intercept = lasso.intercept_
print("Coefficients:", coefficients)
print("Intercept:", intercept)

# Plot the true and predicted values
plt.scatter(y_test, y_pred, alpha=0.5)
plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], 'k--', lw=2)
plt.xlabel('True Values')
plt.ylabel('Predicted Values')
plt.title('LASSO Regression')
plt.show()

'''