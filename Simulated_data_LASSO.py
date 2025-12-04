import os
# Define the directory containing your Scatter plots
scatter_plots_directory = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/Model_Training'
# List of Scatter plot file names
# List of Scatter plot file names
scatter_plot_files = [
    'Scatter_plot:_patient_T1_Akkermansia_vs_Alistipes.pdf',
    'Scatter_plot:_patient_T1_Akkermansia_vs_Anaerostipes.pdf',
    'Scatter_plot:_patient_T1_Akkermansia_vs_Bacteroides.pdf',
    'Scatter_plot:_patient_T1_Akkermansia_vs_Barnesiella.pdf',
    'Scatter_plot:_patient_T1_Akkermansia_vs_Bifidobacterium.pdf',
    'Scatter_plot:_patient_T1_Akkermansia_vs_Blautia.pdf',
    'Scatter_plot:_patient_T1_Akkermansia_vs_Collinsella.pdf',
    'Scatter_plot:_patient_T1_Akkermansia_vs_Dialister.pdf',
    'Scatter_plot:_patient_T1_Akkermansia_vs_Erysipelatoclostridium.pdf',
    'Scatter_plot:_patient_T1_Akkermansia_vs_Eubacterium.pdf',
    'Scatter_plot:_patient_T1_Akkermansia_vs_Faecalibacterium.pdf',
    'Scatter_plot:_patient_T1_Akkermansia_vs_Lachnoclostridium.pdf',
    'Scatter_plot:_patient_T1_Akkermansia_vs_Oscillibacter.pdf',
    'Scatter_plot:_patient_T1_Akkermansia_vs_Parabacteroides.pdf',
    'Scatter_plot:_patient_T1_Akkermansia_vs_Prevotella.pdf',
    'Scatter_plot:_patient_T1_Akkermansia_vs_Ruminiclostridium.pdf',
    'Scatter_plot:_patient_T1_Akkermansia_vs_Ruminococcus.pdf',
    'Scatter_plot:_patient_T1_Alistipes_vs_Anaerostipes.pdf',
    'Scatter_plot:_patient_T1_Alistipes_vs_Bacteroides.pdf',
    'Scatter_plot:_patient_T1_Alistipes_vs_Barnesiella.pdf',
    'Scatter_plot:_patient_T1_Alistipes_vs_Bifidobacterium.pdf',
    'Scatter_plot:_patient_T1_Alistipes_vs_Blautia.pdf',
    'Scatter_plot:_patient_T1_Alistipes_vs_Collinsella.pdf',
    'Scatter_plot:_patient_T1_Alistipes_vs_Dialister.pdf',
    'Scatter_plot:_patient_T1_Alistipes_vs_Erysipelatoclostridium.pdf',
    'Scatter_plot:_patient_T1_Alistipes_vs_Eubacterium.pdf',
    'Scatter_plot:_patient_T1_Alistipes_vs_Faecalibacterium.pdf',
    'Scatter_plot:_patient_T1_Alistipes_vs_Lachnoclostridium.pdf',
    'Scatter_plot:_patient_T1_Alistipes_vs_Oscillibacter.pdf',
    'Scatter_plot:_patient_T1_Alistipes_vs_Parabacteroides.pdf',
    'Scatter_plot:_patient_T1_Alistipes_vs_Prevotella.pdf',
    'Scatter_plot:_patient_T1_Alistipes_vs_Ruminiclostridium.pdf',
    'Scatter_plot:_patient_T1_Alistipes_vs_Ruminococcus.pdf',
    'Scatter_plot:_patient_T1_Anaerostipes_vs_Bacteroides.pdf',
    'Scatter_plot:_patient_T1_Anaerostipes_vs_Barnesiella.pdf',
    'Scatter_plot:_patient_T1_Anaerostipes_vs_Bifidobacterium.pdf',
    'Scatter_plot:_patient_T1_Anaerostipes_vs_Blautia.pdf',
    'Scatter_plot:_patient_T1_Anaerostipes_vs_Collinsella.pdf',
    'Scatter_plot:_patient_T1_Anaerostipes_vs_Dialister.pdf',
    'Scatter_plot:_patient_T1_Anaerostipes_vs_Erysipelatoclostridium.pdf',
    'Scatter_plot:_patient_T1_Anaerostipes_vs_Eubacterium.pdf',
    'Scatter_plot:_patient_T1_Anaerostipes_vs_Faecalibacterium.pdf',
    'Scatter_plot:_patient_T1_Anaerostipes_vs_Lachnoclostridium.pdf',
    'Scatter_plot:_patient_T1_Anaerostipes_vs_Oscillibacter.pdf',
    'Scatter_plot:_patient_T1_Anaerostipes_vs_Parabacteroides.pdf',
    'Scatter_plot:_patient_T1_Anaerostipes_vs_Prevotella.pdf',
    'Scatter_plot:_patient_T1_Anaerostipes_vs_Ruminiclostridium.pdf',
    'Scatter_plot:_patient_T1_Anaerostipes_vs_Ruminococcus.pdf',
    'Scatter_plot:_patient_T1_Bacteroides_vs_Barnesiella.pdf',
    'Scatter_plot:_patient_T1_Bacteroides_vs_Bifidobacterium.pdf',
    'Scatter_plot:_patient_T1_Bacteroides_vs_Blautia.pdf',
    'Scatter_plot:_patient_T1_Bacteroides_vs_Collinsella.pdf',
    'Scatter_plot:_patient_T1_Bacteroides_vs_Dialister.pdf',
    'Scatter_plot:_patient_T1_Bacteroides_vs_Erysipelatoclostridium.pdf',
    'Scatter_plot:_patient_T1_Bacteroides_vs_Eubacterium.pdf',
    'Scatter_plot:_patient_T1_Bacteroides_vs_Faecalibacterium.pdf',
    'Scatter_plot:_patient_T1_Bacteroides_vs_Lachnoclostridium.pdf',
    'Scatter_plot:_patient_T1_Bacteroides_vs_Oscillibacter.pdf',
    'Scatter_plot:_patient_T1_Bacteroides_vs_Parabacteroides.pdf',
    'Scatter_plot:_patient_T1_Bacteroides_vs_Prevotella.pdf',
    'Scatter_plot:_patient_T1_Bacteroides_vs_Ruminiclostridium.pdf',
    'Scatter_plot:_patient_T1_Bacteroides_vs_Ruminococcus.pdf',
    'Scatter_plot:_patient_T1_Barnesiella_vs_Bifidobacterium.pdf',
    'Scatter_plot:_patient_T1_Barnesiella_vs_Blautia.pdf',
    'Scatter_plot:_patient_T1_Barnesiella_vs_Collinsella.pdf',
    'Scatter_plot:_patient_T1_Barnesiella_vs_Dialister.pdf',
    'Scatter_plot:_patient_T1_Barnesiella_vs_Erysipelatoclostridium.pdf',
    'Scatter_plot:_patient_T1_Barnesiella_vs_Eubacterium.pdf',
    'Scatter_plot:_patient_T1_Barnesiella_vs_Faecalibacterium.pdf',
    'Scatter_plot:_patient_T1_Barnesiella_vs_Lachnoclostridium.pdf',
    'Scatter_plot:_patient_T1_Barnesiella_vs_Oscillibacter.pdf',
    'Scatter_plot:_patient_T1_Barnesiella_vs_Parabacteroides.pdf',
    'Scatter_plot:_patient_T1_Barnesiella_vs_Prevotella.pdf',
    'Scatter_plot:_patient_T1_Barnesiella_vs_Ruminiclostridium.pdf',
    'Scatter_plot:_patient_T1_Barnesiella_vs_Ruminococcus.pdf',
    'Scatter_plot:_patient_T1_Bifidobacterium_vs_Blautia.pdf',
    'Scatter_plot:_patient_T1_Bifidobacterium_vs_Collinsella.pdf',
    'Scatter_plot:_patient_T1_Bifidobacterium_vs_Dialister.pdf',
    'Scatter_plot:_patient_T1_Bifidobacterium_vs_Erysipelatoclostridium.pdf',
    'Scatter_plot:_patient_T1_Bifidobacterium_vs_Eubacterium.pdf',
    'Scatter_plot:_patient_T1_Bifidobacterium_vs_Faecalibacterium.pdf',
    'Scatter_plot:_patient_T1_Bifidobacterium_vs_Lachnoclostridium.pdf',
    'Scatter_plot:_patient_T1_Bifidobacterium_vs_Oscillibacter.pdf',
    'Scatter_plot:_patient_T1_Bifidobacterium_vs_Parabacteroides.pdf',
    'Scatter_plot:_patient_T1_Bifidobacterium_vs_Prevotella.pdf',
    'Scatter_plot:_patient_T1_Bifidobacterium_vs_Ruminiclostridium.pdf',
    'Scatter_plot:_patient_T1_Bifidobacterium_vs_Ruminococcus.pdf',
    'Scatter_plot:_patient_T1_Blautia_vs_Collinsella.pdf',
    'Scatter_plot:_patient_T1_Blautia_vs_Dialister.pdf',
    'Scatter_plot:_patient_T1_Blautia_vs_Erysipelatoclostridium.pdf',
    'Scatter_plot:_patient_T1_Blautia_vs_Eubacterium.pdf',
    'Scatter_plot:_patient_T1_Blautia_vs_Faecalibacterium.pdf',
    'Scatter_plot:_patient_T1_Blautia_vs_Lachnoclostridium.pdf',
    'Scatter_plot:_patient_T1_Blautia_vs_Oscillibacter.pdf',
    'Scatter_plot:_patient_T1_Blautia_vs_Parabacteroides.pdf',
    'Scatter_plot:_patient_T1_Blautia_vs_Prevotella.pdf',
    'Scatter_plot:_patient_T1_Blautia_vs_Ruminiclostridium.pdf',
    'Scatter_plot:_patient_T1_Blautia_vs_Ruminococcus.pdf',
    'Scatter_plot:_patient_T1_Collinsella_vs_Dialister.pdf',
    'Scatter_plot:_patient_T1_Collinsella_vs_Erysipelatoclostridium.pdf',
    'Scatter_plot:_patient_T1_Collinsella_vs_Eubacterium.pdf',
    'Scatter_plot:_patient_T1_Collinsella_vs_Faecalibacterium.pdf',
    'Scatter_plot:_patient_T1_Collinsella_vs_Lachnoclostridium.pdf',
    'Scatter_plot:_patient_T1_Collinsella_vs_Oscillibacter.pdf',
    'Scatter_plot:_patient_T1_Collinsella_vs_Parabacteroides.pdf',
    'Scatter_plot:_patient_T1_Collinsella_vs_Prevotella.pdf',
    'Scatter_plot:_patient_T1_Collinsella_vs_Ruminiclostridium.pdf',
    'Scatter_plot:_patient_T1_Collinsella_vs_Ruminococcus.pdf',
    'Scatter_plot:_patient_T1_Dialister_vs_Erysipelatoclostridium.pdf',
    'Scatter_plot:_patient_T1_Dialister_vs_Eubacterium.pdf',
    'Scatter_plot:_patient_T1_Dialister_vs_Faecalibacterium.pdf',
    'Scatter_plot:_patient_T1_Dialister_vs_Lachnoclostridium.pdf',
    'Scatter_plot:_patient_T1_Dialister_vs_Oscillibacter.pdf',
    'Scatter_plot:_patient_T1_Dialister_vs_Parabacteroides.pdf',
    'Scatter_plot:_patient_T1_Dialister_vs_Prevotella.pdf',
    'Scatter_plot:_patient_T1_Dialister_vs_Ruminiclostridium.pdf',
    'Scatter_plot:_patient_T1_Dialister_vs_Ruminococcus.pdf',
    'Scatter_plot:_patient_T1_Erysipelatoclostridium_vs_Eubacterium.pdf',
    'Scatter_plot:_patient_T1_Erysipelatoclostridium_vs_Faecalibacterium.pdf',
    'Scatter_plot:_patient_T1_Erysipelatoclostridium_vs_Lachnoclostridium.pdf',
    'Scatter_plot:_patient_T1_Erysipelatoclostridium_vs_Oscillibacter.pdf',
    'Scatter_plot:_patient_T1_Erysipelatoclostridium_vs_Parabacteroides.pdf',
    'Scatter_plot:_patient_T1_Erysipelatoclostridium_vs_Prevotella.pdf',
    'Scatter_plot:_patient_T1_Erysipelatoclostridium_vs_Ruminiclostridium.pdf',
    'Scatter_plot:_patient_T1_Erysipelatoclostridium_vs_Ruminococcus.pdf',
    'Scatter_plot:_patient_T1_Eubacterium_vs_Faecalibacterium.pdf',
    'Scatter_plot:_patient_T1_Eubacterium_vs_Lachnoclostridium.pdf',
    'Scatter_plot:_patient_T1_Eubacterium_vs_Oscillibacter.pdf',
    'Scatter_plot:_patient_T1_Eubacterium_vs_Parabacteroides.pdf',
    'Scatter_plot:_patient_T1_Eubacterium_vs_Prevotella.pdf',
    'Scatter_plot:_patient_T1_Eubacterium_vs_Ruminiclostridium.pdf',
    'Scatter_plot:_patient_T1_Eubacterium_vs_Ruminococcus.pdf',
    'Scatter_plot:_patient_T1_Faecalibacterium_vs_Lachnoclostridium.pdf',
    'Scatter_plot:_patient_T1_Faecalibacterium_vs_Oscillibacter.pdf',
    'Scatter_plot:_patient_T1_Faecalibacterium_vs_Parabacteroides.pdf',
    'Scatter_plot:_patient_T1_Faecalibacterium_vs_Prevotella.pdf',
    'Scatter_plot:_patient_T1_Faecalibacterium_vs_Ruminiclostridium.pdf',
    'Scatter_plot:_patient_T1_Faecalibacterium_vs_Ruminococcus.pdf',
    'Scatter_plot:_patient_T1_Lachnoclostridium_vs_Oscillibacter.pdf',
    'Scatter_plot:_patient_T1_Lachnoclostridium_vs_Parabacteroides.pdf',
    'Scatter_plot:_patient_T1_Lachnoclostridium_vs_Prevotella.pdf',
    'Scatter_plot:_patient_T1_Lachnoclostridium_vs_Ruminiclostridium.pdf',
    'Scatter_plot:_patient_T1_Lachnoclostridium_vs_Ruminococcus.pdf',
    'Scatter_plot:_patient_T1_Oscillibacter_vs_Parabacteroides.pdf',
    'Scatter_plot:_patient_T1_Oscillibacter_vs_Prevotella.pdf',
    'Scatter_plot:_patient_T1_Oscillibacter_vs_Ruminiclostridium.pdf',
    'Scatter_plot:_patient_T1_Oscillibacter_vs_Ruminococcus.pdf',
    'Scatter_plot:_patient_T1_Parabacteroides_vs_Prevotella.pdf',
    'Scatter_plot:_patient_T1_Parabacteroides_vs_Ruminiclostridium.pdf',
    'Scatter_plot:_patient_T1_Parabacteroides_vs_Ruminococcus.pdf',
    'Scatter_plot:_patient_T1_Prevotella_vs_Ruminiclostridium.pdf',
    'Scatter_plot:_patient_T1_Prevotella_vs_Ruminococcus.pdf',
    'Scatter_plot:_patient_T1_Ruminiclostridium_vs_Ruminococcus.pdf'
]
# LaTeX code for each column
latex_column_template = r'''
\begin{frame}
\centering
\begin{columns}
\begin{column}{0.5\textwidth}
\includegraphics[width=3.7cm, height=3cm]{%s}\\
\includegraphics[width=3.7cm, height=3cm]{%s}
\end{column}
\begin{columns}
\begin{column}{0.5\textwidth}
\includegraphics[width=3.7cm, height=3cm]{%s}\\
\includegraphics[width=3.7cm, height=3cm]{%s}
\end{column}
\end{columns}
\end{frame}
'''

# Create LaTeX code for the columns
latex_columns = ''
for i in range(0, len(scatter_plot_files), 4):
    remaining_files = scatter_plot_files[i:i + 4]
    column_args = [os.path.join(scatter_plots_directory, file) for file in remaining_files]

    while len(column_args) < 4:
        column_args.append('')  # Add empty strings for missing images

    latex_columns += latex_column_template % tuple(column_args)

# Print or save the final LaTeX code to a .tex file
print(latex_columns)








######### Wrong ##########

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score, roc_curve, confusion_matrix
from sklearn.metrics import accuracy_score, classification_report, roc_curve, auc, confusion_matrix
from sklearn.metrics import confusion_matrix

# Simulated data with 100 samples and 20 features
np.random.seed(42)
n_samples = 100
n_features = 20
X = np.random.rand(n_samples, n_features)
y = np.where(X[:, 0] + X[:, 1] + X[:, 2] > 1.5, 1, 0)  # Binary outcome based on sum of first three features

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Hyperparameter tuning using cross-validation
param_grid = {'C': [0.001, 0.01, 0.1, 1, 10, 100]}
clf = GridSearchCV(LogisticRegression(penalty='l1', solver='liblinear'), param_grid, cv=5)
clf.fit(X_train_scaled, y_train)

# Best hyperparameters
best_C = clf.best_params_['C']

# Train the final model with best hyperparameters on the entire training set
final_model = LogisticRegression(penalty='l1', C=best_C, solver='liblinear')
final_model.fit(X_train_scaled, y_train)

# Make predictions on the testing set
y_pred = final_model.predict(X_test_scaled)

# Model evaluation
accuracy = accuracy_score(y_test, y_pred)
classification_rep = classification_report(y_test, y_pred)

print("Accuracy:", accuracy)
print("Classification Report:\n", classification_rep)
print("Feature Coefficients:", final_model.coef_)



# ROC curve
y_prob = final_model.predict_proba(X_test_scaled)[:, 1]  # Probabilities for ROC curve
roc_auc = roc_auc_score(y_test, y_prob)
print ("roc auc",roc_auc)


fpr, tpr, thresholds = roc_curve(y_test, y_prob)

print ("fpr  = ", fpr, "tpr = ", tpr )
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
#plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Roc_CURVE.pdf")





# Compute ROC curve and ROC area
fpr, tpr, thresholds = roc_curve(y_test, final_model.predict_proba(X_test_scaled)[:, 1])
roc_auc = auc(fpr, tpr)

# Plot ROC curve
plt.figure()
plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = %0.2f)' % roc_auc)
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic')
plt.legend(loc="lower right")
plt.show()

def plot_confusion_matrix (final_model, X_test_scaled, y_test, cmap):
    pass

# Plot confusion matrix
plot_confusion_matrix(final_model, X_test_scaled, y_test, cmap=Blues)
plt.title('Confusion Matrix')
plt.show()



################








import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LassoCV
from sklearn.metrics import mean_squared_error

# Simulate example data
np.random.seed(42)
n_samples = 100
n_features = 10

controls_data = np.random.normal(0, 1, (n_samples, n_features))
patients_before_data = np.random.normal(2, 1, (n_samples, n_features))
patients_after_data = np.random.normal(4, 1, (n_samples, n_features))

# Combine the data for all groups
data = np.vstack((controls_data, patients_before_data, patients_after_data))
labels = np.array(['Control'] * n_samples + ['Patient_T1'] * n_samples + ['Patient_T2'] * n_samples)

# Create a DataFrame
column_names = [f'Feature_{i}' for i in range(n_features)]
df = pd.DataFrame(data, columns=column_names)
df['Group'] = labels

# Define your features (X) and target variable (y)
X = df.drop('Group', axis=1)
y = df['Group']

# Convert target variable to numerical labels
y_numeric = pd.factorize(y)[0]

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y_numeric, test_size=0.2, random_state=42)

# Standardize the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Initialize LASSO regression with cross-validated alpha selection
lasso = LassoCV(cv=5)

print (X_train_scaled, y_train)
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

# Print the results
print("Optimal alpha:", optimal_alpha)
print("Selected features:", selected_features)
print("Mean Squared Error:", mse)



from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

##############   Create a confusion matrix ##########
print(y_test)
print(y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)



print (conf_matrix)
# Plot the confusion matrix
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', cbar=False)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()


############ Feature Coefficients ###############
coef_values = pd.Series(lasso.coef_, index=X.columns)
coef_values[selected_features].plot(kind='bar', figsize=(10, 6))
plt.title('Feature Coefficients')
plt.xlabel('Features')
plt.ylabel('Coefficient Value')
plt.xticks(rotation=45)
plt.show()


############ Mean Square Error to understand  the model fitting ##############

plt.figure(figsize=(8, 6))
plt.plot(y_test, y_pred, 'o')
plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], linestyle='--', color='gray')
plt.xlabel('Actual')
plt.ylabel('Predicted')
plt.title('Actual vs. Predicted')
plt.show()


###### Model Performance Score ################## e.g accuracy, precision, recall and F1-Score in order to evalute the model perfomance

from sklearn.metrics import classification_report

print(classification_report(y_test, y_pred))



###### ROC Curve ##############  This is a trade-off between the true positive rate (sensitivity) and false-positive rate (1-Specificity) for classification thresholds


from sklearn.metrics import roc_curve, roc_auc_score

y_prob = lasso.predict_proba(X_test)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test, y_prob)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label='ROC Curve')
plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend()
plt.show()

roc_auc = roc_auc_score(y_test, y_prob)
print(f'ROC AUC Score: {roc_auc:.2f}')



############### In binary classifier  #### a trad-offf between precision and recall: recall means :

from sklearn.metrics import precision_recall_curve

precision, recall, _ = precision_recall_curve(y_test, y_prob)

plt.figure(figsize=(8, 6))
plt.plot(recall, precision, label='Precision-Recall Curve')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve')
plt.legend()
plt.show()

#######  For ensamble algorithm like Random Forest feature importance can be calcualted like here

from sklearn.ensemble import RandomForestClassifier

forest = RandomForestClassifier(n_estimators=100, random_state=42)
forest.fit(X_train, y_train)

importances = forest.feature_importances_
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(10, 6))
plt.bar(range(X_train.shape[1]), importances[indices])
plt.xticks(range(X_train.shape[1]), X_train.columns[indices], rotation=90)
plt.title('Feature Importance')
plt.show()

 ############  Partial Dependence plot ############## : These plots represents the dependence between the target response and a set of fearures, marginalizing over the values of all feature

from sklearn.inspection import partial_dependence

partial_dependence(forest, X_train, features=[0, 1], grid_resolution=50)
plt.show()



####### Residual PLot  : This is observed - predicted. This is basically a way to fine the path the model has missed to learn

y_pred = lasso.predict(X_test)
residuals = y_test - y_pred

plt.figure(figsize=(8, 6))
plt.scatter(y_pred, residuals)
plt.axhline(y=0, color='red', linestyle='--')
plt.xlabel('Predicted Values')
plt.ylabel('Residuals')
plt.title('Residual Plot')
plt.show()

############### COok's Distance PLot : This seems intersting as it shows how the coeffiencts are changed when a particular observation is omitted and this shows indiviual points


#########