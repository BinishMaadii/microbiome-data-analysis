import pandas as pd
import numpy as np
from autofeatselect import CorrelationCalculator, AutoFeatureSelect
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error, explained_variance_score
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from numpy import mean
from numpy import std
from numpy import absolute
from pandas import read_csv
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import RepeatedKFold
from sklearn.metrics import roc_curve, roc_auc_score


output_directory = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training'
data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')
feature_data_1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
group1 = pd.concat([data_group1, feature_data_1])

data_group2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T1.txt',sep='\s+')
feature_data_2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')
#data_group2.insert(0,"Condition",1)
group2 = pd.concat([data_group2, feature_data_2])


data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T2.txt',sep='\s+')
#data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_patient_T2.txtt',sep='\s+')
feature_data_3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T2_Metadata.txt',sep='\s+')
group3 = pd.concat([data_group3, feature_data_3])


#data1 = pd.concat([group1,group2])
data1 = pd.concat([data_group2,feature_data_2])
constant = 1e-10
data = data1.fillna(constant)
#data2 = data1.fillna(constant)
#print(data2)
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
scaler = StandardScaler()
#scaler = RobustScaler()
#X_un_train, X_test, y_train, y_test = train_test_split(X_non_train, y, test_size=0.2, random_state=42)
#scaler = StandardScaler() #RobustScaler()
#X_train = pd.DataFrame(scaler.fit_transform(X_un_train))



#X = pd.DataFrame(scaler.fit_transform(X_non_train))





#y = pd.DataFrame(scaler.fit_transform(y_un_scalled.reshape(-1,1)))
def perform_feature_selection(X_train, y_train):
    regression_models = [
        LinearRegression(),
        Lasso(),
    ]
    linear_model_parameters = {}
    lasso_parameters = {
        'alpha': np.arange(0.00001, 1.0, 0.01),
        'max_iter': [1000000, 2000000, 3000000, 4000000, 5000000]
    }
    parameters = [
        linear_model_parameters,
        lasso_parameters
    ]
    data = {}
    lasso_model = None  # Initialize lasso_model to None
    cv = RepeatedKFold(n_splits=10, n_repeats=3, random_state=1)
    for i, regressor in enumerate(regression_models):
        clf = GridSearchCV(regressor,
                           param_grid=parameters[i],
                           scoring='neg_mean_absolute_error',
                           cv=cv,
                           n_jobs=-1, error_score='raise', verbose=3)
        clf.fit(X_train, y_train)
        data[regressor.__class__.__name__] = {
            'best_score': clf.best_score_,
            'best_params': clf.best_params_,
            'cv_results': clf.cv_results_,
            'model': clf.best_estimator_
        }
        if isinstance(regressor, Lasso):  # Check if the current regressor is Lasso
            lasso_model = clf.best_estimator_  # Assign Lasso model
    return data, lasso_model  # Return lasso_model along with other results

######### this is the first performance place of the model

X = pd.DataFrame(scaler.fit_transform(X_non_train))

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
#X_train_unscaled, X_test_unscaled, y_train, y_test = train_test_split(X_non_train, y, test_size=0.2, random_state=42)

#scaler = StandardScaler() #RobustScaler()
#X_train = pd.DataFrame(scaler.fit_transform(X_un_train))
#X_train = pd.DataFrame(scaler.fit_transform(X_train_unscaled))
#X_test = pd.DataFrame(scaler.fit_transform(X_test_unscaled))
# Call the perform_feature_selection function and capture the Lasso model
results, lasso_model = perform_feature_selection(X_train, y_train)
# Access the Lasso model and other results as needed
for model_name, model_data in results.items():
    print('Best Score for %s: %s' % (model_name, model_data['best_score']))
    print('Best Hyperparameters for %s: %s' % (model_name, model_data['best_params']))
    print("\n")
# Access the CV results for a specific model, e.g., Lasso
lasso_cv_results = results['Lasso']['cv_results']
df_cv_results = pd.DataFrame(lasso_cv_results)
#print (model_data['best_params'])
best_alpha = df_cv_results.loc[df_cv_results['mean_test_score'].idxmin()]['param_alpha']
print(best_alpha)

###########################
# You can now use the lasso_model as needed


'''
def perform_feature_selection(X_train, y_train):
    regression_models = [
        LinearRegression(),
        Lasso(),
    ]
    linear_model_parameters = {}
    lasso_parameters = {
        'alpha': np.arange(0.00001, 1.0, 0.01),
        'max_iter': [1000000, 2000000, 3000000, 4000000, 5000000]
    }
    parameters = [
        linear_model_parameters,
        lasso_parameters
    ]
    data = {}
    for i, regressor in enumerate(regression_models):
        clf = GridSearchCV(regressor,
                           param_grid=parameters[i],
                           scoring='neg_mean_absolute_error',
                           cv=10,
                           n_jobs=-1, error_score='raise', verbose=3)
        clf.fit(X_train, y_train)
        data[regressor.__class__.__name__] = {
            'best_score': clf.best_score_,
            'best_params': clf.best_params_,
            'cv_results': clf.cv_results_,
            'model': clf.best_estimator_
        }
    return data
'''

import os
def plot_metrics(mae, rmse, r2, xpv, output_directory):
    metrics = ['MAE', 'RMSE', 'R-squared', 'Explained-Variance']
    values = [mae, rmse, r2, xpv]
    colors = ['blue', 'orange', 'red', 'green']
    bars = plt.bar(metrics, values, color= colors)
    labels = ['R-squared', 'MAE', 'RMSE', 'Explained-Variance']
    plt.xlabel('Metrics')
    plt.ylabel('Values')
    plt.title('LASSO Model Evaluation Metrics')
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, yval + 0.01, round(yval, 3), ha='center', va='bottom', fontsize=10)
        # Create a legend based on the labels
        legend_labels = [plt.Line2D([0], [0], color=colors[i], lw=4, label=labels[i]) for i in range(len(labels))]
        plt.legend(handles=legend_labels)
    plt.show()
    plot_filename = os.path.join(output_directory, f'patient1_plot_LASSO_metric.pdf')
    plt.savefig(plot_filename)


##### Feature Selection with Autocorrelation##################################################################

'''
# Your existing code for feature selection using AutoFeatureSelect
corr_calc = CorrelationCalculator()
num_static_feats = ['x1', 'x2']
#X_train, X_test, y_train, y_test = train_test_split(X_non_train, y, test_size=0.2, random_state=42)
numeric_columns = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
#corr_df_num, num_remove_list = corr_calc.numeric_correlations(X=X_train, features=features, threshold=0.9, static_features=num_static_feats, corr_method='pearson')
corr_df_num, num_remove_list = corr_calc.numeric_correlations(X=X_train, features=numeric_columns, threshold=0.9, static_features=num_static_feats, corr_method='pearson')
#print(num_remove_list)
num_feat = [c for c in features if c not in num_remove_list]
#num_feat = ['Akkermansia', 'Alistipes', 'Anaerostipes', 'Bacteroides', 'Barnesiella', 'Bifidobacterium', 'Blautia', 'Collinsella', 'Dialister', 'Erysipelatoclostridium', 'Eubacterium', 'Faecalibacterium', 'Lachnoclostridium', 'Oscillibacter', 'Parabacteroides', 'Prevotella', 'Ruminiclostridium', 'Ruminococcus', 'butyrate', 'propionate', 'acetate', 'serotonin', 'dopamine', 'kynurenine', 'hydroxytryptophan', 'GABA', 'tyramine']
#print((num_feat))
#feat_selector = AutoFeatureSelect(modeling_type='Regressor', X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test, numeric_columns=numeric_columns, categorical_columns=[], seed=24)
#feat_selector = AutoFeatureSelect(modeling_type='Regressor', X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test, numeric_columns=[num_feat], categorical_columns=[], seed=24)
feat_selector = AutoFeatureSelect(modeling_type='Regressor', X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test, numeric_columns=numeric_columns, categorical_columns=[], seed=24)
#print(feat_selector)
#print(X_train)
#print(numeric_columns)
#lasso_model.fit(X_train[num_feat], y_train)
lasso_model.fit(X_train[numeric_columns],y_train)
lasso_importance = lasso_model.coef_
#print(lasso_importance)
#print(numeric_columns)
#selected_features = [feat for feat, importance in zip(num_feat, lasso_importance) if abs(importance) > 0.1]
selected_features = [feat for feat, importance in zip(numeric_columns, lasso_importance) if abs(importance) > 0.1]
print(selected_features)
#selected_column = pd.DataFrame(scaler.fit_transform(X_non_train[selected_features]))
#print(X_train[selected_features])
#selected_column = pd.DataFrame((X_non_train[selected_features]))
selected_column = pd.DataFrame((X_train[selected_features]))
#print((selected_column))
#print(len(y_train))
#y_train.isnull().sum()
#print(selected_column)
#print(X_train)
#X_train[selected_column].isnull().sum()
#print ("HELOOEEEEEE")
#lasso_model.fit(X_train[selected_features], y_train) # Technically it should be in this way but I have selected the second method
#lasso_model.fit(X_train[selected_column],y_train)
lasso_model.fit(selected_column,y_train)
#print(len(X_test[selected_features]))
y_pred = lasso_model.predict(X_test[selected_features])
#lasso_model.fit(X_train,y_train)
#lasso_importance = lasso_model.coef_
#lasso_importance
#y_pred = lasso_model.predict(X_test)
#X_test
####################################################################
'''
##### In order to avoid any extra work #########

lasso_model.fit(X_train,y_train)
lasso_importance = lasso_model.coef_
#lasso_importance
y_pred = lasso_model.predict(X_test)
##################
#print(len(y_test))
# Evaluate the model
mse = mean_squared_error(y_test, y_pred)
#print(f"Mean Squared Error: {mse}")
#print(len(selected_column))
#print(y_train)
r2 = r2_score(y_test,y_pred)
mae = mean_absolute_error(y_test,y_pred)
explained_variance = explained_variance_score(y_test,y_pred)

plot_metrics(mae,np.sqrt(mse),r2, explained_variance,output_directory)
########## Feature Coefficients ###########



import os

# Your data (sorted_importance, sorted_features, output_directory) here...
sorted_indices = np.argsort(np.abs(lasso_importance))[::-1]
sorted_importance = lasso_importance[sorted_indices]
sorted_features = np.array(features)[sorted_indices]

# Filter non-zero features
non_zero_indices = sorted_importance != 0
sorted_importance = sorted_importance[non_zero_indices]
sorted_features = sorted_features[non_zero_indices]

# Create a color map for the bars
cmap = plt.get_cmap('hsv')
# Create a figure with a specified size
plt.figure(figsize=(12, 6))
# Create a bar plot
bars = plt.bar(range(len(sorted_importance)), sorted_importance, color=cmap(np.linspace(0, 1, len(sorted_importance))))

# Annotate the bars with their values
for bar, importance in zip(bars, sorted_importance):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f'{importance:.3f}', ha='center', va='bottom')
# Customize the x-axis labels
plt.xticks(range(len(sorted_importance)), sorted_features, rotation=90, ha='right')
plt.subplots_adjust(bottom=0.3)  # Adjust bottom margin to fit x-axis labels
plt.xlabel('Features')
plt.ylabel('Feature Coefficients')
plt.title('LASSO Feature Importance')
# Save the figure
plt.savefig(os.path.join(output_directory, 'patient1_LASSO_selected_feature_test.pdf'))
# Show the plot
plt.show()



'''

# Sort feature coefficients in descending order
sorted_indices = np.argsort(np.abs(lasso_importance))[::-1]
sorted_importance = lasso_importance[sorted_indices]
sorted_features = np.array(features)[sorted_indices]

# Create a bar plot
plt.figure(figsize=(10, 8))
plt.bar(range(len(sorted_importance)), sorted_importance)
plt.xticks(range(len(sorted_importance)), sorted_features, rotation=90)
plt.xlabel('Features')
plt.ylabel('Feature Coefficients')
plt.title('LASSO Feature Importance')
plt.show()
plt.savefig(os.path.join(output_directory, f'LASSO_selected_feature.pdf'))
'''
###############  Actual vs Predicted ##############



# Create the "Actual vs. Predicted" scatter plot
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.8)
plt.title("Actual vs. Predicted (LASSO)", fontsize = 20)
plt.xlabel("Actual values", fontsize =15)
plt.ylabel("Predicted values", fontsize = 15)
plt.grid(True)

# Add a diagonal line for reference (perfect predictions)
min_val = min(np.min(y_test), np.min(y_pred))
max_val = max(np.max(y_test), np.max(y_pred))
plt.plot([min_val, max_val], [min_val, max_val], linestyle="--", color="red", linewidth=2)
# Show the plot
plt.show()
plt.savefig(os.path.join(output_directory, f'patient1_LASSO_actual_vs_predicted.pdf'))

############# Learning Curve ###############

from sklearn.model_selection import learning_curve
def plot_learning_curve(estimator, title, X, y, ylim=None, cv=None, n_jobs=-1, train_sizes=np.linspace(.1, 1.0, 5)):
    plt.figure()
    plt.title(title)
    if ylim is not None:
        plt.ylim(*ylim)
    plt.xlabel("Training examples")
    plt.ylabel("Score")
    train_sizes, train_scores, test_scores = learning_curve(
        estimator, X, y, cv=cv, n_jobs=n_jobs, train_sizes=train_sizes, scoring='neg_mean_squared_error')
    train_scores_mean = -np.mean(train_scores, axis=1)
    train_scores_std = np.std(train_scores, axis=1)
    test_scores_mean = -np.mean(test_scores, axis=1)
    test_scores_std = np.std(test_scores, axis=1)
    plt.grid()
    plt.fill_between(train_sizes, train_scores_mean - train_scores_std,
                     train_scores_mean + train_scores_std, alpha=0.1,
                     color="r")
    plt.fill_between(train_sizes, test_scores_mean - test_scores_std,
                     test_scores_mean + test_scores_std, alpha=0.1, color="g")
    plt.plot(train_sizes, train_scores_mean, 'o-', color="r",
             label="Training score")
    plt.plot(train_sizes, test_scores_mean, 'o-', color="g",
             label="Cross-validation score")
    plt.legend(loc="best")
    return plt
    # running of code
title = "Learning Curve (LASSO Regression)"
plot_learning_curve(lasso_model, title, X_train, y_train, cv=5)
plt.show()
plt.savefig(os.path.join(output_directory, f'patient1_LASSO_learning_curve.pdf'))

###########################  Residuals #################

residuals = y_test - y_pred
# Residuals vs. Fitted Values Plot
plt.figure(figsize=(8, 6))
plt.scatter(y_pred, residuals, c='b', marker='o')
plt.title("Residuals vs. Fitted Values")
plt.xlabel("Fitted Values")
plt.ylabel("Residuals")
plt.axhline(y=0, color='r', linestyle='--')
plt.grid()
plt.show()
plt.savefig(os.path.join(output_directory, f'patient1_LASSO_residuals.pdf'))
# Histogram of Residuals
plt.figure(figsize=(12, 12))
plt.hist(residuals, bins=30, color='b', alpha=0.5)
plt.title("Histogram of Residuals")
plt.xlabel("Residuals")
plt.ylabel("Frequency")
plt.axvline(x=0, color='r', linestyle='--')
plt.grid()
plt.show()
plt.savefig(os.path.join(output_directory, f'patient1_LASSO_histogram_residuals.pdf'))


############# Q-Q plot
import scipy.stats as stats
'''
# Create QQ plots for each model's residuals
plt.figure(figsize=(12, 8))
stats.probplot(residuals, dist="norm", plot=plt)
#plt.title("Random Forest QQ Plot")
plt.title("QQ Plot of Residuals")
plt.xlabel("Theoretical Quantiles")
plt.ylabel("Sample Quantiles")
plt.show()
'''
 # both are same
# Create a QQ Plot
plt.figure(figsize=(8, 6))
stats.probplot(residuals, plot=plt, fit=True)
plt.title("LASSO QQ Plot", fontsize = 17)
plt.xlabel("Theoretical Quantiles",fontsize = 14)
plt.ylabel("Ordered Values", fontsize = 14)
plt.show()
plt.savefig(os.path.join(output_directory, f'patient1_LASSO_QQ_plot.pdf'))



'''

    ################# No looking into it ##############
# Now, call the perform_feature_selection function
#results = perform_feature_selection(X_train, y_train)
results, LASSO_model = perform_feature_selection(selected_column, y_train) # I used selected column in the place of X_train
print(results)
# Access the results as needed
for model_name, model_data in results.items():
    print('Best Score for %s: %s' % (model_name, model_data['best_score']))
    print('Best Hyperparameters for %s: %s' % (model_name, model_data['best_params']))
    print("\n")

# Access the CV results for a specific model, e.g., Lasso
lasso_cv_results = results['Lasso']['cv_results']
df_cv_results = pd.DataFrame(lasso_cv_results)
print ((df_cv_results.columns))

###### Performance test

import matplotlib.pyplot as plt
# Get the column names of the DataFrame
column_names = df_cv_results.columns
# Exclude non-numeric columns (e.g., 'params')
numeric_columns = [col for col in column_names if df_cv_results[col].dtype in ['float64', 'int64']]
# Create subplots for each numeric column
num_plots = len(numeric_columns)
fig, axes = plt.subplots(nrows=num_plots, ncols=1, figsize=(8, 4 * num_plots))

# Iterate through numeric columns and create plots
for i, col in enumerate(numeric_columns):
    ax = axes[i]
    ax.plot(df_cv_results.index, df_cv_results[col], marker='o')
    ax.set_xlabel('Index')
    ax.set_ylabel(col)
    ax.set_title(f'Plot of {col}')
    ax.grid(True)

# Adjust layout and display plots
plt.tight_layout()
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/selected_feature_performance_by_Auto_correlation_LASSO.pdf")


plt.figure(figsize=(8, 6))
plt.errorbar(df_cv_results['param_alpha'], df_cv_results['mean_test_score'], yerr=df_cv_results['std_test_score'], marker='o')
plt.xlabel('Alpha')
plt.ylabel('Mean Absolute Error (MAE)')
plt.title('Lasso Cross-Validation Results')
plt.grid(True)
plt.show()

best_alpha = df_cv_results.loc[df_cv_results['mean_test_score'].idxmin()]['param_alpha']
print(best_alpha)

'''
