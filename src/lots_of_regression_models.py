import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, Lasso, ElasticNet, BayesianRidge
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.metrics import mean_squared_error, r2_score, explained_variance_score
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from sklearn.impute import SimpleImputer, KNNImputer

# Reading data
#data = pd.read_csv('your_data_path.csv')
#X = data.iloc[:, :-1]
#y = data.iloc[:, -1]
output_directory = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training'
data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')
#data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_control.txt',sep='\s+')
feature_data_1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
#data1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
group1 = pd.concat([data_group1, feature_data_1])
onecolumn = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/one_column_control.csv', sep ='\s+')
#data1 = onecolumn.join(feature_data_1, lsuffix='_onecolumn', rsuffix='_feature_data_1')
data1 = pd.concat([onecolumn, feature_data_1], axis='columns')
data11 = pd.concat([data1,data_group1], axis= 'columns')

#data1
data_group2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T1.txt',sep='\s+')
#data_group2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_patient_T1.txtt',sep='\s+')
feature_data_2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')
#data1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')
#data_group2.insert(0,"Condition",1)
group2 = pd.concat([data_group2, feature_data_2])

data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T2.txt',sep='\s+')
#data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_patient_T2.txtt',sep='\s+')
feature_data_3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T2_Metadata.txt',sep='\s+')
group4 = pd.concat([data_group3, feature_data_3], axis=0)
#data1 = data_group1.join(feature_data_1, lsuffix='_data_group2', rsuffix='_feature_data_2')
#data1 = pd.concat([group1,group2])
#data1 = pd.concat([data_group2, feature_data_2], axis= 0)


# Splitting the columns based on data type
numerical_cols = data11.select_dtypes(include=['float64', 'int64']).columns
categorical_cols = data11.select_dtypes(include=['object']).columns

# 1. Imputation for Numerical Columns using median
#numerical_imputer = SimpleImputer(strategy='median')
#data1[numerical_cols] = numerical_imputer.fit_transform(data1[numerical_cols])

# 2. Imputation for Categorical Columns using mode
#categorical_imputer = SimpleImputer(strategy='most_frequent')
#data1[categorical_cols] = categorical_imputer.fit_transform(data1[categorical_cols])

# If you want to use KNN imputation as an advanced technique:
# 3. K-Nearest Neighbors imputation
# It's mostly used for numerical columns, but you need to ensure data is normalized for better results
knn_imputer = KNNImputer(n_neighbors=10)
data1[numerical_cols] = knn_imputer.fit_transform(data11[numerical_cols])
#print(data1.iloc[65])

'''
import pandas as pd
# Load the Excel file
data  = pd.read_excel('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/TableS5.xlsx', header = 2)
len(data)
df = pd.DataFrame(data)
# Prepare an empty list to collect EDE-Q values for category 1
ede_q_values_for_category_1 = []
# Loop through the rows of the dataframe
for index, row in df.iterrows():
    if row['category'] == '1':
        ede_q_values_for_category_1.append(row['EDE-Q'])
# Save the EDE-Q values for category 1 to a new CSV
pd.DataFrame(ede_q_values_for_category_1, columns=['EDE-Q']).to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/one_column_patient1.csv', index=False)
# Prepare an empty list to collect EDE-Q values for category 1
ede_q_values_for_category_2 = []
# Loop through the rows of the dataframe
for index, row in df.iterrows():
    if row['category'] == '2':
        ede_q_values_for_category_2.append(row['EDE-Q'])
# Save the EDE-Q values for category 1 to a new CSV
pd.DataFrame(ede_q_values_for_category_2, columns=['EDE-Q']).to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/one_column_patient2.csv', index=False)
# Prepare an empty list to collect EDE-Q values for category 1
ede_q_values_for_category_C = []
# Loop through the rows of the dataframe
for index, row in df.iterrows():
    if row['category'] == 'C':
        ede_q_values_for_category_2.append(row['EDE-Q'])
# Save the EDE-Q values for category 1 to a new CSV
pd.DataFrame(ede_q_values_for_category_2, columns=['EDE-Q']).to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/one_column_control.csv', index=False)

'''

#data1 = pd.concat([group1,group2])
constant = 0.0000006
#data = data1.fillna(constant)
#data = np.log10(data.replace(0,constant))
#data = data1.replace(0, constant)
#data = group2.fillna(constant)
#print(data)
data  = np.log(data11.replace(0, constant))
#data =np.log10(data1.replace(0,constant))

X = data.drop('BMI', axis=1)
features = X.columns   # ['feature_names']
#print(features)
#y = data['Condition']
y = data['BMI']

######### BMI correlated ############
# Let's say you want to compute the correlation with respect to the feature named 'target_feature'
target = 'BMI'
# Compute Spearman correlation
correlation_series = data.corrwith(data[target], method='spearman')
# Convert series to DataFrame for better visualization
correlation_df = correlation_series.reset_index()
correlation_df.columns = ['Feature', 'Spearman Correlation']
correlation_df = correlation_df.sort_values(by='Spearman Correlation', ascending=False)
# Display the result
print(correlation_df)
######### ######### ######### ######### #########
######### ######### ######### ######### #########









#############################################
constant = 0.0000006
#data = data1.fillna(constant)
#data = np.log10(data.replace(0,constant))
#data = data1.replace(0, constant)
data11 = data11.fillna(constant)
#print(data)
data = np.log(data11.replace(0, constant))
#data = np.log10(data1.replace(0,constant))

X= data.drop('BMI', axis= 1)
y = data['BMI']
# Standardize the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Model hyperparameters
models = {
    "Ridge": Ridge(),
    "Lasso": Lasso(),
    "ElasticNet": ElasticNet(max_iter=100000, tol=1.046e-07),
    "BayesianRidge": BayesianRidge(),
    "KNN": KNeighborsRegressor(),
    "SVM Linear": SVR(kernel='linear'),
    "SVM RBF": SVR(kernel='rbf'),
    "Random Forest": RandomForestRegressor(),
#    "LightGBM": LGBMRegressor(),
    "CatBoost": CatBoostRegressor(verbose=0)
}
params = {
    "Ridge": {"alpha": [0.001, 0.01, 0.1, 1, 10, 100]},
    "Lasso": {"alpha": [0.001, 0.01, 0.1, 1, 10, 100]},
    "ElasticNet": {"alpha": [0.001, 0.01, 0.1, 1, 10, 100], "l1_ratio": [0.2, 0.4, 0.6, 0.8]},
    "BayesianRidge": {},
    "KNN": {"n_neighbors": [3, 5, 7, 9, 11, 13]},
    "SVM Linear": {"C": [0.01, 0.1, 1, 10], "epsilon": [0.01, 0.1, 0.5]},
    "SVM RBF": {"C": [0.01, 0.1, 1, 10], "epsilon": [0.01, 0.1, 0.5], "gamma": ["scale", "auto", 0.1, 1]},
    "Random Forest": {"n_estimators": [10, 50, 100], "max_depth": [None, 10, 20, 30], "min_samples_split": [2, 4], "min_samples_leaf": [1, 2]},
#    "LightGBM": {
#        "learning_rate": [0.01, 0.05, 0.1],
#        "n_estimators": [100, 500],
#        "num_leaves": [31, 50],
#        "lambda_l1": [0, 0.1, 0.5, 1],
#        "lambda_l2": [0, 0.1, 0.5, 1],
#         "min_child_samples": [20, 30],
#        "min_child_weight": [0.001, 0.01],
#        "max_depth": [-1, 15, 30, 50, 70, 80],
#        "max_bin": [255, 300]
#    },
    "CatBoost": {"iterations": [100, 500], "learning_rate": [0.01, 0.05, 0.1], "depth": [4, 6, 8]}
}

for name, model in models.items():
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    grid = GridSearchCV(model, param_grid=params[name], cv=kfold, scoring='neg_mean_squared_error', verbose=0, n_jobs=-1)
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    evs = explained_variance_score(y_test, y_pred)

    print(f"Model: {name}")
    print(f"Best Parameters: {grid.best_params_}")
    print(f"Test MSE: {mse}")
    print(f"R2 Score: {r2}")
    print(f"Explained Variance: {evs}")
    print("-"*50)

import pandas as pd
def clip_outliers(df):
    """
    Detects outliers using IQR method and clips them.
    Parameters:
    - df: DataFrame containing the data
    Returns:
    - DataFrame with outliers clipped
    """
    # Calculate Q1, Q3, and IQR
    Q1 = df.quantile(0.25)
    Q3 = df.quantile(0.75)
    IQR = Q3 - Q1
    # Calculate the lower and upper bounds to clip the data
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    # Clip the dataframe
    df_clipped = df.clip(lower=lower_bound, upper=upper_bound, axis=1)
    return df_clipped
# Example usage:
# Assuming df is your dataframe
df = pd.DataFrame({
    'A': [1, 2, 3, 4, 5, 6, 7, 8, 90],
    'B': [10, 20, 30, 40, 50, 60, 70, 80, 500]
})
#data = np.log2(df)
#data
clipped_df = clip_outliers(df)
print(clipped_df)


###################    Features selection and Many other selection ####################
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.ensemble import RandomForestRegressor, AdaBoostRegressor
from sklearn.svm import SVR
from sklearn.linear_model import ElasticNet
from sklearn.feature_selection import RFECV
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge, Lasso, ElasticNet, BayesianRidge
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import PolynomialFeatures, StandardScaler,  RobustScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.metrics import mean_squared_error, r2_score, explained_variance_score
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from sklearn.impute import SimpleImputer, KNNImputer
# Reading data
#data = pd.read_csv('your_data_path.csv')
#X = data.iloc[:, :-1]
#y = data.iloc[:, -1]
output_directory = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training'
data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')
#data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_control.txt',sep='\s+')
feature_data_1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
#data1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
group1 = pd.concat([data_group1, feature_data_1])
onecolumn = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/one_column_control.csv', sep ='\s+')
#data1 = onecolumn.join(feature_data_1, lsuffix='_onecolumn', rsuffix='_feature_data_1')
data1 = pd.concat([onecolumn, feature_data_1], axis='columns')
data11 = pd.concat([data1,data_group1], axis= 'columns')

#data11 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')

data_group2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T1.txt',sep='\s+')
#data_group2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_patient_T1.txtt',sep='\s+')
feature_data_2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')
#data1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')
#data_group2.insert(0,"Condition",1)
group2 = pd.concat([data_group2, feature_data_2])
data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T2.txt',sep='\s+')
#data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_patient_T2.txtt',sep='\s+')
feature_data_3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T2_Metadata.txt',sep='\s+')
group4 = pd.concat([data_group3, feature_data_3], axis=0)
#data1 = data_group1.join(feature_data_1, lsuffix='_data_group2', rsuffix='_feature_data_2')
#data1 = pd.concat([group1,group2])
#data1 = pd.concat([data_group2, feature_data_2], axis= 0)
# Splitting the columns based on data type
numerical_cols = data11.select_dtypes(include=['float64', 'int64']).columns
categorical_cols = data11.select_dtypes(include=['object']).columns
# It's mostly used for numerical columns, but you need to ensure data is normalized for better results
knn_imputer = KNNImputer(n_neighbors=10)
data11[numerical_cols] = knn_imputer.fit_transform(data11[numerical_cols])
# Load dataset (use your own dataset here)
#data = fetch_california_housing()
#X, y = data.data, data.target
constant = 0.0000009
data1 = data11.fillna(constant)
data = np.log10(data1.replace(0, constant))
'''
loc= data.iloc[:,1]
scaler  = RobustScaler()
dataa = scaler.fit_transform(data)
len(dataa[1])
dataa[0]
'''
X = data.drop('BMI', axis= 1)
y = data['BMI']

# Define models
models = {
    "Random Forest": RandomForestRegressor(),
    #"SVM": SVR(),
    "ElasticNet": ElasticNet(),
    "AdaBoost": AdaBoostRegressor()
}
# Parameters for grid search
params = {
    "Random Forest": {'n_estimators': [10, 50], 'max_depth': [None, 10]},
    #"SVM": {'C': [0.1, 1], 'kernel': ['linear', 'rbf']},
    "ElasticNet": {'alpha': [0.1, 1], 'l1_ratio': [0.5, 1]},
    "AdaBoost": {'n_estimators': [10, 50], 'learning_rate': [0.01, 0.1]}
}
'''
params = {
    "Random Forest": {'n_estimators': [10, 50], 'max_depth': [None, 10]},
    "SVM": {'C': [0.1, 1], 'kernel': ['linear', 'rbf']},
    "ElasticNet": {'alpha': [0.1, 1], 'l1_ratio': [0.5, 1]},
    "AdaBoost": {'n_estimators': [10, 50], 'learning_rate': [0.01, 0.1]}
}
'''
selected_features = {}
model_scores = {}
all_columns = X.columns.tolist()

print(X.shape, y.shape)
kf = KFold(n_splits=5, shuffle=True, random_state=42)
for name, model in models.items():
    print(f"Processing {name}...")
    # Feature selection using RFECV
    selector = RFECV(estimator=model, step=1, cv=kf, scoring='neg_mean_squared_error')
    selector = selector.fit(X, y)
    #selected_features[name] = np.where(selector.support_)[0]
    #selected_features[name] = list([X.columns[selector.support_]])
    selected_features[name] = [all_columns[i] for i in np.where(selector.support_)[0]]
    # Hyperparameter tuning with KFold
    best_mse = float('inf')
    best_rsquare = float('inf')
    best_explained_variance = float('inf')
    for train_index, test_index in kf.split(X):
        print("train_index = ",train_index, '\n')
        print("test index = ",test_index, '\n')
        X_train, X_test = X.iloc[train_index], X.iloc[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]
        #X_train, X_test, y_train, y_test = X.iloc[train_index, :], X.iloc[test_index, :], y.iloc[train_index], y.iloc[test_index]
        clf = GridSearchCV(model, params[name], cv=kf, scoring='neg_mean_squared_error')
        #clf.fit(X_train[:, selected_features[name]], y_train)
        #clf.fit(X_train.loc[:, selected_features[name]], y_train)
        clf.fit(X_train[selected_features[name]], y_train)
        #y_pred = clf.best_estimator_.predict(X_test[:, selected_features[name]])
        y_pred = clf.best_estimator_.predict(X_test[selected_features[name]])
        score = mean_squared_error(y_test, y_pred)
        explained_variance = explained_variance_score(y_test, y_pred)
        rsquare = r2_score(y_test, y_pred)
        print('explained variance', explained_variance)
        print('rsquare', rsquare)
        if score < best_mse:
            best_mse = score
        if rsquare < best_rsquare:
            rsquare = rsquare
        if explained_variance < best_explained_variance:
            best_explained_variance = explained_variance
    model_scores[name] = best_mse
    model_scores[name] = best_rsquare
    model_scores[name] = best_explained_variance
    print(f"{name} Best MSE: {best_mse:.4f}")
# Compare features
common_features = set(selected_features["Random Forest"])
for name, features in selected_features.items():
    common_features.intersection_update(features)

print("\nCommon Features Across Models:", common_features)

# Plot performance
plt.bar(model_scores.keys(), model_scores.values())
plt.ylabel('scores')
plt.legend()
plt.tight_layout()
plt.title('Model Performance Comparison')
plt.show()








# Import necessary libraries
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error

# Create synthetic data
#X, y = make_regression(n_samples=1000, n_features=5, noise=0.1, random_state=42)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Initialize the KNeighborsRegressor
knn_regressor = KNeighborsRegressor(n_neighbors=5)

# Train the model
knn_regressor.fit(X_train_scaled, y_train)

# Predict on the test set
y_pred = knn_regressor.predict(X_test_scaled)

# Evaluate the performance using mean squared error
mse = mean_squared_error(y_test, y_pred)
print(f"Mean Squared Error: {mse:.5f}")
print(explained_variance_score(y_test, y_pred))
print(r2_score(y_test, y_pred))



import numpy as np
import pandas as pd
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import r2_score, explained_variance_score, mean_squared_error
# Splitting dataset into train and test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Scaling features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
# Select top K features based on univariate statistical tests
K = 28  # you can change this value as per your requirement
select_k_best = SelectKBest(score_func=f_regression, k=K)
X_train_kbest = select_k_best.fit_transform(X_train_scaled, y_train)
X_test_kbest = select_k_best.transform(X_test_scaled)
#X_test_kbest
# Training KNN regressor
knn = KNeighborsRegressor(n_neighbors=5)
knn.fit(X_train_kbest, y_train)
# Predictions and evaluation
y_pred = knn.predict(X_test_kbest)
print("MSE", mean_squared_error(y_test, y_pred))
print("R^2 Score:", r2_score(y_test, y_pred))
print("Explained Variance:", explained_variance_score(y_test, y_pred))
selected_features_indices = select_k_best.get_support(indices=True)
print("Selected Features Indices:", selected_features_indices)



############# HYper parameter search for KNN regression model
import numpy as np
import pandas as pd
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import r2_score, explained_variance_score, mean_squared_error

# Splitting dataset into train and test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scaling features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Select top K features based on univariate statistical tests
K = 28  # Adjust this value as per your requirement
select_k_best = SelectKBest(score_func=f_regression, k=K)
X_train_kbest = select_k_best.fit_transform(X_train_scaled, y_train)
X_test_kbest = select_k_best.transform(X_test_scaled)

best_r2 = -np.inf
best_k = None
best_mse = np.inf

# Iterating through different k values to find the best one
for k in range(1, 21):  # Trying values from 1 to 20 neighbors
    knn = KNeighborsRegressor(n_neighbors=k)
    knn.fit(X_train_kbest, y_train)
    y_pred = knn.predict(X_test_kbest)
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)

    if r2 > best_r2:
        best_r2 = r2
        best_k = k
        best_mse = mse

print(f"Best R^2 Score: {best_r2:.4f} with {best_k} neighbors")
print(f"MSE for best model: {best_mse:.4f}")
print("Explained Variance:", explained_variance_score(y_test, y_pred))
selected_features_indices = select_k_best.get_support(indices=True)
print("Selected Features Indices:", selected_features_indices)







import numpy as np
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error

# Sample dataset creation for demonstration
#X, y = make_regression(n_samples=300, n_features=25, noise=0.1, random_state=42)

# Splitting dataset into train and test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scaling features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Training KNN regressor with all features
knn = KNeighborsRegressor(n_neighbors=5)
knn.fit(X_train_scaled, y_train)
y_pred_all_features = knn.predict(X_test_scaled)
mse_all_features = mean_squared_error(y_test, y_pred_all_features)

# Feature elimination
features_to_eliminate = []
for i in range(X_train_scaled.shape[1]):
    # Excluding one feature at a time
    X_train_excluded = np.delete(X_train_scaled, i, axis=1)
    X_test_excluded = np.delete(X_test_scaled, i, axis=1)

    # Training and predicting
    knn.fit(X_train_excluded, y_train)
    y_pred_excluded = knn.predict(X_test_excluded)
    mse_excluded = mean_squared_error(y_test, y_pred_excluded)

    # If MSE with the feature excluded is similar to or better than with all features
    if mse_excluded <= mse_all_features + 0.01:  # A threshold of 0.01 is used, adjust as needed
        features_to_eliminate.append(i)

print(f"Features to eliminate based on iterative selection: {features_to_eliminate}")




################ Optimization of Outliers ###############


import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.covariance import EllipticEnvelope
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import r2_score, explained_variance_score, mean_squared_error
from sklearn.impute import SimpleImputer, KNNImputer

output_directory = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training'
data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')
#data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_control.txt',sep='\s+')
feature_data_1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
#data1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
onecolumn = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/one_column_control.csv', sep ='\s+')
#data1 = onecolumn.join(feature_data_1, lsuffix='_onecolumn', rsuffix='_feature_data_1')
data1 = pd.concat([onecolumn, feature_data_1], axis='columns')
data11 = pd.concat([data1,data_group1], axis= 'columns')
# Splitting the columns based on data type
numerical_cols = data11.select_dtypes(include=['float64', 'int64']).columns
categorical_cols = data11.select_dtypes(include=['object']).columns
# It's mostly used for numerical columns, but you need to ensure data is normalized for better results
knn_imputer = KNNImputer(n_neighbors=10)
data11[numerical_cols] = knn_imputer.fit_transform(data11[numerical_cols])
# Load dataset (use your own dataset here)
constant = 0.0000009
data1 = data11.fillna(constant)
data = np.log10(data1.replace(0, constant))
X = data.drop('BMI', axis= 1)
y = data['BMI']
# Use DBSCAN to detect outliers
dbscan = DBSCAN(eps=0.5, min_samples=5)
clusters = dbscan.fit_predict(X)
X, y = X[clusters != -1], y[clusters != -1]



X
y

# Elliptic Envelope
envelope = EllipticEnvelope(contamination=0.1)  # adjust contamination as needed
outliers = envelope.fit_predict(X)
X, y = X[outliers != -1], y[outliers != -1]

# Tukey's Fences
Q1 = X.quantile(0.15)
Q3 = X.quantile(0.85)
IQR = Q3 - Q1
outliers = ((X < (Q1 - 1.5 * IQR)) | (X > (Q3 + 1.5 * IQR))).any(axis=1)
X, y = X[~outliers], y[~outliers]

X
y
# Splitting data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scaling data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# KNN Regressor
knn = KNeighborsRegressor(n_neighbors=5)
knn.fit(X_train, y_train)
y_pred = knn.predict(X_test)

print("MSE:", mean_squared_error(y_test, y_pred))
print("R^2 Score:", r2_score(y_test, y_pred))
print("Explained Variance:", explained_variance_score(y_test, y_pred))



#########################



import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor, NearestNeighbors
from sklearn.metrics import r2_score, mean_squared_error
import rrcf


output_directory = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training'
data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')
#data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_control.txt',sep='\s+')
feature_data_1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
#data1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
onecolumn = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/one_column_control.csv', sep ='\s+')
#data1 = onecolumn.join(feature_data_1, lsuffix='_onecolumn', rsuffix='_feature_data_1')
data1 = pd.concat([onecolumn, feature_data_1], axis='columns')
data11 = pd.concat([data1,data_group1], axis= 'columns')
constant = 0.0000009
data1 = data11.fillna(constant)
data = np.log10(data1.replace(0, constant))
X = data.drop('BMI', axis= 1)
y = data['BMI']



'''
# Initialize metrics
total_mse = 0
total_r2 = 0
n_splits = 5

kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

for train_index, test_index in kf.split(X):

    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]

    # Scaling features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ----- DBSCAN for Outlier Detection -----
    dbscan = DBSCAN(eps=0.5, min_samples=5)
    clusters = dbscan.fit_predict(X_train_scaled)
    outliers_dbscan = np.where(clusters == -1)

    # ----- RRCF for Outlier Detection -----
    forest = []
    num_trees = 40
    shingle_size = 4
    tree_size = 256

    # Create a forest of empty trees
    for _ in range(num_trees):
        tree = rrcf.RCTree()
        forest.append(tree)

    # Shingle the entire dataset
    points = list(rrcf.shingle(X_train_scaled, size=shingle_size))
    indices = np.arange(len(points))
    # Track which indices are in the tree
    index_seen = set()
    for index, point in enumerate(X_train_scaled):
        points = rrcf.shingle(point, size=shingle_size)
        for point in points:
            if len(point) < shingle_size:
                continue
                
            for tree in forest:
                tree.insert_point(point, index=index)
                if len(tree.leaves) > tree_size:
                    tree.forget_point(index - tree_size)

    avg_codisp = {}
    for index in range(X_train_scaled.shape[0]):
        avg_codisp[index] = np.mean([tree.codisp(index) for tree in forest])

    threshold = 100  # adjust as needed
    outliers_rrcf = np.where(np.array(list(avg_codisp.values())) > threshold)

    # ----- Tukey's Fences for Outlier Detection -----
    Q1 = np.percentile(y_train, 25)
    Q3 = np.percentile(y_train, 75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers_tukey = np.where((y_train < lower_bound) | (y_train > upper_bound))

    # Combine all outlier indices
    all_outliers = np.concatenate((outliers_dbscan[0], outliers_rrcf[0], outliers_tukey[0]))

    # Unique outlier indices
    unique_outliers = np.unique(all_outliers)

    # Filter out outliers from training data
    X_train_cleaned = np.delete(X_train_scaled, unique_outliers, axis=0)
    y_train_cleaned = np.delete(y_train, unique_outliers, axis=0)

    # Training KNN regressor
    knn = KNeighborsRegressor(n_neighbors=5)
    knn.fit(X_train_cleaned, y_train_cleaned)

    # Predictions and evaluation
    y_pred = knn.predict(X_test_scaled)
    total_mse += mean_squared_error(y_test, y_pred)
    total_r2 += r2_score(y_test, y_pred)

# Averaging performance metrics across all folds
print("Average MSE:", total_mse/n_splits)
print("Average R^2 Score:", total_r2/n_splits)
'''

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Define KFold
kf = KFold(n_splits=5, shuffle=True, random_state=42)
mse_scores = []
r2_scores = []
explained_variance_scores = []

for train_index, test_index in kf.split(X_scaled):
    X_train, X_test = X_scaled[train_index], X_scaled[test_index]
    y_train, y_test = y[train_index], y[test_index]

    # ----- DBSCAN for Outlier Detection -----
    dbscan = DBSCAN(eps=0.5, min_samples=5)
    clusters = dbscan.fit_predict(X_train)
    outliers_dbscan = np.where(clusters == -1)

    # ----- RRCF for Outlier Detection -----
    forest = []
    num_trees = 40
    shingle_size = 4
    tree_size = 256

    for _ in range(num_trees):
        tree = rrcf.RCTree()
        forest.append(tree)
    unique_index = 0
    for index, point in enumerate(X_train):
        points = rrcf.shingle(point, size=shingle_size)
        for point in points:
            if len(point) < shingle_size:
                continue
            for tree in forest:
                tree.insert_point(point, index=unique_index)
                if len(tree.leaves) > tree_size:
                    tree.forget_point(unique_index - tree_size)
            unique_index += 1

    avg_codisp = {}
    for index in range(unique_index):
        avg_codisp[index] = np.mean([tree.codisp(index) for tree in forest])
    threshold = 100
    outliers_rrcf = np.where(np.array(list(avg_codisp.values())) > threshold)

    # ----- Tukey's Fences for Outlier Detection -----
    Q1 = np.percentile(y_train, 25)
    Q3 = np.percentile(y_train, 75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers_tukey = np.where((y_train < lower_bound) | (y_train > upper_bound))

    # Combine all outlier indices
    all_outliers = np.concatenate((outliers_dbscan[0], outliers_rrcf[0], outliers_tukey[0]))
    unique_outliers = np.unique(all_outliers)

    # Filter out outliers from training data
    X_train_cleaned = np.delete(X_train, unique_outliers, axis=0)
    y_train_cleaned = np.delete(y_train, unique_outliers, axis=0)

    # Training KNN regressor
    knn = KNeighborsRegressor(n_neighbors=5)
    knn.fit(X_train_cleaned, y_train_cleaned)

    # Predictions and evaluation
    y_pred = knn.predict(X_test)
    mse_scores.append(mean_squared_error(y_test, y_pred))
    r2_scores.append(r2_score(y_test, y_pred))
    explained_variance_scores.append(explained_variance_score(y_test, y_pred))

print("Average MSE across all folds:", np.mean(mse_scores))
print("Average R^2 Score across all folds:", np.mean(r2_scores))
print("Average Explained Variance across all folds:", np.mean(explained_variance_scores))





################# Multiple methods of hanling outliers ###########


import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor, NearestNeighbors
from sklearn.metrics import r2_score, mean_squared_error, explained_variance_score
import rrcf
output_directory = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training'
data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')
#data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_control.txt',sep='\s+')
feature_data_1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
#data1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
onecolumn = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/one_column_control.csv', sep ='\s+')
#data1 = onecolumn.join(feature_data_1, lsuffix='_onecolumn', rsuffix='_feature_data_1')
data1 = pd.concat([onecolumn, feature_data_1], axis='columns')
data11 = pd.concat([data1,data_group1], axis= 'columns')
constant = 0.0000009
data1 = data11.fillna(constant)
data = np.log10(data1.replace(0, constant))
X = data.drop('BMI', axis= 1)
y = data['BMI']



# Example: Checking VIF
from statsmodels.stats.outliers_influence import variance_inflation_factor

# Calculate VIF for each predictor variable
vif_data = pd.DataFrame()
vif_data["Variable"] = X.columns
vif_data["VIF"] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
print(vif_data)


# Removing most multicollinear variables
cols_to_drop = ['butyrate', 'propionate', 'acetate', 'Bacteroides', 'Eubacterium', 'Faecalibacterium']
X_reduced = X.drop(columns=cols_to_drop)

# Recalculating VIF
vif_data_reduced = pd.DataFrame()
vif_data_reduced["Variable"] = X_reduced.columns
vif_data_reduced["VIF"] = [variance_inflation_factor(X_reduced.values, i) for i in range(X_reduced.shape[1])]
print(vif_data_reduced)







# Configuration for outlier detection methods
use_dbscan =  True
use_rrcf = False
use_tukey = False
use_knn_outlier = False

kf = KFold(n_splits=5, shuffle=True, random_state=42)

results = {
    'MSE': [],
    'R2': [],
    'Explained Variance': []
}

for train_index, test_index in kf.split(X):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]

    # Scaling features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    all_outliers = []

    # DBSCAN for Outlier Detection
    if use_dbscan:
        dbscan = DBSCAN(eps=4, min_samples=2)
        clusters = dbscan.fit_predict(X_train_scaled)
        outliers_dbscan = np.where(clusters == -1)[0]
        all_outliers.extend(outliers_dbscan)

    # RRCF for Outlier Detection
    if use_rrcf:
        num_trees = 100   # relaxed change is   100 is relaxed then 20
        tree_size = 590   # bigger the number, more relaxed size is
        forest = [rrcf.RCTree() for _ in range(num_trees)]
        for tree in forest:
            for index, point in enumerate(X_train_scaled):
                tree.insert_point(point, index=index)
                while len(tree.leaves) > tree_size:
                    tree.forget_point(np.random.choice(list(tree.leaves.keys())))
        avg_codisp = {}
        for index in range(X_train_scaled.shape[0]):
            avg_codisp[index] = np.mean([tree.codisp(index) for tree in forest])
        threshold = np.percentile(list(avg_codisp.values()), 98)
        outliers_rrcf = [index for index, codisp in avg_codisp.items() if codisp > threshold]
        all_outliers.extend(outliers_rrcf)

    # Tukey's Fences for Outlier Detection
    if use_tukey:
        Q1 = np.percentile(y_train, 15) # 0.25 %
        Q3 = np.percentile(y_train, 85) # 0.75 #
        IQR = Q3 - Q1
        lower_bound = Q1 - 2.5 * IQR  # 1.5 is aggressive choice
        upper_bound = Q3 + 2.5 * IQR
        outliers_tukey = np.where((y_train < lower_bound) | (y_train > upper_bound))[0]
        all_outliers.extend(outliers_tukey)

    # KNN for Outlier Detection
    if use_knn_outlier:
        nbrs = NearestNeighbors(n_neighbors=20).fit(X_train_scaled)
        distances, indices = nbrs.kneighbors(X_train_scaled)
        outlier_score = distances[:, -1]
        threshold = np.percentile(outlier_score, 98)
        outliers_knn = np.where(outlier_score > threshold)[0]
        all_outliers.extend(outliers_knn)

    # After all outlier detection methods, combine and filter
    unique_outliers = np.unique(all_outliers)

    # Filter out outliers from training data
    X_train_cleaned = np.delete(X_train_scaled, unique_outliers, axis=0)
    y_train_cleaned = y_train.reset_index(drop=True).drop(unique_outliers)

    # Training KNN regressor
    knn = KNeighborsRegressor(n_neighbors=5)
    knn.fit(X_train_cleaned, y_train_cleaned)

    # Predictions and evaluation
    y_pred = knn.predict(X_test_scaled)
    results['MSE'].append(mean_squared_error(y_test, y_pred))
    results['R2'].append(r2_score(y_test, y_pred))
    results['Explained Variance'].append(explained_variance_score(y_test, y_pred))

# Final average results
print("Average MSE:", np.mean(results['MSE']))
print("Average R^2 Score:", np.mean(results['R2']))
print("Average Explained Variance:", np.mean(results['Explained Variance']))




