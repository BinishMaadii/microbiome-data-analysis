import pandas as pd
import numpy as np
from autofeatselect import CorrelationCalculator, FeatureSelector, AutoFeatureSelect
# Simulated data
np.random.seed(42)
n_samples = 100
n_features = 5
data = {
    'feature1': np.random.rand(n_samples),
    'feature2': np.random.rand(n_samples),
    'feature3': np.random.rand(n_samples),
    'feature4': np.random.rand(n_samples),
    'feature5': np.random.rand(n_samples),
    'target': np.random.rand(n_samples)  # Simulated target variable
}
df = pd.DataFrame(data)
# Define the target variable and features
target = "target"  # Replace "target" with the name of your target variable
features = df.columns.tolist()
features.remove(target)
# Split the data into features (X) and the target variable (y)
X = df[features]
y = df[target]
# Split the data into training and test sets
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Step 1: Calculate numeric correlations
corr_calc = CorrelationCalculator()
num_static_feats = ['x1', 'x2']
corr_df_num, num_remove_list = corr_calc.numeric_correlations(X=X_train, features=features, threshold=0.9,static_features=num_static_feats, corr_method='pearson')
print(num_remove_list)
# Step 2: Remove correlated features
num_feat = [c for c in features if c not in num_remove_list]
print(num_feat)
# Step 3: Create a FeatureSelector instance and specify modeling type (Regressor or Classifier)
#feat_selector = FeatureSelector(modeling_type='Regressor', X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test, numeric_columns=num_feat, seed=24) # for multiple
#print(self.X_train)
#feat_selector = FeatureSelector(modeling_type='regression', X_train=X_train, y_train=y_train, X_test=None, y_test=None, numeric_columns=num_feat, categorical_columns=[], seed=24) # for single

feat_selector = AutoFeatureSelect(modeling_type='Regressor', X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test, numeric_columns=num_feat,categorical_columns=[], seed=24)

print(num_feat)

from sklearn.linear_model import Lasso
lasso_model = Lasso(alpha=0.0001)  # You can adjust the hyperparameters as needed
lasso_model.fit(X_train[num_feat], y_train)

# Get the feature importances from the Lasso model
lasso_importance = lasso_model.coef_
# Step 4: Perform feature selection (e.g., using LASSO)
#lasso_importance_df = feat_selector.lasso_importance_df(features=features)

print(lasso_importance)
# Step 4: Select features based on importance threshold (you can adjust this threshold)
selected_features = [feat for feat, importance in zip(num_feat, lasso_importance) if abs(importance) > 0.1]

print (selected_features)
# Step 5: Access selected features
#selected_features = feat_selector.selected_features_

# Step 6: Train a model using the selected features
#from sklearn.linear_model import Lasso
from sklearn.metrics import mean_squared_error


print(X_train[selected_features])
print (y_train)
#lasso_model = Lasso(alpha=0.1)  # You can adjust the hyperparameters as needed
lasso_model.fit(X_train[selected_features], y_train)
y_pred = lasso_model.predict(X_test[selected_features])

# Step 7: Evaluate the model
mse = mean_squared_error(y_test, y_pred)
print(f"Mean Squared Error: {mse}")

# Print the selected features
print("Selected Features:")
print(selected_features)

















import pandas as pd
import numpy as np
from autofeatselect import CorrelationCalculator, FeatureSelector, AutoFeatureSelect

# Load your data (replace this with your data loading code)
#data = pd.read_csv("your_data.csv")  # Assuming your data is in a CSV file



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


data1 = pd.concat([group1,group2])
#print(data1)
constant = 1e-10
data = data1.fillna(constant)




# Define the target variable and features
target = "BMI"  # Replace "target" with the name of your target variable
features = data.columns.tolist()
features.remove(target)

# Split the data into features (X) and the target variable (y)
X = data[features]
y = data[target]

# Split the data into training and test sets
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 1: Calculate numeric correlations
corr_calc = CorrelationCalculator()
corr_df_num, num_remove_list = corr_calc.numeric_correlations(X_train, features=features, threshold=0.9)

# Step 2: Remove correlated features
num_feat = [c for c in features if c not in num_remove_list]
print(X_train, "Xtrain", y_train, "y_train", "X_test", y_test, "y_test")
print(num_feat)
# Step 3: Create a FeatureSelector instance and specify modeling type (Regressor or Classifier)
feat_selector = FeatureSelector(modeling_type='Regressor', X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test, numeric_columns=num_feat, seed=24)




# Check for missing values in X_train, X_test, and num_feat
print("Missing values in X_train:")
print(y_train.isna().sum())

print("Missing values in X_test:")
print(y_test.isna().sum())

print("num_feat:")
print(num_feat)


# Step 4: Perform feature selection (e.g., using LASSO)
lasso_importance_df = feat_selector.lasso_importance_df(features=features)

# Step 5: Access selected features
selected_features = feat_selector.selected_features_

# Step 6: Train a model using the selected features
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_squared_error

lasso_model = Lasso(alpha=0.1)  # You can adjust the hyperparameters as needed
lasso_model.fit(X_train[selected_features], y_train)
y_pred = lasso_model.predict(X_test[selected_features])

# Step 7: Evaluate the model
mse = mean_squared_error(y_test, y_pred)
print(f"Mean Squared Error: {mse}")

# Print the selected features
print("Selected Features:")
print(selected_features)








#################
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
X, y = load_diabetes(return_X_y=True)

print ("X", X, "and  Y = ", y)
features = load_diabetes()['feature_names']
print (features)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', Lasso())
])

search = GridSearchCV(pipeline,
                      {'model__alpha': np.arange(0.1, 10, 0.1)},
                      cv=5, scoring="neg_mean_squared_error", verbose=3
                      )

search.fit(X_train, y_train)
print(search.best_params_)
coefficients = search.best_estimator_.named_steps['model'].coef_
importance = np.abs(coefficients)
print(importance)
print(np.array(features)[importance > 0])
print(np.array(features)[importance == 0])