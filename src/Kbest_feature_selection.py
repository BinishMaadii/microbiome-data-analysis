from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.metrics import mean_squared_error, explained_variance_score, r2_score, mean_absolute_error, \
    median_absolute_error
from sklearn.linear_model import BayesianRidge
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.feature_selection import RFECV
from sklearn.preprocessing import PowerTransformer
from statsmodels.stats.outliers_influence import variance_inflation_factor
import pandas as pd
from sklearn.impute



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
data11 = pd.concat([data1,data_group1], axis= 'columns')

constant = 0.0000009

imputer = IterativeImputer(random_state=0)
data11_imputed = imputer.fit_transform(data11)
data11_ = pd.DataFrame(data11_imputed, columns=data11.columns)

dataa = (data11_.replace(0,constant))


power = PowerTransformer(method='yeo-johnson', standardize=True)
data = pd.DataFrame(power.fit_transform(dataa), columns=dataa.columns)

scaler = StandardScaler()
data = pd.DataFrame(power.fit_transform(dataa), columns=dataa.columns)

data= data.drop(66)
X = data.drop('BMI', axis= 1)
y = data['BMI']




kf = KFold(n_splits=5, shuffle=True, random_state=42)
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

    # ------------------ SelectKBest ------------------
    selector_kbest = SelectKBest(f_regression, k=num_features_to_select)
    X_train_selected = selector_kbest.fit_transform(X_train_scaled, y_train)
    X_test_selected = selector_kbest.transform(X_test_scaled)

    # Convert back to dataframe for consistency
    selected_features = X_train_scaled.columns[selector_kbest.get_support()]
    X_train_selected = pd.DataFrame(X_train_selected, columns=selected_features)
    X_test_selected = pd.DataFrame(X_test_selected, columns=selected_features)

    # Repeat the similar structure for VIF and RFECV
    # ------------------ VIF ------------------
    # ... [VIF related code here]

    # ------------------ RFECV ------------------
    # ... [RFECV related code here]

    # Model training, prediction, and evaluation remains common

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
    mse_scores.append(mean_squared_error(y_test, y_pred))
    explained_var_scores.append(explained_variance_score(y_test, y_pred))
    outer_scores.append(r2_score(y_test, y_pred))
    rmse_scores.append(np.sqrt(mse))
    mae_scores.append(mean_absolute_error(y_test, y_pred))
    medae_scores.append(median_absolute_error(y_test, y_pred))

    print(f"Fold {len(outer_scores)}:")
    print(f"R^2 Score: {r2}")
    print(f"Mean Squared Error: {mse}")
    print(f"Explained Variance: {explained_var}")
    print(f'Uncertainty in standard deviation : {y_std}')
    print("-" * 50)




from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.metrics import mean_squared_error, explained_variance_score, r2_score, mean_absolute_error, median_absolute_error
from sklearn.linear_model import BayesianRidge
from sklearn.model_selection import KFold, RFECV, GridSearchCV
from sklearn.preprocessing import PowerTransformer
from statsmodels.stats.outliers_influence import variance_inflation_factor

kf = KFold(n_splits=5, shuffle=True, random_state=42)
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
