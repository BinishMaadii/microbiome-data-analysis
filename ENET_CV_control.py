from sklearn.linear_model import ElasticNetCV
from sklearn.metrics import r2_score, mean_squared_error, explained_variance_score
from sklearn.model_selection import KFold, learning_curve
from sklearn.pipeline import Pipeline
import numpy as np
import csv
from sklearn.metrics import roc_auc_score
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
#import warnings
#warnings.filterwarnings("ignore", category=UserWarning)
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import ElasticNet
from skopt import BayesSearchCV
output_directory = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training'
data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')
#data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_control.txt',sep='\s+')
feature_data_1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
#data1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
onecolumn = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/one_column_control.csv', sep ='\s+')
data1 = pd.concat([onecolumn, feature_data_1], axis='columns')

#data11 = pd.concat([data1, data_group1], axis= 'columns')

data11 = pd.concat([data_group1,feature_data_1],axis='columns')
'''
constant = 0.0000009
data11_ = data11.fillna(constant)
dataas = (data11_.replace(0,constant))
'''
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
constant = 0.0000009
imputer = IterativeImputer(random_state=0)
data11_imputed = imputer.fit_transform(data11)
data11_ = pd.DataFrame(data11_imputed, columns=data11.columns)
dataas = (data11_.replace(0,constant))

#constant = 0.0000009
#data11_ = data11.fillna(constant)
#dataas = (data11_.replace(0,constant))

#data_s = np.log1p(dataas)

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
#data_scaled = pd.DataFrame(scaler.fit_transform(dataas),columns=dataas.columns)
data_s = pd.DataFrame(scaler.fit_transform(dataas),columns=dataas.columns)

#from sklearn.preprocessing import PowerTransformer
#scaler = PowerTransformer(method='yeo-johnson')
#data_scaled= pd.DataFrame(scaler.fit_transform(data_s), columns=data_s.columns)

from sklearn.preprocessing import MaxAbsScaler # first StandardScaler then this
transformer = MaxAbsScaler()
data_scaled = pd.DataFrame(transformer.fit_transform(data_s), columns=data_s.columns)

#from sklearn.preprocessing import RobustScaler
#transformer = RobustScaler()
#data_scaled = pd.DataFrame(transformer.fit_transform(data_s), columns=data_s.columns)

mean_vector = np.mean(data_scaled, axis=0)
covariance_matrix = np.cov(data_scaled, rowvar=False)
num_samples = 10000 #5000
np.random.seed(42)
multivariate_samples = np.random.multivariate_normal(mean_vector, covariance_matrix, num_samples)
samples_df = pd.DataFrame(multivariate_samples, columns=data_scaled.columns)
list_of_features = samples_df.columns
len(list_of_features)



microbiome_names = [
    'Akkermansia', 'Alistipes', 'Anaerostipes', 'Bacteroides', 'Barnesiella',
    'Bifidobacterium', 'Blautia', 'Collinsella', 'Dialister', 'Erysipelatoclostridium',
    'Eubacterium', 'Faecalibacterium', 'Lachnoclostridium', 'Oscillibacter',
    'Parabacteroides', 'Prevotella', 'Ruminiclostridium', 'Ruminococcus'
]


microbiome = samples_df[microbiome_names]
microbiome.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/microbiome_ENET_CV_control.txt', sep='\t',index=False)

metabolite = samples_df.drop(microbiome_names,axis=1)
metabolite

metabolite.to_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/metabolite_ENET_CV_control.csv",sep='\t' ,index=False)




#from sklearn.preprocessing import StandardScaler
#scaler = StandardScaler()
#data_scaled = pd.DataFrame(scaler.fit_transform(dataas),columns=dataas.columns)
#samples_df_scaled = pd.DataFrame(scaler.fit_transform(samples_df),columns=samples_df.columns)

import seaborn as sns
sns.pairplot(samples_df)
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/pairplot_ENET_CV_control.pdf')


#X = samples_df.drop(['BMI', 'Barnesiella'], axis= 1)
X = samples_df.drop(['BMI'], axis=1)
y = samples_df['BMI']

samples_df.to_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/sample_df_ENET_CV_control.csv", index=False)

X.to_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Features_ENET_CV_control.csv", index=False)



#X = samples_df_scaled.drop(['BMI'], axis=1)
#y = samples_df_scaled['BMI']


#kf = KFold(n_splits=20, shuffle=True, random_state=42)
fold_results = []
train_sizes_all = []
train_scores_all = np.array([])
test_scores_all = np.array([])
train_sizes_list = []

X_main, X_val, y_main, y_val = train_test_split(X, y, test_size=0.1, random_state=42)

kf = KFold(n_splits=10, shuffle=True, random_state=42)

fold_results = []

for train_index, test_index in kf.split(X_main):
    X_train, X_test = X_main.iloc[train_index], X_main.iloc[test_index]
    y_train, y_test = y_main.iloc[train_index], y_main.iloc[test_index]
    y_train_scaled = y_train
#for train_index, test_index in kf.split(X):
#    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
#    y_train, y_test = y.iloc[train_index], y.iloc[test_index]
#    y_train_scaled = y_train
    #pipeline = Pipeline([
    #    ('en', ElasticNetCV(l1_ratio=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 1],
    #                        n_alphas=100, max_iter=10000, tol=0.0001, cv=10))
    #])
    pipeline = Pipeline([
        ('en', ElasticNetCV(l1_ratio=[0.1,0.2,0.4,0.5,0.6,0.7,0.8,0.85,0.9,0.95,0.96,0.97,0.98,0.99,1],
                            n_alphas=20, max_iter=10000, tol=0.0001, cv=10, n_jobs=-1, selection='cyclic'))
    ])
    #train_sizes, train_scores, test_scores = learning_curve(
    #    pipeline, X_train, y_train, cv=10,
    #    train_sizes=np.linspace(0.1, 1.0, 10),
    #    scoring='neg_mean_squared_error', n_jobs=-1
    #)
    # Continue from the last code block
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

    # Compute residuals
    residuals_train = y_train_scaled - y_pred_train_scaled
    residuals_test = y_test - y_pred_test_scaled

    results = {
        "best_params": pipeline.named_steps['en'].alpha_,
        "l1_ratio": pipeline.named_steps['en'].l1_ratio_,
        "train_r2_scaled": train_r2_scaled,
        "train_mse_scaled": train_mse_scaled,
        "train_ev_scaled": train_ev_scaled,
        "test_r2_scaled": test_r2_scaled,
        "test_mse_scaled": test_mse_scaled,
        "test_ev_scaled": test_ev_scaled,
    }
    fold_results.append(results)

for idx, fold in enumerate(fold_results, 1):
    print(f"Fold {idx}")
    print("Best Parameters:", fold["best_params"])
    print("l1_ratio",fold['l1_ratio'])
    print("Train R^2 (scaled):", fold["train_r2_scaled"])
    print("Train MSE (scaled):", fold["train_mse_scaled"])
    print("Train Exp. Variance (scaled):", fold["train_ev_scaled"])
    print("Test R^2 (scaled):", fold["test_r2_scaled"])
    print("Test MSE (scaled):", fold["test_mse_scaled"])
    print("Test Exp. Variance (scaled):", fold["test_ev_scaled"])
    print("\n")

# Calculate mean values
mean_train_r2_scaled = np.mean([fold["train_r2_scaled"] for fold in fold_results])
mean_train_mse_scaled = np.mean([fold["train_mse_scaled"] for fold in fold_results])
mean_train_ev_scaled = np.mean([fold["train_ev_scaled"] for fold in fold_results])
mean_test_r2_scaled = np.mean([fold["test_r2_scaled"] for fold in fold_results])
mean_test_mse_scaled = np.mean([fold["test_mse_scaled"] for fold in fold_results])
mean_test_ev_scaled = np.mean([fold["test_ev_scaled"] for fold in fold_results])

# Display the mean values
print("##### Mean Results Across All Folds #####")
print("Train R^2 (scaled):", mean_train_r2_scaled)
print("Train MSE (scaled):", mean_train_mse_scaled)
print("Train Exp. Variance (scaled):", mean_train_ev_scaled)
print("Test R^2 (scaled):", mean_test_r2_scaled)
print("Test MSE (scaled):", mean_test_mse_scaled)
print("Test Exp. Variance (scaled):", mean_test_ev_scaled)

#print(random_search.best_estimator_)

random_search = pipeline.named_steps['en']
print(random_search.alpha_)
print(random_search.l1_ratio_)
random_search.coef_
best_alpha= random_search.alpha_
best_l1_ratio = random_search.l1_ratio_

best_model = ElasticNet(alpha=best_alpha, l1_ratio=best_l1_ratio, max_iter=10000,tol=0.00001)
best_model.fit(X,y)
scores = cross_val_score(best_model, X, y, cv=10, scoring='neg_mean_squared_error')
print("Validation Mean MSE:", -scores.mean())
print("Standard Deviation:", scores.std())
#######
scores_r2 = cross_val_score(best_model, X, y, cv=10, scoring='r2')
print("Validation Mean R^2:", scores_r2.mean())
print("Standard Deviation:", scores_r2.std())
#######
scores_ev = cross_val_score(best_model, X, y, cv=10, scoring='explained_variance')
print("Validation Mean Explained Variance:", scores_ev.mean())
print("Standard Deviation:", scores_ev.std())
best_model.coef_

######### #############

best_alpha = pipeline.named_steps['en'].alpha_
best_l1_ratio = pipeline.named_steps['en'].l1_ratio_
feature_coefficients = pipeline.named_steps['en'].coef_
intercept = pipeline.named_steps['en'].intercept_

print(f'Best alpha: {best_alpha}')
print(f'Best l1_ratio: {best_l1_ratio}')
print(f'Feature coefficients: {feature_coefficients}')
print(f'Intercept: {intercept}')


elastic_net_model = pipeline.named_steps['en']

best_alpha = elastic_net_model.alpha_
best_l1_ratio = elastic_net_model.l1_ratio_
feature_coefficients = elastic_net_model.coef_
intercept = elastic_net_model.intercept_
mse_path = elastic_net_model.mse_path_
alphas = elastic_net_model.alphas_
n_iter = elastic_net_model.n_iter_

# Now print or use these values as needed
print(f'Best alpha: {best_alpha}')
print(f'Best l1_ratio: {best_l1_ratio}')
print(f'Feature coefficients: {feature_coefficients}')
print(f'Intercept: {intercept}')
print(f'Mean Squared Error Path: {mse_path}')
print(f'Alphas: {alphas}')
print(f'Number of Iterations: {n_iter}')

#max_iter=10000, tol=0.0001

scores_r2 = cross_val_score(ElasticNet(alpha=best_alpha,l1_ratio=best_l1_ratio,max_iter=100,tol=0.0001), X_val, y_val, cv=10, scoring='r2')
print("Validation Mean R^2:", np.round((scores_r2.mean())*100))
print("Standard Deviation:", np.round((scores_r2.std())*100))
#######
scores_ev = cross_val_score(ElasticNet(alpha=best_alpha,l1_ratio=best_l1_ratio,max_iter=100,tol=0.0001), X_val, y_val, cv=10, scoring='explained_variance')
print("Validation Mean Explained Variance:", np.round((scores_ev.mean())*100))
print("Standard Deviation:", np.round((scores_ev.std())*100))



scores_r2 = cross_val_score(ElasticNet(alpha=best_alpha,l1_ratio=best_l1_ratio,max_iter=1000,tol=0.0001), X_val, y_val, cv=5, scoring='r2')
print("Validation Mean R^2:", (scores_r2.mean()))
print("Standard Deviation:", (scores_r2.std()))
#######
scores_ev = cross_val_score(ElasticNet(alpha=best_alpha,l1_ratio=best_l1_ratio,max_iter=1000,tol=0.0001), X_val, y_val, cv=5, scoring='explained_variance')
print("Validation Mean Explained Variance:", (scores_ev.mean()))
print("Standard Deviation:", (scores_ev.std()))
##########


# Assume model is your trained model
y_pred = model.predict(X_test)
residuals = y_test - y_pred

############# SHAP Interpretable


###########  ####################
best_model.coef_
best_model.intercept_
feature_weights = pipeline.named_steps['en'].coef_
feature_weights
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

ax.set_title('Feature Weights from ElasticNet (Control Group)', fontsize=20)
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



##############


from sklearn.model_selection import train_test_split

# Split the data into a "main training set" and a "validation set".
X_main, X_val, y_main, y_val = train_test_split(X, y, test_size=0.1, random_state=42)

kf = KFold(n_splits=10, shuffle=True, random_state=42)

fold_results = []

for train_index, test_index in kf.split(X_main):
    X_train, X_test = X_main.iloc[train_index], X_main.iloc[test_index]
    y_train, y_test = y_main.iloc[train_index], y_main.iloc[test_index]

    pipeline = Pipeline([
        ('en', ElasticNetCV(l1_ratio=[0.1, 0.2, 0.3, 0.4, 0.5, 0.85, 0.88, 0.9, 0.92, 0.95, 0.97, 0.98, 0.99, 1],
                            n_alphas=1000, max_iter=10000, tol=0.0001, cv=10, n_jobs=-1))
    ])

    pipeline.fit(X_train, y_train)

    y_pred_train = pipeline.predict(X_train)
    y_pred_test = pipeline.predict(X_test)

    # Compute metrics for the train set
    train_r2 = r2_score(y_train, y_pred_train)
    train_mse = mean_squared_error(y_train, y_pred_train)
    train_ev = explained_variance_score(y_train, y_pred_train)

    # Compute metrics for the test set
    test_r2 = r2_score(y_test, y_pred_test)
    test_mse = mean_squared_error(y_test, y_pred_test)
    test_ev = explained_variance_score(y_test, y_pred_test)

    results = {
        "best_alpha": pipeline.named_steps['en'].alpha_,
        "best_l1_ratio": pipeline.named_steps['en'].l1_ratio_,
        "train_r2": train_r2,
        "train_mse": train_mse,
        "train_ev": train_ev,
        "test_r2": test_r2,
        "test_mse": test_mse,
        "test_ev": test_ev,
    }

    fold_results.append(results)


#best_model = pipeline.best_estimator_
# After training on all folds, validate on the separate validation set
y_val_pred = pipeline.predict(X_val)
val_r2 = r2_score(y_val, y_val_pred)
val_mse = mean_squared_error(y_val, y_val_pred)
val_ev = explained_variance_score(y_val, y_val_pred)

print("Validation R^2:", val_r2)
print("Validation MSE:", val_mse)
print("Validation Explained Variance:", val_ev)

best_model = pipeline.named_steps['en']
best_model.coef_
pipeline.named_steps['en'].alpha_
pipeline.named_steps['en'].l1_ratio

#selected_model = pipeline.named_steps['en']
#best_selected_model = pipeline.fit(X_main,y_main)
best_selected_model = pipeline.fit(X_val,y_val)
print(best_selected_model)

best_selected_model.alpha_
best_alpha = pipeline.named_steps['en'].alpha_
best_l1_ratio = pipeline.named_steps['en'].l1_ratio_
feature_coefficients = pipeline.named_steps['en'].coef_
len(feature_coefficients)
print("Best alpha:", best_alpha)
print("Best l1_ratio:", best_l1_ratio)
print("Feature Coefficients:", feature_coefficients)



#### Mutual Information ########

feature_names = X.columns
feature_weights_df = pd.DataFrame({
    'Feature': feature_names,
    'Weight': pipeline.named_steps['en'].coef_  # You should have this from previous steps
}).sort_values(by='Weight', ascending=False)

print("Feature weights  = ", feature_weights_df)

from sklearn.feature_selection import mutual_info_regression
from sklearn.metrics import normalized_mutual_info_score
mi = mutual_info_regression(X, y)
mi_series = pd.Series(mi, index=X.columns)
mi_series.sort_values(ascending=False, inplace=True)
print(mi_series)

mi = normalized_mutual_info_score(X, y)
mi_series = pd.Series(mi, index=X.columns)
mi_series.sort_values(ascending=False, inplace=True)
print(mi_series)

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import adjusted_mutual_info_score
le = LabelEncoder()
y_encoded = le.fit_transform(y)
X_encoded = X.apply(le.fit_transform)

for column in X_encoded.columns:
    ami_score = adjusted_mutual_info_score(X_encoded[column], y_encoded)
    print(f'AMI score between {column} and target: {ami_score}')


#Validation R^2: 0.6130253062213014
#Validation MSE: 0.028624982943701353
#Validation Explained Variance: 0.6148364708824646

#best_model = ElasticNet(alpha=best_alpha, l1_ratio=best_l1_ratio, max_iter=10000,tol=0.0001)
scores = cross_val_score(pipeline, X_val, y_val, cv=10, scoring='neg_mean_squared_error')
print("Validation Mean MSE:", -scores.mean())
print("Standard Deviation:", scores.std())
########
scores_r2 = cross_val_score(pipeline, X_val, y_val, cv=5, scoring='r2')
print("Validation Mean R^2:", scores_r2.mean())
print("Standard Deviation:", scores_r2.std())

scores_r2 = cross_val_score(ElasticNet(alpha=5.799559580686392e-05, l1_ratio=1, max_iter=100), X_val, y_val, cv=3, scoring='r2')
print(scores_r2)
print("Without CV Validation Mean R^2:", scores_r2.mean())
print("Without CV Standard Deviation:", scores_r2.std())

#######
scores_ev = cross_val_score(pipeline, X_val, y_val, cv=10, scoring='explained_variance')
print("Validation Mean Explained Variance:", scores_ev.mean())
print("Standard Deviation:", scores_ev.std())


for idx, fold in enumerate(fold_results, 1):
    print(f"Fold {idx}")
    print("Best Alpha:", fold["best_alpha"])
    print("l1_ratio",fold['best_l1_ratio'])
    print("Train R^2 (scaled):", fold["train_r2"])
    print("Train MSE (scaled):", fold["train_mse"])
    print("Train Exp. Variance (scaled):", fold["train_ev"])
    print("Test R^2 (scaled):", fold["test_r2"])
    print("Test MSE (scaled):", fold["test_mse"])
    print("Test Exp. Variance (scaled):", fold["test_ev"])
    print("\n")

# Calculate mean values
mean_train_r2_scaled = np.mean([fold["train_r2"] for fold in fold_results])
mean_train_mse_scaled = np.mean([fold["train_mse"] for fold in fold_results])
mean_train_ev_scaled = np.mean([fold["train_ev"] for fold in fold_results])
mean_test_r2_scaled = np.mean([fold["test_r2"] for fold in fold_results])
mean_test_mse_scaled = np.mean([fold["test_mse"] for fold in fold_results])
mean_test_ev_scaled = np.mean([fold["test_ev"] for fold in fold_results])

# Display the mean values
print("##### Mean Results Across All Folds #####")
print("Train R^2 (scaled):", mean_train_r2_scaled)
print("Train MSE (scaled):", mean_train_mse_scaled)
print("Train Exp. Variance (scaled):", mean_train_ev_scaled)
print("Test R^2 (scaled):", mean_test_r2_scaled)
print("Test MSE (scaled):", mean_test_mse_scaled)
print("Test Exp. Variance (scaled):", mean_test_ev_scaled)



################################# ENET CV FINAL Version ####################

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import ElasticNetCV
from sklearn.metrics import r2_score, mean_squared_error, explained_variance_score

X_main, X_val, y_main, y_val = train_test_split(X, y, test_size=0.2, random_state=42) # I used 0.2 validation for actuall control
# Split the data into train and validation sets
X_train, X_test, y_train, y_test = train_test_split(X_main, y_main, test_size=0.22, random_state=42) # I used 0.2 for test for actual contorl

y_train_scaled = y_train

pipeline = Pipeline([
    ('en', ElasticNetCV(l1_ratio=[0.1,0.2,0.4,0.5,0.6,0.7,0.8, 0.85,0.9,0.95,0.96,0.97,0.98,0.99,1],
                        n_alphas=100, max_iter=1000000, tol=0.00001, cv=5, n_jobs=-1, selection='cyclic', random_state=42)) # alpha was 100 and 50 sets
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


best_alpha = pipeline.named_steps['en'].alpha_
best_l1_ratio = pipeline.named_steps['en'].l1_ratio_
feature_coefficients = pipeline.named_steps['en'].coef_
intercept = pipeline.named_steps['en'].intercept_

print(f'Best alpha: {best_alpha}')
print(f'Best l1_ratio: {best_l1_ratio}')
print(f'Feature coefficients: {feature_coefficients}')
print(f'Intercept: {intercept}')

scores_r2 = cross_val_score(ElasticNet(alpha=best_alpha,l1_ratio=best_l1_ratio,max_iter=1000,tol=0.0001), X_val, y_val, cv=10, scoring='r2')
print("Validation Mean R^2:", np.round((scores_r2.mean())*100))
print("Standard Deviation:", np.round((scores_r2.std())*100))
#######
scores_ev = cross_val_score(ElasticNet(alpha=best_alpha,l1_ratio=best_l1_ratio,max_iter=1000,tol=0.0001), X_val, y_val, cv=10, scoring='explained_variance')
print("Validation Mean Explained Variance:", np.round((scores_ev.mean())*100))
print("Standard Deviation:", np.round((scores_ev.std())*100))

scores_r2 = cross_val_score(ElasticNet(alpha=best_alpha,l1_ratio=best_l1_ratio,max_iter=10000,tol=0.00001), X_val, y_val, cv=10, scoring='r2')
print("Validation Mean R^2:", (scores_r2.mean()))
print("Standard Deviation:", (scores_r2.std()))
#######
scores_ev = cross_val_score(ElasticNet(alpha=best_alpha,l1_ratio=best_l1_ratio,max_iter=10000,tol=0.00001), X_val, y_val, cv=10, scoring='explained_variance')
print("Validation Mean Explained Variance:", (scores_ev.mean()))
print("Standard Deviation:", (scores_ev.std()))

scores_r2 = cross_val_score(ElasticNet(alpha=best_alpha,l1_ratio=best_l1_ratio,max_iter=10000,tol=0.00001), X_val, y_val, cv=5, scoring='r2')
print("Validation Mean R^2 5 :", (scores_r2.mean()))
print("Standard Deviation:", (scores_r2.std()))
#######
scores_ev = cross_val_score(ElasticNet(alpha=best_alpha,l1_ratio=best_l1_ratio,max_iter=10000,tol=0.00001), X_val, y_val, cv=5, scoring='explained_variance')
print("Validation Mean Explained Variance 5 :", (scores_ev.mean()))
print("Standard Deviation:", (scores_ev.std()))


n= X.shape[0]
p= X.shape[1]
adjusted_r2 = 1-(1-scores_r2) * (n-1)/(n-p-1)
print(adjusted_r2.mean())
n_val =X_val.shape[0]
p_val =X_val.shape[1]
adjusted_r2_val = 1-(1-scores_r2.mean()) * (n_val-1)/(n_val-p_val-1)
print(adjusted_r2_val.mean())

y_val_pred = pipeline.predict(X_val)
val_r2 = r2_score(y_val, y_val_pred)
val_mse = mean_squared_error(y_val, y_val_pred)
val_ev = explained_variance_score(y_val, y_val_pred)

print("Validation R^2:", val_r2)
print("Validation MSE:", val_mse)
print("Validation Explained Variance:", val_ev)


'''
y_pred_test_scaled = pipeline.predict(X_test)

y_val_pred_series = pd.Series(y_val_pred)
y_val_pred_series = y_val_pred_series[:len(y_test)]

#y_test = y_test[:len(y_val_pred_series)]

threshold = 0.5
# Convert pandas series to list for consistency
y_val_pred_list = y_val_pred_series.tolist()
# Ensure that lengths are consistent
if len(y_val_pred_list) == len(y_test):
    y_pred_binary = [1 if value > threshold else 0 for value in y_val_pred_list]
    y_true_binary = [1 if value > threshold else 0 for value in y_test]
    auc_score = roc_auc_score(y_true_binary, y_pred_binary)
    print(auc_score)
else:
    print("Lengths are inconsistent!")
    
y_pred_test_series = pd.Series(y_pred_test_scaled)
threshold = 0.5
# Convert pandas series to list for consistency
y_test_pred_list = y_pred_test_scaled.tolist()
# Ensure that lengths are consistent
if len(y_test_pred_list) == len(y_test):
    y_pred_binary = [1 if value > threshold else 0 for value in y_test_pred_list]
    y_true_binary = [1 if value > threshold else 0 for value in y_test]
    auc_score = roc_auc_score(y_true_binary, y_pred_binary)
    print(auc_score)
else:
    print("Lengths are inconsistent!")
'''



feature_weights = pipeline.named_steps['en'].coef_
feature_weights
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

ax.set_title('Features Weight (Control Group)', fontsize=20)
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

plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Feature_weights_ENET_CV_control_plot.pdf')
feature_weights_df.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Feature_weights_ENET_CV_control.csv', index=False)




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

plt.title('Learning Curve for ElasticNetCV')
plt.xlabel('Number of Training Samples')
plt.ylabel('R2 Score')
plt.legend(loc='best')
plt.grid()
plt.show()
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Learning_Curve_ENET_CV_control_plot.pdf')


residuals = y_test - y_pred_test_scaled
plt.figure(figsize=(10,6))
plt.scatter(y_pred_test_scaled, residuals, alpha=0.5)
plt.title('Residual Plot')
plt.xlabel('Predicted Values')
plt.ylabel('Residuals')
plt.axhline(y=0, color='r', linestyle='--') # This draws the line y=0
plt.show()
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Residuals_ENET_CV_control_plot.pdf')




import statsmodels.api as sm
residuals_train = y_train - y_pred_train_scaled
residuals_test = y_test - y_pred_test_scaled

sm.qqplot(residuals_test, line='45')
plt.title("Q-Q plot for test residuals")
plt.show()
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/QQ_ENET_CV_control_plot.pdf')



import shap
# Initialize explainer
explainer = shap.Explainer(pipeline.named_steps['en'], X_train)
# Compute SHAP values for X_train
shap_values = explainer(X_train)
shap_values
print("Shape of SHAP values:", shap_values.shape)
print("Shape of X_train:", X_train.shape)
shap.summary_plot(shap_values, X_train)
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/SHAP_ENET_CV_Control.pdf')

import seaborn as sns
plt.figure(figsize=(10,8))
sns.swarmplot(data=shap_values, orient='h', size=2)
plt.title('Swarm Plot of SHAP Values per Feature')
plt.xlabel('SHAP Value')
plt.ylabel('Features')
plt.show()

type(shap_values)
shap_values
plt.figure(figsize=(10,8))
sns.violinplot(data=shap_values, orient='h')
plt.title('Violin Plot of SHAP Values per Feature')
plt.xlabel('SHAP Value')
plt.ylabel('Features')
plt.show()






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
#plt.title('Swarm Plot of SHAP Values per Feature')
plt.xlabel('SHAP Value')
plt.ylabel('Features')
plt.show()
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/SHAP_ENET_CV_Control_quanitification.pdf')




import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.svm import SVC

# Create a 2D non-linearly separable dataset: two moons
X, y = make_moons(n_samples=100, noise=0.15, random_state=42)

# Plotting function for decision boundaries
def plot_decision_boundary(classifier, X, y, title):
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    h = 0.02
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    Z = classifier.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    plt.contourf(xx, yy, Z, alpha=0.8)
    plt.scatter(X[:, 0], X[:, 1], c=y, edgecolors='k')
    plt.title(title)
    plt.show()

# SVM with a linear kernel
svm_linear = SVC(kernel='linear').fit(X, y)
plot_decision_boundary(svm_linear, X, y, title="Linear Kernel")

# SVM with an RBF kernel
svm_rbf = SVC(kernel='rbf').fit(X, y)
plot_decision_boundary(svm_rbf, X, y, title="RBF Kernel")



import numpy as np
import matplotlib.pyplot as plt
from sklearn import svm
from sklearn.datasets import make_moons, make_circles

# Generate two toy datasets
X1, y1 = make_moons(noise=0.1, random_state=1)
X2, y2 = make_circles(noise=0.1, factor=0.5, random_state=1)

# For simplicity, we'll just use the first dataset for this example
X, y = X1, y1

# Train an SVM with RBF kernel
clf = svm.SVC(kernel='rbf', C=1e3, gamma=0.1)
clf.fit(X, y)

# Create a grid to evaluate model
xx = np.linspace(X[:, 0].min(), X[:, 0].max(), 50)
yy = np.linspace(X[:, 1].min(), X[:, 1].max(), 50)
YY, XX = np.meshgrid(yy, xx)
xy = np.vstack([XX.ravel(), YY.ravel()]).T
Z = clf.decision_function(xy).reshape(XX.shape)

# Plotting
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(XX, YY, Z, rstride=1, cstride=1, alpha=0.8, cmap=plt.cm.RdBu_r)
ax.scatter(X[y==0][:, 0], X[y==0][:, 1], -1, c='b', marker='o', s=50)
ax.scatter(X[y==1][:, 0], X[y==1][:, 1], 1, c='r', marker='^', s=50)
ax.set_xlabel('X1')
ax.set_ylabel('X2')
ax.set_zlabel('Decision function value')
plt.show()



import numpy as np
import matplotlib.pyplot as plt
from sklearn import svm
from sklearn.datasets import make_moons, make_circles
# Generate two toy datasets
X1, y1 = make_moons(noise=0.1, random_state=1)
X2, y2 = make_circles(noise=0.1, factor=0.5, random_state=1)
# For simplicity, we'll just use the first dataset for this example
X, y = X1, y1
# Train an SVM with RBF kernel
clf = svm.SVC(kernel='rbf', C=1e3, gamma=0.0001)
clf.fit(X, y)
# Create a grid to evaluate model
xx = np.linspace(X[:, 0].min(), X[:, 0].max(), 50)
yy = np.linspace(X[:, 1].min(), X[:, 1].max(), 50)
YY, XX = np.meshgrid(yy, xx)
xy = np.vstack([XX.ravel(), YY.ravel()]).T
Z = clf.decision_function(xy).reshape(XX.shape)
# Plotting
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

# Plotting the decision boundary on the surface
ax.plot_surface(XX, YY, Z, rstride=1, cstride=1, alpha=0.8, cmap=plt.cm.RdBu_r)
ax.contourf(XX, YY, Z, levels=[-1, 0, 1], alpha=0.3, cmap=plt.cm.RdBu_r)

# Scatter plots for the two classes
ax.scatter(X[y==0][:, 0], X[y==0][:, 1], -1, c='b', marker='o', s=50)
ax.scatter(X[y==1][:, 0], X[y==1][:, 1], 1, c='r', marker='^', s=50)

ax.set_xlabel('X1')
ax.set_ylabel('X2')
ax.set_zlabel('Decision function value')

# Adjust Z limits
ax.set_zlim(-3, 3)

plt.show()
