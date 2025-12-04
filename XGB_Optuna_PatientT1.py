
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import ElasticNetCV
from sklearn.metrics import r2_score, mean_squared_error, explained_variance_score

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
from sklearn.experimental import enable_iterative_imputer
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import ElasticNet
from skopt import BayesSearchCV

data_group2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T1.txt',sep='\s+')
#data_group2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_patient_T1.txtt',sep='\s+')
feature_data_2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')
data2_ = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')
#data_group2.insert(0,"Condition",1)
onecolumn = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/one_column_patient1.csv', sep ='\s+')
data2 = pd.concat([onecolumn, feature_data_2], axis='columns')
data11 = pd.concat([data2,  data_group2], axis= 'columns')


constant = 0.0000009
data11_ = data11.fillna(constant)
dataas_s = (data11_.replace(0,constant))
dataas = np.log10(dataas_s)


scaler = StandardScaler()
data_T1_original = pd.DataFrame(scaler.fit_transform(dataas), columns = dataas.columns)

#dataas=np.sqrt(dataas_s)
from sklearn.preprocessing import PowerTransformer
scaler = PowerTransformer(method = 'yeo-johnson') #(method='yeo-johnson')
data_T1_original= pd.DataFrame(scaler.fit_transform(dataas), columns=dataas.columns)
#data_scaled_s= pd.DataFrame(scaler.fit_transform(dataas), columns=dataas.columns)

#data_T1_original = dataas

data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T2.txt',sep='\s+')
#data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_patient_T2.txtt',sep='\s+')
feature_data_3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T2_Metadata.txt',sep='\s+')
onecolumn_1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/one_column_patient2.csv', sep ='\s+')
#group4 = pd.concat([data_group3, feature_data_3], axis=0)
data3 = pd.concat([onecolumn_1, feature_data_3], axis='columns')
data3_1 = pd.concat([data3,  data_group3], axis= 'columns')
constant = 0.0000009
data31_ = data3_1.fillna(constant)
dataas_3s = (data31_.replace(0,constant))
dataas_3 = np.log10(dataas_3s)
scaler = StandardScaler()
data_T2_original = pd.DataFrame(scaler.fit_transform(dataas_3), columns = dataas_3.columns)

#dataas_3
#data_T1_original=pd.DataFrame(np.log10(data_T2_original[included]), columns=data_T2_original.columns)
#simulated_data_T1=pd.DataFrame(np.log10(simulated_data_T2[included]), columns=simulated_data_T2.columns)

#dataas_3 = np.sqrt(dataas_3s)
from sklearn.preprocessing import PowerTransformer
scaler = PowerTransformer(method = 'yeo-johnson') #(method='yeo-johnson')
data_T2_original = pd.DataFrame(scaler.fit_transform(dataas_3), columns=dataas_3.columns)

data_T2_original
data_T1_original
min_length = min(data_T1_original.shape[0], data_T2_original.shape[0])
data_T1_original_same = data_T1_original.iloc[:min_length, :]
data_T2_original_same = data_T2_original.iloc[:min_length, :]

data_Time_T1 = data_T1_original_same.sort_index(axis=1)
data_Time_T2 = data_T2_original_same.sort_index(axis=1)

from sklearn.cross_decomposition import CCA
#n_components = 2  # For instance, to extract two canonical variables
#cca = CCA(n_components=n_components, scale=False)
cca = CCA(n_components=min(data_Time_T1.shape[1],data_Time_T2.shape[1]))

n_components=min(data_Time_T1.shape[1],data_Time_T2.shape[1])

#data_Time_T1.shape[1]
cca.fit(data_Time_T1, data_Time_T2)

X_c, Y_c = cca.transform(data_Time_T1, data_Time_T2)

canonical_correlation = cca.score(data_Time_T1, data_Time_T2)
print(canonical_correlation)


x_weights = cca.x_weights_
y_weights = cca.y_weights_

variable_names_T1 = data_Time_T1.columns
variable_names_T2 = data_Time_T2.columns

#for i in range(n_components):
#    correlation = np.corrcoef(X_c[:, i], Y_c[:, i])[0, 1]
#    print(f"Canonical correlation for pair {i+1}: {correlation}")

x_weights

for i in range(n_components):
    # For data_Time_T1
    print(f"\nComponent {i+1} for data_Time_T1:")
    for j, weight in enumerate(x_weights[:, i]):
        print(f"{variable_names_T1[j]}: {weight}")

    # For data_Time_T2
    print(f"\nComponent {i+1} for data_Time_T2:")
    for j, weight in enumerate(y_weights[:, i]):
        print(f"{variable_names_T2[j]}: {weight}")
data_Time_T1.mean(axis=0)
len(np.dot(data_Time_T1.mean(axis=0), cca.x_weights_))
len(cca.x_weights_)
cca.x_weights_
data_Time_T1.columns
y_weights
data_Time_T2.mean(axis=0)
data_Time_T1.mean(axis=0)
data_Time_T2_weights = 0
data_Time_T2_weights = np.dot(data_Time_T2.mean(axis=0),cca.y_weights_)
data_Time_T2_weights
data_Time_T2.columns
######## Shiftig the mean of data ###########

import numpy as np
# The mean vector can be the mean of dataset_at_TimeT2 adjusted by the canonical weights
adjusted_mean = data_Time_T2.mean(axis=0) + np.dot(data_Time_T1.mean(axis=0), cca.x_weights_)
# Covariance matrix of dataset_at_TimeT2
covariance_matrix = np.cov(data_Time_T2, rowvar=False)
# Simulate data
simulated_Time_2 = np.random.multivariate_normal(adjusted_mean, covariance_matrix, size=dataset_at_TimeT2.shape[0])







import matplotlib.pyplot as plt

# Names of the entities
names = ['Akkermansia', 'Alistipes', 'Anaerostipes', 'BMI', 'Bacteroides',
         'Barnesiella', 'Bifidobacterium', 'Blautia', 'Collinsella', 'Dialister',
         'EDE-Q', 'Erysipelatoclostridium', 'Eubacterium', 'Faecalibacterium',
         'GABA', 'Lachnoclostridium', 'Oscillibacter', 'Parabacteroides',
         'Prevotella', 'Ruminiclostridium', 'Ruminococcus', 'acetate',
         'butyrate', 'dopamine', 'hydroxytryptophan', 'kynurenine', 'propionate',
         'serotonin', 'tyramine']

# Corresponding values for bubble sizes
values = [-0.01328639, 0.00977079, -0.01444038, -0.01491123, 0.02362188,
          0.05851433, 0.01749763, -0.01126022, 0.04002896, -0.0334319,
          -0.01475114, -0.04487472, -0.0168226, -0.05157554, 0.04783169,
          0.06633909, -0.08521035, 0.04700283, -0.06795669, 0.11003636,
          -0.00817754, 0.12952385, -0.07057991, 0.05303215, -0.05445508,
          -0.00606076, 0.16868405, -0.05132919, -0.18955851]

# Create a scatter plot
fig, ax = plt.subplots()
# Assuming the x-axis will be the index of the array
# And the size of the bubble is proportional to the values (scaled up for better visualization)
x_values = range(len(names))
bubble_sizes = [abs(value) * 1000 for value in values]  # Scale and make sure size is positive
# Create the bubble plot
scatter = ax.scatter(x_values, [1] * len(names), s=bubble_sizes, alpha=0.5)
# Add labels to the x-axis with a 45 degree angle for better readability
plt.xticks(x_values, names, rotation=45, ha='right')
# Add grid, title, and x/y labels if needed
ax.grid(True)
plt.title('Bubble Plot of Entities')
plt.xlabel('Entities')
plt.ylabel('Value')
# Show plot with tight layout
plt.tight_layout()
plt.show()



###############
import matplotlib.pyplot as plt

# Data to plot
labels = ['Category A', 'Category B', 'Category C', 'Category D']
sizes = [30, 30, 20, 20]  # The values that you want to plot
colors = ['#ff9999','#66b3ff','#99ff99','#ffcc99']  # Colors for each section

# Plot
plt.figure(figsize=(8, 8))
plt.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)

# Draw a circle at the center of pie to make it look like a donut
centre_circle = plt.Circle((0,0),0.70,fc='white')
fig = plt.gcf()
fig.gca().add_artist(centre_circle)

plt.axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle.
plt.title('Distribution of Categories in a Donut Chart')
plt.show()




##############

df_t2_head = data_T2_original.head()
df_t1_head = data_T1_original.head()


df_t2_head = data_T2_original_same
df_t1_head = data_T1_original_same

from scipy.stats import spearmanr
from scipy.stats import pearsonr
import numpy as np
# Assuming 'df_t1' and 'df_t2' are your dataframes for Time T1 and Time T2, respectively
correlation_vals = {}
p_values = []
df_t1 = df_t1_head.sort_index(axis=1)
df_t2 = df_t2_head.sort_index(axis=1)
# Calculate Spearman correlation for each pair of corresponding columns
for column in df_t1.columns:
    if column in df_t2.columns:
        #corr, p_val = spearmanr(df_t1[column], df_t2[column])
        corr, p_val = pearsonr(df_t1[column], df_t2[column])
        correlation_vals[column] = corr
        p_values.append(p_val)
# Apply Benjamini-Hochberg FDR correction
p_values = np.array(p_values)
p_order = np.argsort(p_values)
p_ranks = np.argsort(p_order) + 1
alpha = 0.05  # Adjust alpha value if needed
m = len(p_values)  # Total number of hypotheses tested
# Compute the FDR threshold for each hypothesis
fdr_threshold = (p_ranks / m) * alpha
# Calculate adjusted p-values (also known as q-values in some contexts)
adjusted_p_values = p_values[p_order] * m / p_ranks
adjusted_p_values[adjusted_p_values > 1] = 1  # Adjusted p-values must be <= 1
# Reorder the adjusted p-values to the original order of tests
adjusted_p_values = adjusted_p_values[np.argsort(p_order)]
# Determine which p-values are significant based on the FDR threshold
is_significant = adjusted_p_values <= alpha
# Combine the results
significant_results = {column: {'correlation': correlation_vals[column], 'p_value': p_values[idx], 'adjusted_p_value': adjusted_p_values[idx]}
                       for idx, column in enumerate(df_t1.columns)
                       if is_significant[idx]}
print(significant_results)
# 'significant_results' now holds the significant correlations, original p-values, and adjusted p-values after FDR






from scipy.stats import spearmanr
from scipy.stats import pearsonr
import numpy as np
df_t1 = df_t1_head.sort_index(axis=1)
df_t2 = df_t2_head.sort_index(axis=1)
# Let's assume 'df_t1' and 'df_t2' are your dataframes for Time T1 and Time T2, respectively
correlation_vals = {}
p_values = {}

# Calculate Spearman correlation for each pair of features
for column_t1 in df_t1.columns:
    for column_t2 in df_t2.columns:
        #corr, p_val = spearmanr(df_t1[column_t1], df_t2[column_t2])
        corr, p_val = pearsonr(df_t1[column_t1], df_t2[column_t2])
        correlation_vals[(column_t1, column_t2)] = corr
        p_values[(column_t1, column_t2)] = p_val

# Convert p-values to a numpy array for further calculations
p_values_array = np.array(list(p_values.values()))

# Perform the Benjamini-Hochberg FDR correction
p_order = np.argsort(p_values_array)
p_ranks = np.argsort(p_order) + 1
alpha = 0.05  # Adjust alpha value if needed
m = len(p_values_array)  # Total number of hypotheses tested
fdr_threshold = (p_ranks / m) * alpha
adjusted_p_values = p_values_array[p_order] * m / p_ranks
adjusted_p_values[adjusted_p_values > 1] = 1  # Adjusted p-values must be <= 1
adjusted_p_values = adjusted_p_values[np.argsort(p_order)]  # Reorder to the original order

# Determine which p-values are significant based on the FDR threshold
is_significant = adjusted_p_values <= alpha
# Combine the results
significant_results = {}
for (column_t1, column_t2), p_val in zip(p_values.keys(), adjusted_p_values):
    if p_val <= alpha:  # If the result is significant after correction
        significant_results[(column_t1, column_t2)] = {
            'correlation': correlation_vals[(column_t1, column_t2)],
            'p_value': p_values[(column_t1, column_t2)],
            'adjusted_p_value': p_val
        }
# Output the significant results and their adjusted p-values
print(significant_results)



import pandas as pd
from scipy.stats import pearsonr
# Assuming df_t1 and df_t2 are your dataframes for Time T1 and Time T2 respectively.
# Ensure that both df_t1 and df_t2 have the same columns order if they are not sorted yet
df_t1 = df_t1_head.sort_index(axis=1)
df_t2 = df_t2_head.sort_index(axis=1)
covariance_df_t2 = df_t2_head.cov()
covariance_df_t2
# Check for common columns in both dataframes and sort them
common_columns = sorted(list(set(df_t1.columns).intersection(df_t2.columns)))
# Initialize a dictionary to store autocorrelation results
autocorrelations = {}
# Calculate the autocorrelation for each common feature
for feature in common_columns:
    # Make sure you deal with NaN values appropriately here. You might need to handle them,
    # e.g., by dropping them or imputing values, depending on your dataset and requirements.
    correlation, _ = pearsonr(df_t1[feature].dropna(), df_t2[feature].dropna())
    autocorrelations[feature] = correlation
# autocorrelations now contains the autocorrelation coefficients for all common features
print(autocorrelations)


# Check for common columns in both dataframes and sort them
common_columns = sorted(list(set(df_t1.columns).intersection(df_t2.columns)))
# Initialize a dictionary to store autocorrelation results
spearman_autocorrelations = {}
# Calculate the Spearman autocorrelation for each common feature
for feature in common_columns:
    # Make sure you deal with NaN values appropriately here. You might need to handle them,
    # e.g., by dropping them or imputing values, depending on your dataset and requirements.
    correlation, _ = spearmanr(df_t1[feature].dropna(), df_t2[feature].dropna())
    spearman_autocorrelations[feature] = correlation
# spearman_autocorrelations now contains the Spearman autocorrelation coefficients for all common features
print(spearman_autocorrelations)

#data_T2_original = dataas_3
data_T2_original = data_T2_original.reindex(columns=data_T1_original.columns)

import pandas as pd
from scipy.stats import spearmanr
import numpy as np
min_length = min(data_T1_original.shape[0], data_T2_original.shape[0])
data_T1_original = data_T1_original.iloc[:min_length, :]
data_T2_original = data_T2_original.iloc[:min_length, :]

# Function to convert a correlation matrix to a covariance matrix
def correlation_to_covariance(correlation_matrix, data):
    std_devs = data.std(axis=0).values
    cov_matrix = np.zeros(correlation_matrix.shape)
    for i in range(correlation_matrix.shape[0]):
        for j in range(correlation_matrix.shape[1]):
            print("std[i]", std_devs[i],'\n')
            print('std[j]', std_devs[j])
            cov_matrix[i, j] = correlation_matrix[i, j] * std_devs[i] * std_devs[j]
    return cov_matrix
# Assuming data_T1_original and data_T2_original are your datasets with 50 samples and 29 features, and they are pandas DataFrames
num_features = data_T1_original.shape[1]
feature_names = data_T1_original.columns  # Preserving feature names
# Create an empty list to store the autocorrelations for each feature
autocorrelations = []
# Loop through each feature to calculate Spearman rank autocorrelation
for i in range(num_features):
    data_T1_feature = data_T1_original.iloc[:, i]
    data_T2_feature = data_T2_original.iloc[:, i]
    autocorrelation = spearmanr(data_T1_feature, data_T2_feature).correlation
    autocorrelations.append(autocorrelation)
# Calculate means
mean_T1 = data_T1_original.mean(axis=0).values
mean_T2 = data_T2_original.mean(axis=0).values
# Calculate the covariance matrices from the Spearman correlation matrices
spearman_corr_matrix_T1, _ = spearmanr(data_T1_original)
spearman_corr_matrix_T2, _ = spearmanr(data_T2_original)

cov_from_spearman_T1 = correlation_to_covariance(spearman_corr_matrix_T1, data_T1_original)
cov_from_spearman_T2 = correlation_to_covariance(spearman_corr_matrix_T2, data_T2_original)
# Using the autocorrelations to modify the entire covariance matrix for T2
#for i in range(num_features):
#    for j in range(num_features):
#        cov_from_spearman_T2[i, j] = cov_from_spearman_T2[i, j] * (1 + autocorrelations[i])
for i in range(num_features):
    cov_from_spearman_T2[i, i] = cov_from_spearman_T2[i, i] * (1 + autocorrelations[i])
# Generate simulated data using multivariate Gaussian distribution
#simulated_data_T1_array = np.random.multivariate_normal(mean_T1, cov_from_spearman_T1, size=data_T1_original.shape[0])
#simulated_data_T2_array = np.random.multivariate_normal(mean_T2, cov_from_spearman_T2, size=data_T2_original.shape[0])

np.random.seed(42)
simulated_data_T1_array = np.random.multivariate_normal(mean_T1, cov_from_spearman_T1, size=5000)
simulated_data_T2_array = np.random.multivariate_normal(mean_T2, cov_from_spearman_T2, size=5000)

# Convert back to pandas DataFrame to preserve feature names
simulated_data_T1 = pd.DataFrame(simulated_data_T1_array, columns=feature_names)
simulated_data_T2 = pd.DataFrame(simulated_data_T2_array, columns=feature_names)

simulated_data_T2_original = pd.DataFrame(scaler.inverse_transform(simulated_data_T2),columns=simulated_data_T2.columns)

simulated_data_T1.to_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Simulated_data_Patient_T1.csv", index=False)

simulated_data_T2.to_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Simulated_data_Patient_T2.csv", index=False)
simulated_data_T2_original.to_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Simulated_data_Patient_T2_original.csv", index=False)



simulated_data_T2


data_T2_original.shape[0]
feature_names
data_T2_original
included= ['BMI', 'butyrate', 'propionate', 'acetate', 'serotonin','dopamine', 'kynurenine', 'hydroxytryptophan', 'GABA', 'tyramine']
'''
included=['Akkermansia', 'Alistipes', 'Anaerostipes', 'Bacteroides',
       'Barnesiella', 'Bifidobacterium', 'Blautia', 'Collinsella', 'Dialister',
       'Erysipelatoclostridium', 'Eubacterium', 'Faecalibacterium',
       'Lachnoclostridium', 'Oscillibacter', 'Parabacteroides', 'Prevotella',
       'Ruminiclostridium', 'Ruminococcus']
'''
#included = ['Eubacterium', 'Faecalibacterium','Lachnoclostridium', 'Oscillibacter', 'Parabacteroides', 'Prevotella','Ruminiclostridium', 'Ruminococcus']

#included=['Akkermansia', 'Alistipes', 'Anaerostipes', 'Bacteroides', 'Barnesiella', 'Bifidobacterium', 'Blautia', 'Collinsella', 'Dialister', 'Erysipelatoclostridium']
#, 'Eubacterium', 'Faecalibacterium',
#       'Lachnoclostridium', 'Oscillibacter', 'Parabacteroides', 'Prevotella',
#       'Ruminiclostridium', 'Ruminococcus']

#data_T1_original=data_T1_original[included]
#simulated_data_T1=simulated_data_T1[included]

data_T1_original=data_T2_original[included]
simulated_data_T1=simulated_data_T2[included]


import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import shapiro, ttest_ind, wilcoxon
from statsmodels.stats.multitest import multipletests
def is_normal(data):
    _, p_value = shapiro(data)
    return p_value > 0.05
real_data = data_T1_original[included]
simulated_data = simulated_data_T1[included]
log10_p_values_without_adjusting = []
for column in real_data.columns:
    real_column_data = real_data[column]
    simulated_column_data = simulated_data[column]
    if is_normal(real_column_data) and is_normal(simulated_column_data):
        statistic, p_value = ttest_ind(real_column_data, simulated_column_data, alternative='two-sided')
        print("data is normal")
    else:
        statistic, p_value = wilcoxon(real_column_data, simulated_column_data, alternative='two-sided')
        print("data is not normal")
    log10_p_values_without_adjusting.append(p_value)
# Adjust p-values for multiple comparisons using Benjamini-Hochberg
log10_p_values_without_adjusting
adjusted_p_values = multipletests(log10_p_values_without_adjusting, method='fdr_bh', maxiter=100000)[1]
plt.figure(figsize=(25, 10))
for i, (column, adj_p_value) in enumerate(zip(data_T1_original.columns, adjusted_p_values), 1):
    plt.subplot(2, len(data_T1_original.columns) // 2, i)
    sns.boxplot(data=[data_T1_original[column], simulated_data_T1[column]])
    y_max = max(max(data_T1_original[column]), max(simulated_data_T1[column]))
    # Determine the label based on the p-value and the normality of the data
    if is_normal(data_T1_original[column]) and is_normal(simulated_data_T1[column]):
        test_type = "*"
    else:
        test_type = "†"
    label_color = 'red' if adj_p_value < 0.05 else 'blue'
    label = f'p = {adj_p_value:.1e} ({test_type})' if adj_p_value < 1e-4 else f'p = {adj_p_value:.4f} ({test_type})'
    # Plot and label the significance line
    plt.plot([0, 0], [y_max + (1*1.5), y_max + (1*1.5)], c='k')# lw = 1.2 can be added to
    #plt.plot([0, 1], c='k')
    plt.text(0.5, y_max+(1/2), label, ha='center', va='bottom', color=label_color, fontsize=14)
    plt.title(column, fontsize = 18)  # Original column title
    plt.xticks([0, 1], ['Real', 'Simulated'], fontsize=13)
    plt.ylabel('log10 Intensity/Prevelance', fontsize=13)
    #plt.xlabel([0, 1], ['Real', 'Simulated'], fontsize=15)
plt.tight_layout()
plt.show()
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Comparison_Real_data_Patient_T2_Metabolome.pdf')

#selected_features= pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Patient_T1_MI_kfold.txt', sep ='\s+')
#selected_predictors = pd.concat([data11[selected_features.iloc[:,0]], data11['BMI']], axis='columns')
'''
constant = 0.0000009
data11_ = data11.fillna(constant)
dataas = (data11_.replace(0,constant))
from sklearn.preprocessing import PowerTransformer
scaler = PowerTransformer(method='yeo-johnson')
data_scaled= pd.DataFrame(scaler.fit_transform(dataas), columns=dataas.columns)
'''

#from sklearn.impute import IterativeImputer
#constant = 0.0000009
#imputer = IterativeImputer(random_state=0)
#data11_imputed = imputer.fit_transform(data11)
#data11_ = pd.DataFrame(data11_imputed, columns=data11.columns)
#dataas = (data11_.replace(0,constant))
#dataas_1 = np.log1p(dataas)
#dataas_1

constant = 0.0000009
data11_ = data11.fillna(constant)
dataas = (data11_.replace(0,constant))
data_scaled = np.log1p(dataas)

data_scaled

#from sklearn.preprocessing import StandardScaler
#scaler = StandardScaler()
#data_scaled = pd.DataFrame(scaler.fit_transform(dataas),columns=dataas.columns)
#data_scaled = pd.DataFrame(scaler.fit_transform(data_s),columns=data_s.columns)
#data_s = pd.DataFrame(scaler.fit_transform(dataas),columns=dataas.columns)


#from sklearn.preprocessing import PowerTransformer
#scaler = PowerTransformer(method = 'yeo-johnson') #(method='yeo-johnson')
#data_scaled= pd.DataFrame(scaler.fit_transform(dataas), columns=dataas.columns)
#data_scaled_s= pd.DataFrame(scaler.fit_transform(dataas), columns=dataas.columns)

#from sklearn.preprocessing import MaxAbsScaler # first StandardScaler then this
#transformer = MaxAbsScaler()
#data_scaled = pd.DataFrame(transformer.fit_transform(data_scaled_s), columns=data_scaled_s.columns)

#from sklearn.preprocessing import QuantileTransformer
#transformer = QuantileTransformer(output_distribution='normal', random_state=42,n_quantiles=50)
#data_scaled = pd.DataFrame(transformer.fit_transform(data_scaled_s), columns=data_scaled_s.columns)
#data_scaled = pd.DataFrame(transformer.fit_transform(data11_), columns=data11_.columns)

mean_vector = np.mean(data_scaled, axis=0)
covariance_matrix = np.cov(data_scaled, rowvar=False)
num_samples = 5000
np.random.seed(42)
multivariate_samples = np.random.multivariate_normal(mean_vector, covariance_matrix, num_samples)
samples_df = pd.DataFrame(multivariate_samples, columns=data_scaled.columns)
list_of_features = samples_df.columns

samples_df
included= ['EDE-Q', 'BMI', 'butyrate', 'propionate', 'acetate', 'serotonin']
samples_df=samples_df[included]
samples_df

data_scaled=data_scaled[included]
import seaborn as sns
import matplotlib.pyplot as plt
var_df1 = data_scaled.var().reset_index()
var_df1.columns = ['Feature', 'Variance']
var_df1['Dataset'] = 'Real'

var_df2 = samples_df.var().reset_index()
var_df2.columns = ['Feature', 'Variance']
var_df2['Dataset'] = 'Simulated'

var_df2

# Combine the datasets
combined_var = pd.concat([var_df1, var_df2])

plt.figure(figsize=(15, 10))
for i, column in enumerate(data_scaled.columns, 1):
    plt.subplot(2, len(data_scaled.columns) // 2, i)
    sns.boxplot(data=[data_scaled[column], samples_df[column]])
    plt.title(column)
    plt.xticks([0, 1], ['Real', 'Simulated'])
plt.tight_layout()
plt.show()


plt.figure(figsize=(12, 6))
sns.swarmplot(data=combined_var, x='Feature', y='Variance', hue='Dataset')
plt.title('Comparison of Variances between real and simulated')
plt.tight_layout()
plt.show()


samples_df

len(list_of_features)
X = samples_df.drop(['BMI'], axis= 1)
y = samples_df['BMI']

X_main, X_val, y_main, y_val = train_test_split(X, y, test_size=0.2, random_state=42) # it was 0.15
# Split the data into train and validation sets
X_train, X_test, y_train, y_test = train_test_split(X_main, y_main, test_size=0.2, random_state=42) # it was 0.1
y_train_scaled = y_train


import pandas as pd
from sklearn.model_selection import train_test_split
data_patient_T1= pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Simulated_data_Patient_T1.csv')

from sklearn.preprocessing import PowerTransformer
scaler = PowerTransformer(method = 'yeo-johnson') #(method='yeo-johnson')
data_scaled= pd.DataFrame(scaler.fit_transform(data_patient_T1), columns=data_patient_T1.columns)

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler() # PowerTransformer(method = 'yeo-johnson') #(method='yeo-johnson')
data_scaled= pd.DataFrame(scaler.fit_transform(data_patient_T1), columns=data_patient_T1.columns)

X = data_scaled.drop(['BMI'], axis= 1)
y = data_scaled['BMI']

X_main, X_val, y_main, y_val = train_test_split(X, y, test_size=0.2, random_state=42) # it was 0.15
# Split the data into train and validation sets
X_train, X_test, y_train, y_test = train_test_split(X_main, y_main, test_size=0.2, random_state=42) # it was 0.1
y_train_scaled = y_train

import optuna
import numpy as np
import xgboost as xgb
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_squared_error, r2_score, explained_variance_score
np.random.seed(0)
optuna.logging.set_verbosity(optuna.logging.WARNING)
def objective(trial):
    params = {
        'eta': trial.suggest_float('eta', 0.01, 0.3,log=True),
        'max_depth': trial.suggest_int('max_depth', 7, 15),
        'min_child_weight': trial.suggest_int('min_child_weight', 4, 15),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'lambda': trial.suggest_float('lambda', 1e-2, 5.0,log=True),
        'alpha': trial.suggest_float('alpha', 1e-2, 5.0,log=True),
        'gamma': trial.suggest_float('gamma', 1e-2, 5.0,log=True),
        'grow_policy': trial.suggest_categorical('grow_policy', ['lossguide'])
    }
    xgboost_regressor = xgb.XGBRegressor(
        **params,
        random_state=0  # Setting random state for reproducibility
    )
    pipeline = Pipeline([
        ('xgb', xgboost_regressor)
    ])
    #mse_train = -cross_val_score(pipeline, X_train, y_train, cv=5, scoring='neg_mean_squared_error').mean()
    mse_train = cross_val_score(pipeline, X_train, y_train, cv=10, scoring='r2').mean()
    pipeline.fit(X_train, y_train)
    y_pred_test = pipeline.predict(X_test)
    mse_test = mean_squared_error(y_test, y_pred_test)

    r2 = r2_score(y_test, y_pred_test)
    ev = explained_variance_score(y_test, y_pred_test)

    # Store the additional metrics using trial's set_user_attr function
    trial.set_user_attr("MSE on Test Set", mse_test)
    trial.set_user_attr("R^2", r2)
    trial.set_user_attr("Explained Variance", ev)
    return mse_train  # Optimize based on training MSE

N_TRIALS = 10
# Create a study object and specify the direction is 'minimize but I am maximizing R2'.
#study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=0))
study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=0))
study.optimize(objective, n_trials=N_TRIALS)
# Results
best_params = study.best_params
best_mse_train = study.best_value

print(f"Best Parameters: {best_params}")
print(f"Best MSE on Training Set: {best_mse_train}")

best_trial = study.best_trial
print(f"MSE on Test Set of best trial: {best_trial.user_attrs['MSE on Test Set']}")
print(f"R^2 of best trial: {best_trial.user_attrs['R^2']}")
print(f"Explained Variance of best trial: {best_trial.user_attrs['Explained Variance']}")


from xgboost import XGBRegressor
from sklearn.model_selection import  cross_val_score
scores_r2 = cross_val_score(XGBRegressor(alpha=best_alpha,l1_ratio=best_l1_ratio,max_iter=best_max_iter,tol=best_tol), X_val, y_val, cv=5, scoring='r2')
print("Validation Mean R^2:", (scores_r2.mean()))
print("Standard Deviation:", (scores_r2.std()))
#######
scores_ev = cross_val_score(XGBRegressor(alpha=best_alpha,l1_ratio=best_l1_ratio,max_iter=best_max_iter,tol=best_tol), X_val, y_val, cv=5, scoring='explained_variance')
print("Validation Mean Explained Variance:", (scores_ev.mean()))
print("Standard Deviation:", (scores_ev.std()))

best_params = {
    'eta': 0.05859140616761604,
    'max_depth': 8,
    'min_child_weight': 15,
    'subsample': 0.5097218704145029,
    'colsample_bytree': 0.8084809136840307,
    'lambda': 0.015777170059064788,
    'alpha': 0.5747448939220193,
    'gamma': 0.04501151462185731,
    'grow_policy': 'lossguide'
}

regressor = XGBRegressor(
    learning_rate=best_params['eta'],
    max_depth=best_params['max_depth'],
    min_child_weight=best_params['min_child_weight'],
    subsample=best_params['subsample'],
    colsample_bytree=best_params['colsample_bytree'],
    reg_lambda=best_params['lambda'],
    reg_alpha=best_params['alpha'],
    gamma=best_params['gamma'],
    grow_policy=best_params['grow_policy']
)
scores_r2 = cross_val_score(regressor, X_val, y_val, cv=10, scoring='r2')
print("Validation Mean R^2:", scores_r2.mean())
print("Standard Deviation:", scores_r2.std())

scores_r2 = cross_val_score(regressor, X_val, y_val, cv=10, scoring='explained_variance')
print("Validation Mean R^2:", scores_r2.mean())
print("Standard Deviation:", scores_r2.std())
