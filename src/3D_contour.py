
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor, VotingRegressor, BaggingRegressor
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import pandas as pd
from sklearn.model_selection import cross_val_score, KFold
from sklearn.model_selection import train_test_split, KFold, cross_val_score, cross_val_predict, cross_validate, learning_curve
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score, roc_curve, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
import seaborn as sns
import os
import  skopt
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_squared_log_error, r2_score, explained_variance_score
from xgboost import XGBRegressor
import xgboost as xgb
from yellowbrick.regressor import cooks_distance, CooksDistance

########################################################################################
########################################################################################

output_directory = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training'
data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')
#data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_control.txt',sep='\s+')
feature_data_1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
group1 = pd.concat([data_group1, feature_data_1])

data_group2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T1.txt',sep='\s+')
#data_group2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_patient_T1.txtt',sep='\s+')
feature_data_2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')
#data_group2.insert(0,"Condition",1)
group2 = pd.concat([data_group2, feature_data_2])

data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T2.txt',sep='\s+')
#data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_patient_T2.txtt',sep='\s+')
feature_data_3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T2_Metadata.txt',sep='\s+')
group3 = pd.concat([data_group3, feature_data_3])


#data1 = pd.concat([group1,group2])
constant = 1e-10
data1= group1.fillna(constant)
data2= group2.fillna(constant)
#data = data1.fillna(constant)
data3 = group3.fillna(constant)

#data1.head()


'''
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.manifold import MDS, TSNE
from sklearn.preprocessing import StandardScaler

# Extract the feature columns for both datasets
X1 = data1.drop(columns=['BMI'])  # Assuming 'SampleID' is not a feature
X2 = data2.drop(columns=['BMI'])  # Assuming 'SampleID' is not a feature

# Combine both datasets vertically and create labels for each data point
X_combined = pd.concat([X1, X2], axis=0)
labels = ['Dataset 1'] * len(X1) + ['Dataset 2'] * len(X2)

# Standardize the combined data
scaler = StandardScaler()
X_combined_standardized = scaler.fit_transform(X_combined)

# Apply Multidimensional Scaling (MDS)
mds = MDS(n_components=2, dissimilarity="euclidean", random_state=42)
mds_result = mds.fit_transform(X_combined_standardized)

# Apply t-Distributed Stochastic Neighbor Embedding (t-SNE)
tsne = TSNE(n_components=2, perplexity=30, random_state=42)
tsne_result = tsne.fit_transform(X_combined_standardized)

# Create subplots for MDS and t-SNE
plt.figure(figsize=(12, 5))

# MDS Plot
plt.subplot(1, 2, 1)
for label in np.unique(labels):
    mask = labels == label
    plt.scatter(mds_result[mask, 0], mds_result[mask, 1], label=label)
plt.title('MDS Plot (Combined Datasets)')
plt.legend()

# t-SNE Plot
plt.subplot(1, 2, 2)
for label in np.unique(labels):
    mask = labels == label
    plt.scatter(tsne_result[mask, 0], tsne_result[mask, 1], label=label)
plt.title('t-SNE Plot (Combined Datasets)')
plt.legend()

plt.tight_layout()
plt.show()
'''


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.manifold import MDS, TSNE
from sklearn.preprocessing import StandardScaler

# Extract the feature columns for both datasets
X1 = data1.drop(columns=['BMI'])  # Assuming 'SampleID' is not a feature
X2 = data2.drop(columns=['BMI'])  # Assuming 'SampleID' is not a feature

# Combine both datasets vertically and create labels for each data point
X_combined = pd.concat([X1, X2], axis=0)
labels = ['Dataset 1'] * len(X1) + ['Dataset 2'] * len(X2)
print(labels)
# Standardize the combined data
scaler = StandardScaler()
X_combined_standardized = scaler.fit_transform(X_combined)

# Apply Multidimensional Scaling (MDS)
mds = MDS(n_components=2, dissimilarity="euclidean", random_state=42, normalized_stress='auto')
mds_result = mds.fit_transform(X_combined_standardized)
mds_result
# Assuming mds_result contains your MDS results
x_min = mds_result[:, 0].min() - 1  # Adjust the -1 for padding as needed
x_max = mds_result[:, 0].max() + 1  # Adjust the +1 for padding as needed
y_min = mds_result[:, 1].min() - 1  # Adjust the -1 for padding as needed
y_max = mds_result[:, 1].max() + 1  # Adjust the +1 for padding as needed

# Set the x-axis and y-axis limits
plt.xlim(x_min, x_max)
plt.ylim(y_min, y_max)


# Apply t-Distributed Stochastic Neighbor Embedding (t-SNE)
tsne = TSNE(n_components=2, perplexity=30, random_state=42)
tsne_result = tsne.fit_transform(X_combined_standardized)
tsne_result

# Create subplots for MDS and t-SNE
plt.figure(figsize=(12, 5))

# MDS Plot
plt.subplot(1, 2, 1)
for label in np.unique(labels):
    mask = labels == label
    plt.scatter(mds_result[mask, 0], mds_result[mask, 1], label=label, alpha=0.7, s=20)  # Adjust alpha for transparency
plt.title('MDS Plot (Combined Datasets)')
plt.legend()
plt.show()
# t-SNE Plot
plt.subplot(1, 2, 2)
for label in np.unique(labels):
    mask = labels == label
    plt.scatter(tsne_result[mask, 0], tsne_result[mask, 1], label=label, alpha=0.9, s=20)  # Adjust alpha for transparency
plt.title('t-SNE Plot (Combined Datasets)')
plt.legend()

plt.tight_layout()
plt.show()



import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.manifold import MDS, TSNE
from sklearn.preprocessing import StandardScaler

data1.head()
data2.head()
# Extract the feature columns for both datasets
X1 = data1.drop(columns=['BMI'])  # Assuming 'SampleID' is not a feature
X2 = data2.drop(columns=['BMI'])  # Assuming 'SampleID' is not a feature

# Combine both datasets vertically and create labels for each data point
X_combined = pd.concat([X1, X2], axis=0)
labels = ['Dataset 1'] * len(X1) + ['Dataset 2'] * len(X2)

# Standardize the combined data
scaler = StandardScaler()
X_combined_standardized = scaler.fit_transform(X_combined)

# Apply Multidimensional Scaling (MDS)
mds = MDS(n_components=2, dissimilarity="euclidean", random_state=42, normalized_stress='auto')
mds_result = mds.fit_transform(X_combined_standardized)

# Apply t-Distributed Stochastic Neighbor Embedding (t-SNE)
tsne = TSNE(n_components=2, perplexity=30, random_state=42)
tsne_result = tsne.fit_transform(X_combined_standardized)

# Set the x-axis and y-axis limits for both subplots
x_min, x_max = mds_result[:, 0].min() - 1, mds_result[:, 0].max() + 1
y_min, y_max = mds_result[:, 1].min() - 1, mds_result[:, 1].max() + 1

# Create subplots for MDS and t-SNE
plt.figure(figsize=(12, 5))

mds_result
#print(label)
label_data ={}
# MDS Plot
plt.subplot(1, 2, 1)
for label in np.unique(labels):
    #print(label)
    mask = labels == label
    label_data[label] = {
        'mask': mask,
        'mds_result': mds_result[mask]
    }
    plt.scatter(mds_result[mask, 0], mds_result[mask, 1], label=label, alpha=0.9, s= 20)  # Adjust alpha for transparency
plt.title('MDS Plot (Combined Datasets)')
plt.xlim(x_min, x_max)
plt.ylim(y_min, y_max)
plt.legend()

print(mds_result[mask, 1])
# t-SNE Plot
plt.subplot(1, 2, 2)
for label in np.unique(labels):
    mask = labels == label
    plt.scatter(tsne_result[mask, 0], tsne_result[mask, 1], label=label, alpha=0.9, s=20)  # Adjust alpha for transparency
plt.title('t-SNE Plot (Combined Datasets)')
plt.xlim(x_min, x_max)
plt.ylim(y_min, y_max)
plt.legend()

plt.tight_layout()
plt.show()

################

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import MDS, TSNE
from sklearn.preprocessing import StandardScaler, RobustScaler

output_directory = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training'
data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')
#data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_control.txt',sep='\s+')
feature_data_1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
group1 = pd.concat([data_group1, feature_data_1])

data_group2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T1.txt',sep='\s+')
#data_group2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_patient_T1.txtt',sep='\s+')
feature_data_2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')
#data_group2.insert(0,"Condition",1)
group2 = pd.concat([data_group2, feature_data_2])

data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T2.txt',sep='\s+')
#data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_patient_T2.txtt',sep='\s+')
feature_data_3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T2_Metadata.txt',sep='\s+')
group3 = pd.concat([data_group3, feature_data_3])
######################

# Provided dictionary
data_dict = {
    'Akkermansia': 0.09077598828696926,
    'Alistipes': 0.020497803806734993,
    'Anaerostipes': 0.04685212298682284,
    'Bacteroides': 0.029282576866764276,
    'Barnesiella': 0.021961932650073207,
    'Bifidobacterium': 0.01171303074670571,
    'Blautia': 0.014641288433382138,
    'Collinsella': 0.021961932650073207,
    'Dialister': 0.029282576866764276,
    'Erysipelatoclostridium': 0.020497803806734993,
    'Eubacterium': 0.027818448023426062,
    'Faecalibacterium': 0.01171303074670571,
    'Lachnoclostridium': 0.013177159590043924,
    'Oscillibacter': 0.017569546120058566,
    'Parabacteroides': 0.013177159590043924,
    'Prevotella': 0.01171303074670571,
    'Ruminiclostridium': 0.02635431918008785,
    'Ruminococcus': 0.02635431918008785,
    'butyrate': 0.08784773060029283,
    'propionate': 0.07320644216691069,
    'acetate': 0.13177159590043924,
    'serotonin': 0.04978038067349927,
    'dopamine': 0.036603221083455345,
    'kynurenine': 0.036603221083455345,
    'hydroxytryptophan': 0.0424597364568082,
    'GABA': 0.043923865300146414,
    'tyramine': 0.0424597364568082
}

# Initialize empty lists for control microbiome and control metabolome weights
weight_control_microbiome_weight = []
control_metabolome_weight = []

# Flag to identify when to switch to control metabolome weights
switch_to_metabolome = False

# Iterate through the dictionary and append weights to the appropriate list
for name, weight in data_dict.items():
    if name == "butyrate":
        switch_to_metabolome = True

    if switch_to_metabolome:
        control_metabolome_weight.append(weight)
    else:
        weight_control_microbiome_weight.append(weight)

# Print the resulting lists
print("Control Microbiome Weights:")
print(weight_control_microbiome_weight)
print("\nControl Metabolome Weights:")
print(control_metabolome_weight)

'''
#######################
# Provided dictionary
data_dict = {
    'Akkermansia': 0.09077598828696926,
    'Alistipes': 0.020497803806734993,
    'Anaerostipes': 0.04685212298682284,
    'Bacteroides': 0.029282576866764276,
    'Barnesiella': 0.021961932650073207,
    'Bifidobacterium': 0.01171303074670571,
    'Blautia': 0.014641288433382138,
    'Collinsella': 0.021961932650073207,
    'Dialister': 0.029282576866764276,
    'Erysipelatoclostridium': 0.020497803806734993,
    'Eubacterium': 0.027818448023426062,
    'Faecalibacterium': 0.01171303074670571,
    'Lachnoclostridium': 0.013177159590043924,
    'Oscillibacter': 0.017569546120058566,
    'Parabacteroides': 0.013177159590043924,
    'Prevotella': 0.01171303074670571,
    'Ruminiclostridium': 0.02635431918008785,
    'Ruminococcus': 0.02635431918008785,
    'butyrate': 0.08784773060029283,
    'propionate': 0.07320644216691069,
    'acetate': 0.13177159590043924,
    'serotonin': 0.04978038067349927,
    'dopamine': 0.036603221083455345,
    'kynurenine': 0.036603221083455345,
    'hydroxytryptophan': 0.0424597364568082,
    'GABA': 0.043923865300146414,
    'tyramine': 0.0424597364568082
}

# Initialize empty lists for microbiome and metabolome weights
patient1_weight_microbiome = []
patient1_weight_metabolome = []

# Flag to identify when to switch to metabolome weights
switch_to_metabolome = False

# Iterate through the dictionary and append name and weight pairs to the appropriate list
for name, weight in data_dict.items():
    if name == "butyrate":
        switch_to_metabolome = True

    if switch_to_metabolome:
        patient1_weight_metabolome.append(weight)
    else:
        patient1_weight_microbiome.append(weight)

# Print the resulting lists
print(" patient1 Microbiome Weights:")
print(patient1_weight_microbiome)
print("\n patient1 Metabolome Weights:")
print(patient1_weight_metabolome)
'''
data_dict = {
    'Akkermansia': 0.0681421083284799,
    'Alistipes': 0.004659289458357601,
    'Anaerostipes': 0.023296447291788,
    'Bacteroides': 0.006988934187536401,
    'Barnesiella': 0.0064065230052417,
    'Bifidobacterium': 0.0157251019219569,
    'Blautia': 0.005824111822947,
    'Collinsella': 0.029120559114735003,
    'Dialister': 0.010483401281304601,
    'Erysipelatoclostridium': 0.016307513104251603,
    'Eubacterium': 0.010483401281304601,
    'Faecalibacterium': 0.009318578916715201,
    'Lachnoclostridium': 0.0052417006406523005,
    'Oscillibacter': 0.004076878276062901,
    'Parabacteroides': 0.0128130460104834,
    'Prevotella': 0.005824111822947,
    'Ruminiclostridium': 0.022714036109493303,
    'Ruminococcus': 0.0052417006406523005,
    'butyrate': 0.15026208503203262,
    'propionate': 0.10774606872451951,
    'acetate': 0.1019219569015725,
    'serotonin': 0.0844496214327315,
    'dopamine': 0.0728013977868375,
    'kynurenine': 0.041351193942923706,
    'hydroxytryptophan': 0.0809551543389633,
    'GABA': 0.058823529411764705,
    'tyramine': 0.039021549213744906
}

# Initialize empty lists for weights
patient1_weight_microbiome = []
patient1_weight_metabolome = []

# Iterate through the dictionary and append weights to the appropriate list
for name, weight in data_dict.items():
    if name in ['Akkermansia', 'Alistipes', 'Anaerostipes', 'Bacteroides', 'Barnesiella', 'Bifidobacterium', 'Blautia',
                'Collinsella', 'Dialister', 'Erysipelatoclostridium', 'Eubacterium', 'Faecalibacterium',
                'Lachnoclostridium', 'Oscillibacter', 'Parabacteroides', 'Prevotella', 'Ruminiclostridium', 'Ruminococcus']:
        patient1_weight_microbiome.append(weight)
    else:
        patient1_weight_metabolome.append(weight)
# Print the resulting lists
print("Patient 1 Weight (Microbiome):", patient1_weight_microbiome)
print("Patient 1 Weight (Metabolome):", patient1_weight_metabolome)
############
# Provided data
data_weight = [
    "name Akkermansia weigh 0.013141840508639945",
    "name Alistipes weigh 0.008158208192867574",
    "name Anaerostipes weigh 0.021982340448685595",
    "name Bacteroides weigh 0.006368454318312585",
    "name Barnesiella weigh 0.02444282176900944",
    "name Bifidobacterium weigh 0.007278209361518352",
    "name Blautia weigh 0.012645000427868874",
    "name Collinsella weigh 0.023052309003656245",
    "name Dialister weigh 0.028417873713552005",
    "name Erysipelatoclostridium weigh 0.013634686634106826",
    "name Eubacterium weigh 0.0",
    "name Faecalibacterium weigh 0.01703705693583451",
    "name Lachnoclostridium weigh 0.007231273578574659",
    "name Oscillibacter weigh 0.01960661956343108",
    "name Parabacteroides weigh 0.010425134863845102",
    "name Prevotella weigh 0.0",
    "name Ruminiclostridium weigh 0.015173949039321875",
    "name Ruminococcus weigh 0.015130241321623357",
    "name butyrate weigh 0.10906986830131801",
    "name propionate weigh 0.04723108110685725",
    "name acetate weigh 0.12076564897363597",
    "name serotonin weigh 0.1097618835095365",
    "name dopamine weigh 0.023718823862481787",
    "name kynurenine weigh 0.1446519317797454",
    "name hydroxytryptophan weigh 0.04756512607914499",
    "name GABA weigh 0.0709548545014504",
    "name tyramine weigh 0.08255476220498188"
]

# Initialize empty lists for microbiome and metabolome weights
patient2_weight_microbiome = []
patient2_weight_metabolome = []

# Flag to identify when to switch to metabolome weights
switch_to_metabolome = False

# Extract weights from each line and append them to the appropriate list
for line in data_weight:
    parts = line.split()  # Split the line by whitespace
    if len(parts) >= 4 and parts[0] == "name" and parts[2] == "weigh":
        try:
            weight = float(parts[3])  # Extract the weight and convert to float

            if parts[1] == "butyrate":
                switch_to_metabolome = True

            if switch_to_metabolome:
                patient2_weight_metabolome.append(weight)
            else:
                patient2_weight_microbiome.append(weight)
        except ValueError:
            pass  # Ignore lines where weight is not a valid float
# Print the resulting lists
print("Microbiome Weights:")
print(patient2_weight_microbiome)
print("\nMetabolome Weights:")
print(patient2_weight_metabolome)
########################
constant = 1e-10

G1=data_group1.fillna(constant)
GY1=feature_data_1.fillna(constant)

G2=data_group2.fillna(constant)
GY2=feature_data_2.fillna(constant)

G3=data_group3.fillna(constant)
GY3=feature_data_3.fillna(constant)

GGY1=GY1.drop(columns=['BMI'])
GGY2=GY2.drop(columns=['BMI'])
GGY3=GY3.drop(columns=['BMI'])

len(weight_control_microbiome_weight)
len(G1)
X1=weight_control_microbiome_weight*G1
Y1=control_metabolome_weight*GGY1
print(control_metabolome_weight)
print(patient1_weight_metabolome)
print(patient2_weight_metabolome)
X2=patient1_weight_microbiome*G2
Y2=patient1_weight_metabolome*GGY2

X3= patient2_weight_microbiome*G3
Y3= patient2_weight_metabolome*GGY3

'''
#data1 = pd.concat([group1,group2])
constant = 1e-10

X1=data_group1.fillna(constant)
Y1=feature_data_1.fillna(constant)

X2=data_group2.fillna(constant)
Y2=feature_data_2.fillna(constant)

X3=data_group3.fillna(constant)
Y3=feature_data_3.fillna(constant)

Y1=feature_data_1.drop(columns=['BMI'])
Y2=feature_data_2.drop(columns=['BMI'])
Y3=feature_data_3.drop(columns=['BMI'])
'''

# Combine both datasets vertically and create labels for each data point
X_combined = pd.concat([X1, X2, X3], axis=0)
Y_combined = pd.concat([Y1,Y2,Y3], axis=0)

labels = ['Control group'] * len(X1) + ['$\mathrm{Patient_{T1}}$'] * len(X2) + ['$\mathrm{Patient_{T2}}$'] * len(X3)

# Standardize the combined data
scaler = StandardScaler()
#scaler= RobustScaler()
X_combined_standardized = scaler.fit_transform(X_combined)
Y_combined_standardized = scaler.fit_transform(Y_combined)
print(X_combined_standardized)
'''
#Grid Search "

from sklearn.manifold import MDS, TSNE
from sklearn.model_selection import GridSearchCV
import numpy as np

# Define the parameter grid for MDS
mds_param_grid = {
    'n_components': [2],
    'dissimilarity': ['euclidean'],
    'random_state': [42],
    'normalized_stress': ['auto'],
    'metric': [True],
    'n_init': [20, 30, 40, 50,60,90],  # You can adjust the range of values to search
    'max_iter': [50000, 100000, 500000],  # You can adjust the range of values to search
    'eps': [0.001,0.0001, 0.00001, 0.000001],  # You can adjust the range of values to search
    'n_jobs': [3]
}

# Define the parameter grid for t-SNE
tsne_param_grid = {
    'n_components': [2],
    'perplexity': [30, 50, 100, 200],  # You can adjust the range of values to search
    'random_state': [42],
    'init': ['pca']
}

# Create MDS and t-SNE models
mds_model = MDS()
tsne_model = TSNE()

# Create grid search objects for MDS and t-SNE
mds_grid_search_X = GridSearchCV(mds_model, mds_param_grid, cv=10, scoring ='neg_mean_squared_error')  # You can adjust the number of CV folds
mds_grid_search_Y = GridSearchCV(mds_model, mds_param_grid, cv=10, scoring ='neg_mean_squared_error')
tsne_grid_search_X = GridSearchCV(tsne_model, tsne_param_grid, cv=10,scoring ='neg_mean_squared_error')  # You can adjust the number of CV folds
tsne_grid_search_Y = GridSearchCV(tsne_model, tsne_param_grid, cv=10,scoring ='neg_mean_squared_error')

# Fit the grid search to your data
mds_grid_search_X.fit(X_combined_standardized)
tsne_grid_search_X.fit(X_combined_standardized)

mds_grid_search_Y.fit(Y_combined_standardized)
tsne_grid_search_Y.fit(Y_combined_standardized)


# Get the best parameters and the best scores for MDS and t-SNE
best_mds_params_X = mds_grid_search_X.best_params_
best_mds_score_X = mds_grid_search_X.best_score_
best_tsne_params_X = tsne_grid_search_X.best_params_
best_tsne_score_X = tsne_grid_search_X.best_score_


best_mds_params_Y = mds_grid_search_Y.best_params_
best_mds_score_Y = mds_grid_search_Y.best_score_
best_tsne_params_Y = tsne_grid_search_Y.best_params_
best_tsne_score_Y = tsne_grid_search_Y.best_score_

print("Best MDS Parameters:", best_mds_params_X)
print("Best MDS Score:", best_mds_score_X)
print("Best t-SNE Parameters:", best_tsne_params_X)
print("Best t-SNE Score:", best_tsne_score_X)

print("Best MDS Parameters:", best_mds_params_Y)
print("Best MDS Score:", best_mds_score_Y)
print("Best t-SNE Parameters:", best_tsne_params_Y)
print("Best t-SNE Score:", best_tsne_score_Y)

# Fit MDS and t-SNE with the best parameters to X_combined_standardized and Y_combined_standardized
best_mds_model_X = MDS(**best_mds_params_X)
best_tsne_model_X = TSNE(**best_tsne_params_X)

best_mds_model_Y = MDS(**best_mds_params_Y)
best_tsne_model_Y = TSNE(**best_tsne_params_Y)

mds_result = best_mds_model_X.fit_transform(X_combined_standardized)
tsne_result = best_tsne_model_X.fit_transform(X_combined_standardized)

# You can do the same for Y_combined_standardized if needed
mds_result_y = best_mds_model_Y.fit_transform(Y_combined_standardized)
tsne_result_y = best_tsne_model_Y.fit_transform(Y_combined_standardized)
'''

###########################

# Apply Multidimensional Scaling (MDS)
#mds = MDS(n_components=2, dissimilarity="euclidean", random_state=42, normalized_stress='auto', metric=True, n_init=20,max_iter=500000,eps=0.00001, n_jobs=3)
#mds_y = MDS(n_components=2, dissimilarity="euclidean", random_state=42, normalized_stress='auto', metric=True, n_init=20,max_iter=9000000,eps=0.00001, n_jobs=3)
mds = MDS(n_components=2, dissimilarity="euclidean", random_state=42, normalized_stress='auto', metric=True, n_init=20,max_iter=50000,eps=0.0001, n_jobs=3)
mds_y = MDS(n_components=2, dissimilarity="euclidean", random_state=42, normalized_stress='auto', metric=True, n_init=20,max_iter=500000,eps=0.00001, n_jobs=3)

mds_result = mds.fit_transform(X_combined_standardized)
mds_result_y = mds_y.fit_transform(Y_combined_standardized)

# Apply t-Distributed Stochastic Neighbor Embedding (t-SNE)
#tsne = TSNE(n_components=2, perplexity=100, random_state=42, init='pca') # This is what I was using now I am changing to a tester version
tsne = TSNE(n_components=2, perplexity=100, random_state=42, init='random')
#from sklearn.decomposition import PCA
# Initialize PCA and t-SNE
#pca = PCA(n_components=17)  # You can adjust the number of components
#X_pca = pca.fit_transform(X_combined_standardized)
#tsne = TSNE(n_components=2, perplexity=100, random_state=42, init=X_pca, n_iter=1000)
#tsne = TSNE(n_components=2, perplexity=100, random_state=42, init='pca+1000')
tsne_result = tsne.fit_transform(X_combined_standardized)
#tsne = TSNE(n_components=2, perplexity=100, random_state=42, init='pca') # it a good one
tsne_y = TSNE(n_components=2, perplexity=100, random_state=42, init='pca')  # This is perfect for metabolome
tsne_result_y = tsne_y.fit_transform(Y_combined_standardized)

custom_palette = ['red', 'green', 'orange']

# Create a DataFrame with MDS and t-SNE results
result_df = pd.DataFrame({'MDS_1': mds_result[:, 0],
                          'MDS_2': mds_result[:, 1],
                          't-SNE_1': tsne_result[:, 0],
                          't-SNE_2': tsne_result[:, 1],
                          'Label': labels})

# Create a DataFrame with MDS and t-SNE results
result_df_y = pd.DataFrame({'MDS_1': mds_result_y[:, 0],
                          'MDS_2': mds_result_y[:, 1],
                          't-SNE_1': tsne_result_y[:, 0],
                          't-SNE_2': tsne_result_y[:, 1],
                          'Label': labels})

# Set the x-axis and y-axis limits for both subplots
x_min, x_max = mds_result[:, 0].min() - 1, mds_result[:, 0].max() + 1
y_min, y_max = mds_result[:, 1].min() - 1, mds_result[:, 1].max() + 1

x_min_t, x_max_t = tsne_result[:, 0].min() - 1, tsne_result[:, 0].max() + 1
y_min_t, y_max_t = tsne_result[:, 1].min() - 1, tsne_result[:, 1].max() + 1

# Set the x-axis and y-axis limits for both subplots
x_min_y, x_max_y = mds_result_y[:, 0].min() - 1, mds_result_y[:, 0].max() + 1
y_min_y, y_max_y = mds_result_y[:, 1].min() - 1, mds_result_y[:, 1].max() + 1

x_min_t_y, x_max_t_y = tsne_result_y[:, 0].min() - 1, tsne_result_y[:, 0].max() + 1
y_min_t_y, y_max_t_y = tsne_result_y[:, 1].min() - 1, tsne_result_y[:, 1].max() + 1


# Create subplots for MDS and t-SNE using Seaborn
plt.figure(figsize=(12, 8))

# MDS Plot using Seaborn
plt.subplot(2, 2, 1)
sns.scatterplot(data=result_df, x='MDS_1', y='MDS_2', hue='Label', alpha=1, s=24, palette=custom_palette)
plt.title('MDS Microbiome')
plt.xlim(x_min, x_max)
plt.ylim(y_min, y_max)

# t-SNE Plot using Seaborn
plt.subplot(2, 2, 2)
#sns.swarmplot(data=result_df, x='t-SNE_1', y='t-SNE_2',hue='Label', alpha=0.9, s=5)
sns.scatterplot(data=result_df, x='t-SNE_1', y='t-SNE_2', hue='Label', alpha=1, s=24, palette=custom_palette)
plt.title('t-SNE Microbiome')
plt.xlim(x_min_t, x_max_t)
plt.ylim(y_min_t, y_max_t)

# MDS Plot using Seaborn
plt.subplot(2, 2, 3)
sns.scatterplot(data=result_df_y, x='MDS_1', y='MDS_2', hue='Label', alpha=1, s=24, palette=custom_palette)
plt.title('MDS Metabolome')
plt.xlim(x_min_y, x_max_y)
plt.ylim(y_min_y, y_max_y)

# t-SNE Plot using Seaborn
plt.subplot(2, 2, 4)
#sns.swarmplot(data=result_df, x='t-SNE_1', y='t-SNE_2',hue='Label', alpha=0.9, s=5)
sns.scatterplot(data=result_df_y, x='t-SNE_1', y='t-SNE_2', hue='Label', alpha=1, s=24, palette=custom_palette)
plt.title('t-SNE Metabolome')
plt.xlim(x_min_t_y, x_max_t_y)
plt.ylim(y_min_t_y, y_max_t_y)

plt.tight_layout()
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/weighted_3D_plots_3groups.pdf")


####################################
################  WITHOUT WEIGHT #########
##########################################

constant = 1e-10

X1=data_group1.fillna(constant)
Y1=feature_data_1.fillna(constant)

X2=data_group2.fillna(constant)
Y2=feature_data_2.fillna(constant)

X3=data_group3.fillna(constant)
Y3=feature_data_3.fillna(constant)

Y1=feature_data_1.drop(columns=['BMI'])
Y2=feature_data_2.drop(columns=['BMI'])
Y3=feature_data_3.drop(columns=['BMI'])

# Combine both datasets vertically and create labels for each data point
X_combined = pd.concat([X1, X2, X3], axis=0)
Y_combined = pd.concat([Y1,Y2,Y3], axis=0)

labels = ['Control group'] * len(X1) + ['$\mathrm{Patient_{T1}}$'] * len(X2) + ['$\mathrm{Patient_{T2}}$'] * len(X3)

# Standardize the combined data
scaler = StandardScaler()
X_combined_standardized = scaler.fit_transform(X_combined)
Y_combined_standardized = scaler.fit_transform(Y_combined)

mds = MDS(n_components=2, dissimilarity="euclidean", random_state=42, normalized_stress='auto', metric=True, n_init=20,max_iter=50000,eps=0.0001, n_jobs=3)
mds_y = MDS(n_components=2, dissimilarity="euclidean", random_state=42, normalized_stress='auto', metric=True, n_init=200,max_iter=500000,eps=0.00001, n_jobs=3)

mds_result = mds.fit_transform(X_combined_standardized)
mds_result_y = mds_y.fit_transform(Y_combined_standardized)

# Apply t-Distributed Stochastic Neighbor Embedding (t-SNE)
tsne = TSNE(n_components=2, perplexity=100, random_state=42, init='pca')
tsne_result = tsne.fit_transform(X_combined_standardized)
#tsne = TSNE(n_components=2, perplexity=100, random_state=42, init='pca') # it a good one
tsne_y = TSNE(n_components=2, perplexity=140, random_state=42, init='pca')
tsne_result_y = tsne_y.fit_transform(Y_combined_standardized)

'''
# Apply Multidimensional Scaling (MDS)
mds = MDS(n_components=2, dissimilarity="euclidean", random_state=42, normalized_stress='auto', metric=True, n_init=20,max_iter=50000,eps=0.0001, n_jobs=3)
mds_y = MDS(n_components=2, dissimilarity="euclidean", random_state=42, normalized_stress='auto', metric=True, n_init=35,max_iter=500000,eps=0.00001, n_jobs=10)
mds_result = mds.fit_transform(X_combined_standardized)
mds_result_y = mds_y.fit_transform(Y_combined_standardized)

# Apply t-Distributed Stochastic Neighbor Embedding (t-SNE)
tsne = TSNE(n_components=2, perplexity=100, random_state=42, init='pca')
tsne_result = tsne.fit_transform(X_combined_standardized)
tsne_result_y = tsne.fit_transform(Y_combined_standardized)
'''
custom_palette = ['red', 'green', 'orange']

# Create a DataFrame with MDS and t-SNE results
result_df = pd.DataFrame({'MDS_1': mds_result[:, 0],
                          'MDS_2': mds_result[:, 1],
                          't-SNE_1': tsne_result[:, 0],
                          't-SNE_2': tsne_result[:, 1],
                          'Label': labels})

# Create a DataFrame with MDS and t-SNE results
result_df_y = pd.DataFrame({'MDS_1': mds_result_y[:, 0],
                          'MDS_2': mds_result_y[:, 1],
                          't-SNE_1': tsne_result_y[:, 0],
                          't-SNE_2': tsne_result_y[:, 1],
                          'Label': labels})

# Set the x-axis and y-axis limits for both subplots
x_min, x_max = mds_result[:, 0].min() - 1, mds_result[:, 0].max() + 1
y_min, y_max = mds_result[:, 1].min() - 1, mds_result[:, 1].max() + 1

x_min_t, x_max_t = tsne_result[:, 0].min() - 1, tsne_result[:, 0].max() + 1
y_min_t, y_max_t = tsne_result[:, 1].min() - 1, tsne_result[:, 1].max() + 1

# Set the x-axis and y-axis limits for both subplots
x_min_y, x_max_y = mds_result_y[:, 0].min() - 1, mds_result_y[:, 0].max() + 1
y_min_y, y_max_y = mds_result_y[:, 1].min() - 1, mds_result_y[:, 1].max() + 1

x_min_t_y, x_max_t_y = tsne_result_y[:, 0].min() - 1, tsne_result_y[:, 0].max() + 1
y_min_t_y, y_max_t_y = tsne_result_y[:, 1].min() - 1, tsne_result_y[:, 1].max() + 1

# Create subplots for MDS and t-SNE using Seaborn
plt.figure(figsize=(12, 8))

# MDS Plot using Seaborn
plt.subplot(2, 2, 1)
sns.scatterplot(data=result_df, x='MDS_1', y='MDS_2', hue='Label', alpha=1, s=24, palette=custom_palette)
plt.title('MDS Microbiome')
plt.xlim(x_min, x_max)
plt.ylim(y_min, y_max)

# t-SNE Plot using Seaborn
plt.subplot(2, 2, 2)
#sns.swarmplot(data=result_df, x='t-SNE_1', y='t-SNE_2',hue='Label', alpha=0.9, s=5)
sns.scatterplot(data=result_df, x='t-SNE_1', y='t-SNE_2', hue='Label', alpha=1, s=24, palette=custom_palette)
plt.title('t-SNE Microbiome')
plt.xlim(x_min_t, x_max_t)
plt.ylim(y_min_t, y_max_t)

# MDS Plot using Seaborn
plt.subplot(2, 2, 3)
sns.scatterplot(data=result_df_y, x='MDS_1', y='MDS_2', hue='Label', alpha=1, s=24, palette=custom_palette)
plt.title('MDS Metabolome')
plt.xlim(x_min_y, x_max_y)
plt.ylim(y_min_y, y_max_y)

# t-SNE Plot using Seaborn
plt.subplot(2, 2, 4)
#sns.swarmplot(data=result_df, x='t-SNE_1', y='t-SNE_2',hue='Label', alpha=0.9, s=5)
sns.scatterplot(data=result_df_y, x='t-SNE_1', y='t-SNE_2', hue='Label', alpha=1, s=24, palette=custom_palette)
plt.title('t-SNE Metabolome')
plt.xlim(x_min_t_y, x_max_t_y)
plt.ylim(y_min_t_y, y_max_t_y)

plt.tight_layout()
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/un_weighted_3D_plots_3groups.pdf")









########### Backup


# Extract the feature columns for both datasets
X1 = data1.drop(columns=['BMI'])  # Assuming 'SampleID' is not a feature
X2 = data2.drop(columns=['BMI'])  # Assuming 'SampleID' is not a feature

# Combine both datasets vertically and create labels for each data point
X_combined = pd.concat([X1, X2], axis=0)
labels = ['Dataset 1'] * len(X1) + ['Dataset 2'] * len(X2)

# Standardize the combined data
scaler = StandardScaler()
X_combined_standardized = scaler.fit_transform(X_combined)

# Apply Multidimensional Scaling (MDS)
mds = MDS(n_components=2, dissimilarity="euclidean", random_state=42, normalized_stress='auto')
mds_result = mds.fit_transform(X_combined_standardized)

# Apply t-Distributed Stochastic Neighbor Embedding (t-SNE)
tsne = TSNE(n_components=2, perplexity=50, random_state=42)
tsne_result = tsne.fit_transform(X_combined_standardized)

custom_palette = ['red', 'green']

# Create a DataFrame with MDS and t-SNE results
result_df = pd.DataFrame({'MDS_1': mds_result[:, 0],
                          'MDS_2': mds_result[:, 1],
                          't-SNE_1': tsne_result[:, 0],
                          't-SNE_2': tsne_result[:, 1],
                          'Label': labels})

# Set the x-axis and y-axis limits for both subplots
x_min, x_max = mds_result[:, 0].min() - 1, mds_result[:, 0].max() + 1
y_min, y_max = mds_result[:, 1].min() - 1, mds_result[:, 1].max() + 1

x_min_t, x_max_t = tsne_result[:, 0].min() - 1, tsne_result[:, 0].max() + 1
y_min_t, y_max_t = tsne_result[:, 1].min() - 1, tsne_result[:, 1].max() + 1

# Create subplots for MDS and t-SNE using Seaborn
plt.figure(figsize=(12, 8))

# MDS Plot using Seaborn
plt.subplot(1, 2, 1)
sns.scatterplot(data=result_df, x='MDS_1', y='MDS_2', hue='Label', alpha=1, s=24, palette=custom_palette)
plt.title('MDS Plot (Combined Datasets)')
plt.xlim(x_min, x_max)
plt.ylim(y_min, y_max)

# t-SNE Plot using Seaborn
plt.subplot(1, 2, 2)
#sns.swarmplot(data=result_df, x='t-SNE_1', y='t-SNE_2',hue='Label', alpha=0.9, s=5)
sns.scatterplot(data=result_df, x='t-SNE_1', y='t-SNE_2', hue='Label', alpha=1, s=24, palette=custom_palette)
plt.title('t-SNE Plot (Combined Datasets)')
plt.xlim(x_min_t, x_max_t)
plt.ylim(y_min_t, y_max_t)

#plt.tight_layout()
plt.show()
#####################################
  # k mean clustering
#####################################

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Assuming you have standardized X and Y datasets
X = [X1, X2, X3]
Y = [Y1, Y2, Y3]

# Number of clusters (you can change this)
k = 1
labels = ['Control group', '$Patient_{T1}$', '$Patient_{T2}$']
# Lists to store cluster labels and cluster centers for X and Y
X_cluster_labels = []
Y_cluster_labels = []
X_cluster_centers = []
Y_cluster_centers = []

# Perform KMeans clustering for X and Y datasets separately
for dataset_X in X:
    kmeans_X = KMeans(n_clusters=k, random_state=42, n_init=5000, max_iter=10000000, init='random', algorithm='lloyd', tol= 0.0000001)
    #kmeans_X = KMeans(n_clusters=k, random_state=42, n_init=1000, max_iter=1000000, init='random', algorithm='lloyd', tol= 0.000001)  # Best found
    #kmeans_X = KMeans(n_clusters=k, random_state=42, n_init='auto', max_iter=1000000, init='random', algorithm='lloyd', tol= 0.000001)
    cluster_labels_X = kmeans_X.fit_predict(dataset_X)
    cluster_centers_X = kmeans_X.cluster_centers_
    X_cluster_labels.append(cluster_labels_X)
    X_cluster_centers.append(cluster_centers_X)
'''
for dataset_Y in Y:
    #kmeans_Y = KMeans(n_clusters=k, random_state=42,n_init='auto')
    kmeans_Y = KMeans(n_clusters=k, random_state=42, n_init='auto', max_iter=1000000, init='k-means++',algorithm='lloyd', tol=0.000001)
    cluster_labels_Y = kmeans_Y.fit_predict(dataset_Y)
    cluster_centers_Y = kmeans_Y.cluster_centers_
    Y_cluster_labels.append(cluster_labels_Y)
    Y_cluster_centers.append(cluster_centers_Y)
'''
# Plot clusters for X
plt.figure(figsize=(10, 7))
#plt.suptitle('Clusters for X and Y')
#print(custom_palette)
custom_palette = ['red', 'green', 'orange']
# Plot clusters for X
#plt.subplot(121)
for i, dataset_X in enumerate(X):
    cluster_labels = X_cluster_labels[i]
    cluster_center = X_cluster_centers[i]
    #print(cluster_labels, cluster_center)
    # Scatter points in the current cluster with a unique color
    for cluster_num in range(k):
        cluster_points_X = dataset_X[cluster_labels == cluster_num]
        cluster_points_X=np.array(cluster_points_X)
        #print(type(cluster_points_X))
        #plt.scatter(cluster_points_X[:, 0], cluster_points_X[:, 1], label=f'Cluster {cluster_num}')
        plt.scatter(cluster_points_X[:, 0], cluster_points_X[:, 1], label=f'{labels[i]}', s=10, c=custom_palette[i])
    # Mark cluster centers
    plt.scatter(cluster_center[:, 0], cluster_center[:, 1], marker='x', s=100, label=f'{labels[i]}', c=custom_palette[i])
    #plt.xlim(-50, 600)
    #plt.ylim(-50, 150)

plt.title('Clusters for Microbiome')
plt.legend()
plt.tight_layout()
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/weighted_microbiome_cluster_3groups_kmean.pdf")

'''
# Plot clusters for Y
plt.subplot(122)
for i, dataset_Y in enumerate(Y):
    cluster_labels = Y_cluster_labels[i]
    cluster_center = Y_cluster_centers[i]

    # Scatter points in the current cluster with a unique color
    for cluster_num in range(k):
        cluster_points_Y = dataset_Y[cluster_labels == cluster_num]
        cluster_points_Y=np.array(cluster_points_Y)
        #plt.scatter(cluster_points_Y[:, 0], cluster_points_Y[:, 1], label=f'Cluster {cluster_num}')
        #print(custom_palette[i])
        plt.scatter(cluster_points_Y[:, 0], cluster_points_Y[:, 1], label=f'{labels[i]}', s=10, c=custom_palette[i])
    # Mark cluster centers
    plt.scatter(cluster_center[:, 0], cluster_center[:, 1], marker='x', s=100, label=f'{labels[i]}', c=custom_palette[i])

plt.title('Clusters for Metabolome')
plt.legend()
'''





#######



from sklearn.cluster import KMeans
import numpy as np

# Assuming X and Y are lists of datasets
#X = [X1, X2, X3]
#Y = [Y1, Y2, Y3]

# Initialize empty lists to store cluster labels and centroids for X and Y
X_cluster_labels = []
X_cluster_centers = []
Y_cluster_labels = []
Y_cluster_centers = []

# Number of clusters you want for X and Y
k = 3  # You can adjust this as needed

# Perform k-means clustering separately for X and Y
for dataset_X, dataset_Y in zip(X_combined_standardized, Y_combined_standardized):
    kmeans_X = KMeans(n_clusters=k, random_state=42)
    kmeans_X.fit(dataset_X)
    X_cluster_labels.append(kmeans_X.labels_)
    X_cluster_centers.append(kmeans_X.cluster_centers_)

    kmeans_Y = KMeans(n_clusters=k, random_state=42)
    kmeans_Y.fit(dataset_Y)
    Y_cluster_labels.append(kmeans_Y.labels_)
    Y_cluster_centers.append(kmeans_Y.cluster_centers_)

# Now, X_cluster_labels and Y_cluster_labels contain cluster assignments for each dataset in X and Y,
# and X_cluster_centers and Y_cluster_centers contain cluster centroids.

import matplotlib.pyplot as plt

# Plot clusters for X
plt.figure(figsize=(12, 6))
plt.suptitle('Clusters for X and Y')

# Plot clusters for X
plt.subplot(121)
for i, dataset_X in enumerate(X):
    cluster_labels = X_cluster_labels[i]
    cluster_center = X_cluster_centers[i]

    # Scatter points in the current cluster with a unique color
    for cluster_num in range(k):
        cluster_points_X = dataset_X[cluster_labels == cluster_num]
        plt.scatter(cluster_points_X[:, 0], cluster_points_X[:, 1], label=f'Cluster {cluster_num}')

    # Mark cluster centers
    plt.scatter(cluster_center[:, 0], cluster_center[:, 1], marker='x', s=100, c='black', label='Centroid')

plt.title('Clusters for X')
plt.legend()

# Plot clusters for Y
plt.subplot(122)
for i, dataset_Y in enumerate(Y):
    cluster_labels = Y_cluster_labels[i]
    cluster_center = Y_cluster_centers[i]

    # Scatter points in the current cluster with a unique color
    for cluster_num in range(k):
        cluster_points_Y = dataset_Y[cluster_labels == cluster_num]
        plt.scatter(cluster_points_Y[:, 0], cluster_points_Y[:, 1], label=f'Cluster {cluster_num}')

    # Mark cluster centers
    plt.scatter(cluster_center[:, 0], cluster_center[:, 1], marker='x', s=100, c='black', label='Centroid')

plt.title('Clusters for Y')
plt.legend()

plt.tight_layout()
plt.show()



##########

from sklearn.decomposition import PCA

pca = PCA(n_components=2)  # You can choose the number of components based on your preference
X1=weight_control_microbiome_weight*G1
Y1=control_metabolome_weight*GGY1
#print(control_metabolome_weight)
#print(patient1_weight_metabolome)
#print(patient2_weight_metabolome)
X2=patient1_weight_microbiome*G2
Y2=patient1_weight_metabolome*GGY2
X3= patient2_weight_microbiome*G3
Y3= patient2_weight_metabolome*GGY3

X1_pca = pca.fit_transform(X1)
X2_pca = pca.fit_transform(X2)
X3_pca = pca.fit_transform(X3)


import matplotlib.pyplot as plt

plt.figure(figsize=(12, 4))

# Plot Dataset 1
#plt.subplot(131)
plt.scatter(X1_pca[:, 0], X1_pca[:, 1], label='Control group', c= 'red', marker='o', edgecolors='k')
#plt.title('PCA: Dataset 1')

# Plot Dataset 2
#plt.subplot(132)
plt.scatter(X2_pca[:, 0], X2_pca[:, 1], label='$\mathrm{Patient_{T1}}$',c='green',marker='o', edgecolors='k')
#plt.title('PCA: Dataset 2')

# Plot Dataset 3
#plt.subplot(133)
plt.scatter(X3_pca[:, 0], X3_pca[:, 1], label='$\mathrm{Patient_{T2}}$',c='orange',marker='o',edgecolors='k')
#plt.title('PCA: Dataset 3')
plt.legend()
plt.tight_layout()
plt.show()




###############


import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import KernelPCA
from sklearn.metrics import pairwise_distances

# Generate or load your three datasets (X1, X2, X3) with 17 features each

# Apply Kernel PCA to each dataset
n_components = 2  # Number of components in the reduced space
kernel = 'rbf'    # You can choose different kernel functions (e.g., 'rbf', 'poly', 'sigmoid')

X1=weight_control_microbiome_weight*G1
Y1=control_metabolome_weight*GGY1
#print(control_metabolome_weight)
#print(patient1_weight_metabolome)
#print(patient2_weight_metabolome)
X2=patient1_weight_microbiome*G2
Y2=patient1_weight_metabolome*GGY2
X3= patient2_weight_microbiome*G3
Y3= patient2_weight_metabolome*GGY3

kpca = KernelPCA(n_components=n_components, kernel=kernel)
X1_reduced = kpca.fit_transform(X1)
X2_reduced = kpca.fit_transform(X2)
X3_reduced = kpca.fit_transform(X3)

# Compute distances or similarities between datasets
# For example, you can use Euclidean distance here, but you can choose a different metric
distance_matrix_1_2 = pairwise_distances(X1_reduced, X2_reduced, metric='euclidean')
distance_matrix_1_3 = pairwise_distances(X1_reduced, X3_reduced, metric='euclidean')
distance_matrix_2_3 = pairwise_distances(X2_reduced, X3_reduced, metric='euclidean')

# Flatten the distance matrices
distance_matrix_1_2_flat = distance_matrix_1_2.flatten()
distance_matrix_1_3_flat = distance_matrix_1_3.flatten()
distance_matrix_2_3_flat = distance_matrix_2_3.flatten()

# Plot the reduced datasets with color-coded distances
plt.figure(figsize=(12, 4))

# Color mapping for distances
cmap = plt.get_cmap('viridis')

# Dataset 1 vs. Dataset 2
plt.subplot(131)
plt.scatter(X1_reduced[:, 0], X1_reduced[:, 1], label='Dataset 1', c=distance_matrix_1_2_flat, cmap=cmap)
plt.title('Dataset 1 vs. Dataset 2 (Distance)')

# Dataset 1 vs. Dataset 3
plt.subplot(132)
plt.scatter(X1_reduced[:, 0], X1_reduced[:, 1], label='Dataset 1', c=distance_matrix_1_3_flat, cmap=cmap)
plt.title('Dataset 1 vs. Dataset 3 (Distance)')

# Dataset 2 vs. Dataset 3
plt.subplot(133)
plt.scatter(X2_reduced[:, 0], X2_reduced[:, 1], label='Dataset 2', c=distance_matrix_2_3_flat, cmap=cmap)
plt.title('Dataset 2 vs. Dataset 3 (Distance)')

plt.tight_layout()
plt.colorbar(label='Distance (Darker Color = Closer)')
plt.show()












# Print distance matrices
print("Distance Matrix between Dataset 1 and Dataset 2:")
print(distance_matrix_1_2)

print("\nDistance Matrix between Dataset 1 and Dataset 3:")
print(distance_matrix_1_3)

print("\nDistance Matrix between Dataset 2 and Dataset 3:")
print(distance_matrix_2_3)



'''

 # Patient 2
0 name Akkermansia weigh 0.013141840508639945
1 name Alistipes weigh 0.008158208192867574
2 name Anaerostipes weigh 0.021982340448685595
3 name Bacteroides weigh 0.006368454318312585
4 name Barnesiella weigh 0.02444282176900944
5 name Bifidobacterium weigh 0.007278209361518352
6 name Blautia weigh 0.012645000427868874
7 name Collinsella weigh 0.023052309003656245
8 name Dialister weigh 0.028417873713552005
9 name Erysipelatoclostridium weigh 0.013634686634106826
10 name Eubacterium weigh 0.0
11 name Faecalibacterium weigh 0.01703705693583451
12 name Lachnoclostridium weigh 0.007231273578574659
13 name Oscillibacter weigh 0.01960661956343108
14 name Parabacteroides weigh 0.010425134863845102
15 name Prevotella weigh 0.0
16 name Ruminiclostridium weigh 0.015173949039321875
17 name Ruminococcus weigh 0.015130241321623357
18 name butyrate weigh 0.10906986830131801
19 name propionate weigh 0.04723108110685725
20 name acetate weigh 0.12076564897363597
21 name serotonin weigh 0.1097618835095365
22 name dopamine weigh 0.023718823862481787
23 name kynurenine weigh 0.1446519317797454
24 name hydroxytryptophan weigh 0.04756512607914499
25 name GABA weigh 0.0709548545014504
26 name tyramine weigh 0.08255476220498188
'''



 ### Patient 1

 '''
{'Akkermansia': 0.09077598828696926, 'Alistipes': 0.020497803806734993, 'Anaerostipes': 0.04685212298682284, 'Bacteroides': 0.029282576866764276, 'Barnesiella': 0.021961932650073207, 'Bifidobacterium': 0.01171303074670571, 'Blautia': 0.014641288433382138, 'Collinsella': 0.021961932650073207, 'Dialister': 0.029282576866764276, 'Erysipelatoclostridium': 0.020497803806734993, 'Eubacterium': 0.027818448023426062, 'Faecalibacterium': 0.01171303074670571, 'Lachnoclostridium': 0.013177159590043924, 'Oscillibacter': 0.017569546120058566, 'Parabacteroides': 0.013177159590043924, 'Prevotella': 0.01171303074670571, 'Ruminiclostridium': 0.02635431918008785, 'Ruminococcus': 0.02635431918008785, 'butyrate': 0.08784773060029283, 'propionate': 0.07320644216691069, 'acetate': 0.13177159590043924, 'serotonin': 0.04978038067349927, 'dopamine': 0.036603221083455345, 'kynurenine': 0.036603221083455345, 'hydroxytryptophan': 0.0424597364568082, 'GABA': 0.043923865300146414, 'tyramine': 0.0424597364568082}
'''


import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def gaussian(x, y, mean, covariance):
    inv_cov = np.linalg.inv(covariance)
    det_cov = np.linalg.det(covariance)
    d = 2  # Number of dimensions (x, y)

    x_diff = x - mean[0]
    y_diff = y - mean[1]
    exponent = -(x_diff * (x_diff * inv_cov[0, 0] + y_diff * inv_cov[1, 0]) +
                 y_diff * (x_diff * inv_cov[0, 1] + y_diff * inv_cov[1, 1])) / 2

    return (1 / (2 * np.pi * np.sqrt(det_cov))) * np.exp(exponent)

# Generate a grid of points
#x = np.linspace(-5, 5, 100)
#y = np.linspace(-5, 5, 100)

x=[1.2149719955384242, 1.891584507287938, 2.0921361239113945, 2.2139423244650045, 2.7640637817934617, 2.9518566474587655, 3.5325791715384165, 3.5934822718152217, 4.2617218532484475, 4.6910338874419, 5.546169234863686, 5.649036664463789, 5.883279357836116, 6.164171234399187, 6.6910677778741325, 7.159852197844368, 33.699050968219744]
y= [1.308964529593601, 1.335597897273791, 1.8009177596535042, 2.1973619867619063, 2.3351132573045286, 2.8629778724741963, 2.9805358109642155, 3.7688398330393476, 3.823416406154491, 4.465236905988578, 5.076821984316876, 5.426221205400025, 5.435390069683368, 7.922553659686687, 8.459041373408548, 8.996948078031402, 31.804061370264936]
#print(x)
X, Y = np.meshgrid(x, y)

# Set the mean and covariance of the Gaussian
mean = [0, 0]
covariance = np.array([[2, 1], [1, 2]])
#
#[[σ_x^2, ρσ_xσ_y],
# [ρσ_xσ_y, σ_y^2]]

# Evaluate the Gaussian at each point in the grid
Z = gaussian(X, Y, mean, covariance)

# Create a 3D plot
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

# Plot the 3D surface
ax.plot_surface(X, Y, Z, cmap='viridis', edgecolor='none')

# Set labels and title
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_title('3D Gaussian')

# Show the plot
plt.show()





import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import ConvexHull
from shapely.geometry import Point
from shapely.geometry import MultiPoint

# Sample data (replace this with your actual data)
data = [2, 5, 8, 4, 9, 6, 7, 3, 1, 3]

# Create a figure and axis
fig, ax = plt.subplots()

# Calculate the minimum enclosing circle
hull = ConvexHull(np.array(list(enumerate(data))))
hull_points = hull.points[hull.vertices]
points = MultiPoint(hull_points)
circle = points.minimum_rotated_rectangle

# Get the center and radius from the minimum enclosing circle
center = circle.centroid.coords[0]
radius = circle.minimum_rotated_rectangle.exterior.distance(Point(*center))

# Draw the circle
circle_patch = plt.Circle(center, radius, edgecolor='blue', facecolor='none')
ax.add_patch(circle_patch)

# Set aspect ratio to be equal, so the circle appears as a circle, not an ellipse
ax.set_aspect('equal', adjustable='box')

# Set labels and title for the plot
plt.xlabel('Data Index')
plt.ylabel('Values')
plt.title('Circle Encircling Data Points')
# Create the one-dimensional scatter plot for the data points
plt.scatter(range(len(data)), data, c='blue', marker='o')
# Show the plot
plt.show()



import matplotlib.pyplot as plt
# Define the center and radius of the circle
center = (0, 0)
radius = 4

# Create a figure and axis
fig, ax = plt.subplots()

# Draw the circle
circle = plt.Circle(center, radius, edgecolor='blue', facecolor='none')
ax.add_patch(circle)

# Set aspect ratio to be equal, so the circle appears as a circle, not an ellipse
ax.set_aspect('equal', adjustable='box')

# Set the axis limits to fit the circle
ax.set_xlim(-9, 15)
ax.set_ylim(-9, 15)

# Set labels and title for the circle
plt.xlabel('X')
plt.ylabel('Y')
plt.title('Circle')

# Sample data (replace this with your actual data)
data = [2, 5, 8, 4, 9, 6, 7, 3, 1, 3]

# Generate x-coordinates for the data points
x_coords = range(len(data))

# Create the one-dimensional scatter plot for the data points
plt.scatter(x_coords, data, c='blue', marker='o')

# Draw a line segment with a gap to represent a circle-like boundary
circle_gap = 0.3  # Adjust the gap size as needed
plt.plot([min(x_coords) - circle_gap, max(x_coords) + circle_gap], [max(data)] * 2, color='red', lw=2)

# Set labels and title for the data points
plt.xlabel('Data Index')
plt.ylabel('Values')
plt.title('Combined Circle and Data Points')

# Show the plot
plt.show()




import matplotlib.pyplot as plt

# Sample data (replace this with your actual data)
data = [2, 5, 8, 4, 9, 6, 7, 3, 1, 3]

# Generate x-coordinates for the data points
x_coords = range(len(data))

# Create the one-dimensional scatter plot
plt.scatter(x_coords, data, c='blue', marker='o')

# Set labels and title
plt.xlabel('Data Index')
plt.ylabel('Values')
plt.title('One-Dimensional Scatter Plot')

# Draw a line segment with a gap to represent a circle-like boundary
circle_gap = 0.3  # Adjust the gap size as needed
plt.plot([min(x_coords) - circle_gap, max(x_coords) + circle_gap], [max(data)] * 2, color='red', lw=2)

# Show the plot
plt.show()


import matplotlib.pyplot as plt

# Define the center and radius of the circle
center = (0, 0)
radius = 1.5

# Create a figure and axis
fig, ax = plt.subplots()

# Draw the circle
circle = plt.Circle(center, radius, edgecolor='blue', facecolor='none')

# Add the circle to the axis
ax.add_patch(circle)

# Set aspect ratio to be equal, so the circle appears as a circle, not an ellipse
ax.set_aspect('equal', adjustable='box')

# Set the axis limits to fit the circle
ax.set_xlim(-2, 2)
ax.set_ylim(-2, 2)

# Set labels and title
plt.xlabel('X')
plt.ylabel('Y')
plt.title('Circle')

# Show the plot
plt.show()




import matplotlib.pyplot as plt
import numpy as np

# Sample data (replace these with your actual data)
t0_measurements = [10, 15, 20, 25, 30]
t_measurements = [12, 18, 21, 28, 32]
reference_measurements = [13, 20, 22, 26, 31]

# Create a Figure and an Axes object
fig = plt.figure()
#ax = fig.add_subplot(111, projection='3d')

for t0, t in zip(t0_measurements, t_measurements):
    plt.plot([t0, t], [t, t], color='red', linestyle='dotted', alpha=0.5)
plt.show()


# Create a figure and a 3D Axes object
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

# Use 'hsv' color map to map reference measurements to colors
norm = plt.Normalize(min(reference_measurements), max(reference_measurements))
cmap = plt.cm.get_cmap('hsv')

# Plot the 3D scatter plot with 'hsv' color map
ax.scatter(t0_measurements, t_measurements, reference_measurements,
           c=reference_measurements, cmap=cmap, marker='o', norm=norm)

# Add a colorbar to show the mapping of reference measurements to colors
cbar = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=norm), ax=ax)
cbar.set_label('Reference Measurements')

# Plot lines between T=0 and T measurements
for t0, t in zip(t0_measurements, t_measurements):
    ax.plot([t0, t], [t, t], [0, 0], color='red', linestyle='-', alpha=0.5)

# Plot lines between T measurements and reference measurements
for t, ref in zip(t_measurements, reference_measurements):
    ax.plot([t, t], [t, ref], [0, 0], color='red', linestyle='-', alpha=0.5)


# Add labels and title
ax.set_xlabel('T=0 Measurements')
ax.set_ylabel('T Measurements')
ax.set_zlabel('Reference Measurements')
ax.set_title('3D Scatter Plot: T=0 vs. T Measurements with Reference Measurements')

# Show the plot
plt.show()


import matplotlib.pyplot as plt
import numpy as np

# Sample data (replace these with your actual data)
t0_measurements = [10, 15, 20, 25, 30]
t_measurements = [12, 18, 21, 28, 32]
reference_measurements = [13, 20, 22, 26, 31]

# Create a figure and a 3D Axes object
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

# Plot the 3D scatter plot
ax.scatter(t0_measurements, t_measurements, reference_measurements, c='red', marker='o')

# Plot lines between T=0 and T measurements
for t0, t in zip(t0_measurements, t_measurements):
    ax.plot([t0, t], [t, t], [0, 0], color='red', linestyle='--', alpha=0.5)

# Plot lines between T measurements and reference measurements
for t, ref in zip(t_measurements, reference_measurements):
    ax.plot([t, t], [t, ref], [0, 0], color='red', linestyle='--', alpha=0.5)

# Add labels and title
ax.set_xlabel('T=0 Measurements')
ax.set_ylabel('T Measurements')
ax.set_zlabel('Reference Measurements')
ax.set_title('3D Scatter Plot: T=0 vs. T Measurements with Reference Measurements')

# Show the plot
plt.show()




import matplotlib.pyplot as plt
import numpy as np

# Sample data (replace these with your actual data)
t0_measurements = [10, 15, 20, 25, 30]
t_measurements = [12, 18, 21, 28, 32]
reference_measurements = [13, 20, 22, 26, 31]

# Create a figure and a 3D Axes object
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

# Plot the 3D scatter plot
ax.scatter(t0_measurements, t_measurements, reference_measurements, c='blue', marker='o')

# Add labels and title
ax.set_xlabel('T=0 Measurements')
ax.set_ylabel('T Measurements')
ax.set_zlabel('Reference Measurements')
ax.set_title('3D Scatter Plot: T=0 vs. T Measurements with Reference Measurements')

# Show the plot
plt.show()



import matplotlib.pyplot as plt

# Sample data (replace these with your actual data)
t0_measurements = [10, 15, 20, 25, 30]
t_measurements = [12, 18, 21, 28, 32]

# Create the scatter plot
plt.scatter(t0_measurements, t_measurements, color='blue', label='T Measurements')

# Add labels and title
plt.xlabel('T=0 Measurements')
plt.ylabel('T Measurements')
plt.title('Scatter Plot: T=0 vs. T Measurements')

# Add a legend (optional)
plt.legend()

# Show the plot
plt.show()



import pandas as pd
import matplotlib.pyplot as plt

# Sample data (replace these with your actual data)
time_points = ['2023-05-01', '2023-05-02', '2023-05-03', '2023-05-04', '2023-05-05']
t0_measurements = [10, 15, 20, 25, 30]
t_measurements = [12, 18, 21, 28, 32]

# Convert the lists to pandas Series
t0_series = pd.Series(t0_measurements, index=pd.to_datetime(time_points))
t_series = pd.Series(t_measurements, index=pd.to_datetime(time_points))

# Calculate the differences (T - T=0)
differences = t_series - t0_series

# Create the Time Series Difference Plot
plt.plot(differences.index, differences.values, marker='o', linestyle='-', color='green')

# Add labels and title
plt.xlabel('Time Points')
plt.ylabel('T - T=0')
plt.title('Time Series Difference Plot: Changes between T=0 and T over Time')

# Show the plot
plt.show()




from mpl_toolkits.mplot3d import axes3d
import matplotlib.pyplot as plt

ax = plt.figure().add_subplot(projection='3d')
X, Y, Z = axes3d.get_test_data(0.05)
print (type(Z))
# Plot the 3D surface
ax.plot_surface(X, Y, Z, edgecolor='royalblue', lw=0.5, rstride=8, cstride=8,
                alpha=0.3)

# Plot projections of the contours for each dimension.  By choosing offsets
# that match the appropriate axes limits, the projected contours will sit on
# the 'walls' of the graph.
ax.contour(X, Y, Z, zdir='z', offset=-100, cmap='coolwarm')
ax.contour(X, Y, Z, zdir='x', offset=-40, cmap='coolwarm')
ax.contour(X, Y, Z, zdir='y', offset=40, cmap='coolwarm')

ax.set(xlim=(-40, 40), ylim=(-40, 40), zlim=(-100, 100),
       xlabel='X', ylabel='Y', zlabel='Z')

plt.show()


###########
###########
###########

import numpy as np
from mpl_toolkits import mplot3d
import pandas as pd
from pandas import DataFrame
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from mpl_toolkits.mplot3d import Axes3D

# Read the CSV file into a DataFrame
#df = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/prevelance_summary_control_T1_T2.csv', delimiter='\t')

df_control = pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/selected_mat_genus_high_prevelance_control.txt", delimiter= '\t')
df_T1= pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/selected_mat_genus_high_prevelance_patient_T1.txt", delimiter= '\t')
df_T2= pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/selected_mat_genus_high_prevelance_patient_T2.txt", delimiter= '\t')

with open("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/selected_mat_genus_high_prevelance_control.txt", 'r') as file:
    lines = file.readlines()
controldata = []
controldata_sum=[]
control_rows_name = []
for line in lines[:]:
    digit = line.strip().split('\t')
    controldata.append([int(x) for x in digit[1:]])
    controldata_sum.append(sum([int(x) for x in digit[1:]]))
    control_rows_name.append([x for x in digit[:1]])

#plt.hist(controldata_sum, bins=30)
#print(controldata)
#print (len(controldata_sum),"  data = " , type(controldata),  " value ", controldata_sum)
line=''
lines.clear()
with open("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/selected_mat_genus_high_prevelance_patient_T1.txt", 'r') as file:
    lines = file.readlines()

patient_T1_data = []
patient_T1_data_sum=[]
patient_T1_rows_name = []
for line in lines[:]:
    digit = line.strip().split('\t')
    patient_T1_data.append([int(x) for x in digit[1:]])
    patient_T1_data_sum.append(sum([int(x) for x in digit[1:]]))
    patient_T1_rows_name.append([x for x in digit[:1]])
#print(control_rows_name)
line=''
lines.clear()
#print(controldata[1])

with open("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/selected_mat_genus_high_prevelance_patient_T2.txt", 'r') as file:
    lines = file.readlines()

patient_T2_data = []
patient_T2_data_sum=[]
patient_T2_rows_name = []
for line in lines[:]:
    digit = line.strip().split('\t')
    patient_T2_data.append([int(x) for x in digit[1:]])
    patient_T2_data_sum.append(sum([int(x) for x in digit[1:]]))
    patient_T2_rows_name.append([x for x in digit[:1]])
#print(control_rows_name)
line=''
lines.clear()

xprime=[]
yprime=[]
zprime=[]
fig=plt.figure(figsize=(12,12))
ax=fig.add_subplot(111, projection ='3d')
heat_map = plt.get_cmap('hsv')
for i in range(len(patient_T2_data)):
    x= controldata[i]
    y= patient_T1_data[i]
    z= patient_T2_data[i]
    #print (type(controldata))
    #ax.plot_surface(x, y, z, edgecolor='hsv',lw=0.5,rstride=8,cstride=8,alpha=0.3)
    # the 'walls' of the graph.
    #ax.contour(x, y, z, zdir='z', offset=-100, cmap='coolwarm')
    #ax.contour(x, y, z, zdir='x', offset=-40, cmap='coolwarm')
    #ax.contour(x, y, z, zdir='y', offset=40, cmap='coolwarm')
    #print ("len of x = ", len(x), "len of y", len(y),  "len of z", len(z))
    for j in range(len(z)):
        #print(j, " <= iterator is ",  x[j], "x[j]", y[j],"y[j]", "z[j]", z[j])
        xprime.append(x[j])
        yprime.append(y[j])
        zprime.append(z[j])
        Zprime=np.array(zprime)
        Xprime=np.array(xprime)
        Yprime=np.array(yprime)
    #print("iterator = i", i , "len of x prime", len(xprime), "shape is" , np.shape(xprime),  "len of y prime", len(yprime), " shape ", np.shape(yprime), "len of z prime", len(zprime), "shape",  np.shape(zprime) )
    #trisurf= ax.plot_trisurf(xprime, yprime, zprime, cmap=heat_map, antialiased= True)
    #fig.colorbar(trisurf,ax=ax,shrink=0.5,aspect=5)
    #ax.scatter3D(xprime,yprime,zprime,c=zprime,cmap='hsv')
    #scatter_plotly= go.Scatter3d(x=xprime, y=yprime,z=zprime, mode='markers',marker=dict(size=4,color='red',symbol='circle'))
    scatter=ax.scatter(xprime,yprime, zprime, c= zprime,marker=',', s=20)
    for t0, t in zip(yprime,zprime):
        ax.plot([0,0],[t0,t],[t,t], color = 'blue',linestyle ='dotted',alpha=0.5)
    '''
    ax.plot_surface(Xprime, Yprime, Zprime, edgecolor='hsv',lw=0.5,rstride=8,cstride=8,alpha=0.3)
    # the 'walls' of the graph.
    ax.contour(Xprime, Yprime, Zprime, zdir='z', offset=-100, cmap='coolwarm')
    ax.contour(Xprime, Yprime, Zprime, zdir='x', offset=-40, cmap='coolwarm')
    ax.contour(Xprime, Yprime, Zprime, zdir='y', offset=40, cmap='coolwarm')
    '''
    xprime.clear()
    yprime.clear()
    zprime.clear()
    #np.delete(Xprime)
    #np.delete(Yprime)
    #np.delete(Zprime)
    '''
    ax.plot_surface(xprime, yprime, zprime, edgecolor='hsv',lw=0.5,rstride=8,cstride=8,alpha=0.3)
    # the 'walls' of the graph.
    ax.contour(xprime, yprime, zprime, zdir='z', offset=-100, cmap='coolwarm')
    ax.contour(xprime, yprime, zprime, zdir='x', offset=-40, cmap='coolwarm')
    ax.contour(xprime, yprime, zprime, zdir='y', offset=40, cmap='coolwarm')
    xprime.clear()
    yprime.clear()
    zprime.clear()
    '''
#data= [scatter_plotly, line_plotly]
    #print(" After iterator = i", i , "len of x prime", len(xprime), "shape is" , np.shape(xprime),  "len of y prime", len(yprime), " shape ", np.shape(yprime), "len of z prime", len(zprime), "shape",  np.shape(zprime) )
#fig_plotly=go.Figure(data=data)
#fig_plotly.write_html("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/rotatory_3D_Scatter_plot.html", width= 1000,height= 1000)

ax.set_title('Tri-Surface plot')
#fig.colorbar(trisurf,ax=ax,shrink=0.5,aspect=5)
plt.show()
