import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import MDS, TSNE
from sklearn.preprocessing import StandardScaler, RobustScaler




control_X = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Features_ENET_control.csv')
control_feature_weight = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Feature_weights_ENET_control.csv', index_col=False)

patient_T1_X = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Features_ENET_Patient_T1.csv')
patient_T1_feature_weight = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Pateint_T1_Weights_model_ENET_Patient_T1.csv')

print(patient_T1_X)
print(patient_T1_feature_weight)
patient_T2_X = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Features_ENET_Patient_T2.csv')
patient_T2_feature_weight = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Weights_model_ENET_Patient_T2.csv')

control_variable=control_X.columns
control_feature_weight_name=control_feature_weight.iloc[:,0]

patient_T1_variable = patient_T1_X.columns
patient_T1_feature_weight_name=patient_T1_feature_weight.iloc[:,0]

patient_T2_variable = patient_T2_X.columns
patient_T2_feature_weight_name=patient_T2_feature_weight.iloc[:,0]

for idx, row in control_feature_weight.iterrows():
    name = row['Name']
    value = row['Value']
    if name in control_X.columns:
        control_X[name] = control_X[name] * value

# Initialize empty lists for control microbiome and control metabolome weights
weight_control_microbiome_weight = []
control_metabolome_weight = []

# Flag to identify when to switch to control metabolome weights
switch_to_metabolome = False

microbiome_names = ['Akkermansia', 'Alistipes', 'Anaerostipes', 'Bacteroides', 'Barnesiella', 'Bifidobacterium', 'Blautia',
                    'Collinsella', 'Dialister', 'Erysipelatoclostridium', 'Eubacterium', 'Faecalibacterium',
                    'Lachnoclostridium', 'Oscillibacter', 'Parabacteroides', 'Prevotella', 'Ruminiclostridium', 'Ruminococcus']

control_weight_microbiome = {}
control_weight_metabolome = {}
control_value_microbiome = {}
control_value_metabolome = {}
# Separate weights
for idx, row in control_feature_weight.iterrows():
    name = row['Name']
    weight = row['Value']
    if name in microbiome_names:
        control_weight_microbiome[name] = weight
    else:
        control_weight_metabolome[name] = weight
# Separate values
for name, series in control_X.items():
    value = series.tolist()
    if name in microbiome_names:
        control_value_microbiome[name] = value
    else:
        control_value_metabolome[name] = value
##############

patient_T1_weight_microbiome = {}
patient_T1_weight_metabolome = {}
patient_T1_value_microbiome = {}
patient_T1_value_metabolome = {}
# Separate weights
for idx, row in patient_T1_feature_weight.iterrows():
    name = row['Name']
    weight = row['Value']
    if name in microbiome_names:
        patient_T1_weight_microbiome[name] = weight
    else:
        patient_T1_weight_metabolome[name] = weight

# Separate values
for name, series in patient_T1_X.items():
    value = series.tolist()
    if name in microbiome_names:
        patient_T1_value_microbiome[name] = value
    else:
        patient_T1_value_metabolome[name] = value

###############

patient_T2_weight_microbiome = {}
patient_T2_weight_metabolome = {}
patient_T2_value_microbiome = {}
patient_T2_value_metabolome = {}

# Separate weights
for idx, row in patient_T2_feature_weight.iterrows():
    name = row['Name']
    weight = row['Value']
    if name in microbiome_names:
        patient_T2_weight_microbiome[name] = weight
    else:
        patient_T2_weight_metabolome[name] = weight

# Separate values
for name, series in patient_T2_X.items():
    value = series.tolist()
    if name in microbiome_names:
        patient_T2_value_microbiome[name] = value
    else:
        patient_T2_value_metabolome[name] = value

########### Drawing #######
# For control metabolome
weighted_control_metabolome_values = {}
for name, weight in control_weight_metabolome.items():
    values = control_value_metabolome.get(name, [])  # Get the values for the name, or an empty list if not found
    adjusted_values = [v * weight for v in values]
    weighted_control_metabolome_values[name] = adjusted_values

# For control microbiome
weighted_control_microbiome_values = {}
for name, weight in control_weight_microbiome.items():
    values = control_value_microbiome.get(name, [])
    adjusted_values = [v * weight for v in values]
    weighted_control_microbiome_values[name] = adjusted_values

#######################
# For patient_T1 metabolome
weighted_patient_T1_metabolome_values = {}
for name, weight in patient_T1_weight_metabolome.items():
    values = patient_T1_value_metabolome.get(name, [])  # Get the values for the name, or an empty list if not found
    adjusted_values = [v * weight for v in values]
    weighted_patient_T1_metabolome_values[name] = adjusted_values

# For patient_T1 microbiome
weighted_patient_T1_microbiome_values = {}
for name, weight in patient_T1_weight_microbiome.items():
    values = patient_T1_value_microbiome.get(name, [])
    adjusted_values = [v * weight for v in values]
    weighted_patient_T1_microbiome_values[name] = adjusted_values

############
# For patient_T2 metabolome
weighted_patient_T2_metabolome_values = {}
for name, weight in patient_T2_weight_metabolome.items():
    values = patient_T2_value_metabolome.get(name, [])  # Get the values for the name, or an empty list if not found
    adjusted_values = [v * weight for v in values]
    weighted_patient_T2_metabolome_values[name] = adjusted_values

# For patient_T2 microbiome
weighted_patient_T2_microbiome_values = {}
for name, weight in patient_T2_weight_microbiome.items():
    values = patient_T2_value_microbiome.get(name, [])
    adjusted_values = [v * weight for v in values]
    weighted_patient_T2_microbiome_values[name] = adjusted_values

#############

import pandas as pd
# Convert dictionaries to dataframes
df_T2 = pd.DataFrame(weighted_patient_T2_microbiome_values)
df_T1 = pd.DataFrame(weighted_patient_T1_microbiome_values)
df_control = pd.DataFrame(weighted_control_microbiome_values)

# Label the datasets
df_T2['label'] = 'Patient_T2'
df_T1['label'] = 'Patient_T1'
df_control['label'] = 'Control'

# Concatenate datasets
df_T2 = df_T2.reset_index(drop=True)
df_T1 = df_T1.reset_index(drop=True)
df_control = df_control.reset_index(drop=True)
all_data = pd.concat([df_control, df_T1, df_T2], axis=0)
labels = ['Control group'] * len(df_control) + ['$\mathrm{Patient_{T1}}$'] * len(df_T1) + ['$\mathrm{Patient_{T2}}$'] * len(df_T2)


##########
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns

kmeans = KMeans(n_clusters=3, random_state=42, n_init=20)
all_data['cluster'] = kmeans.fit_predict(all_data.drop('label', axis=1))

from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns

X_cluster_labels = []
X_cluster_centers = []

k= 1
# Plot clusters for X
plt.figure(figsize=(10, 7))
custom_palette = ['red', 'green', 'orange']
# Plot clusters for X
#plt.subplot(121)
for i, dataset_X in enumerate(all_data):
    cluster_labels = X_cluster_labels[i]
    cluster_center = X_cluster_centers[i]
    #print(cluster_labels, cluster_center)
    # Scatter points in the current cluster with a unique color
    for cluster_num in range(k):
        cluster_points_X = dataset_X[cluster_labels == cluster_num]
        cluster_points_X=np.array(cluster_points_X)
        plt.scatter(cluster_points_X[:, 0], cluster_points_X[:, 1], label=f'{labels[i]}', s=10, c=custom_palette[i])
    # Mark cluster centers
    plt.scatter(cluster_center[:, 0], cluster_center[:, 1], marker='x', s=100, label=f'{labels[i]}', c=custom_palette[i])
    #plt.xlim(-50, 600)
    #plt.ylim(-50, 150)

plt.title('Clusters(kmean) for (weighted) Microbiome')
plt.legend()
plt.tight_layout()
plt.show()

all_data.columns[0]

result_df_y = pd.DataFrame({'t-SNE_1': tsne_result_y[:, 0],
                          't-SNE_2': tsne_result_y[:, 1],
                          'Label': labels})
x_min_t_y, x_max_t_y = tsne_result_y[:, 0].min() - 1, tsne_result_y[:, 0].max() + 1
y_min_t_y, y_max_t_y = tsne_result_y[:, 1].min() - 1, tsne_result_y[:, 1].max() + 1

color_map = {
    'Control group': 'red',
    '$\mathrm{Patient_{T1}}$': 'green',
    '$\mathrm{Patient_{T2}}$': 'orange'
}
plt.figure(figsize=(12,10))
#sns.scatterplot(data=result_df_y, x='t-SNE_1', y='t-SNE_2', hue='Label', alpha=1, s=24, palette=custom_palette)
sns.scatterplot(data=result_df_y, x='t-SNE_1', y='t-SNE_2', hue='Label', hue_order=['Control group', '$\mathrm{Patient_{T1}}$', '$\mathrm{Patient_{T2}}$'], alpha=1, s=24, palette=color_map)
plt.title('t-SNE (Trained) Metabolome', fontsize=20)
plt.xlim(x_min_t_y, x_max_t_y)
plt.ylim(y_min_t_y, y_max_t_y)
plt.xlabel('t-SNE_1', fontsize = 16)
plt.ylabel('t-SNE_2', fontsize = 16)
plt.tight_layout()
plt.show()



import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans

# Apply KMeans clustering
k = 3
kmeans = KMeans(n_clusters=k, random_state=42,n_init=5000, max_iter=10000000, init='random', algorithm='lloyd', tol= 0.0000001)
all_data_numeric = all_data.select_dtypes(include=np.number)
all_data_numeric['cluster'] = kmeans.fit_predict(all_data_numeric)
cluster_centers = kmeans.cluster_centers_
# Plot clusters
plt.figure(figsize=(10, 7))
for cluster_num in range(k):
    cluster_points = all_data[all_data_numeric['cluster'] == cluster_num]
    plt.scatter(cluster_points.iloc[:, 0], cluster_points.iloc[:, 1], label=f'Cluster {cluster_num}', s=10)
# Mark cluster centers
plt.scatter(cluster_centers[:, 0], cluster_centers[:, 1], marker='x', s=100, color='black', label='Centers')
plt.title('Clusters(kmean) for (weighted) Microbiome')
plt.legend()
plt.tight_layout()
plt.show()

