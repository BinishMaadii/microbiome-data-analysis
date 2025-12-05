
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


control_X = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Features_ENET_control.csv')
control_feature_weight = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Feature_weights_ENET_control.csv', index_col=False)

patient_T1_X = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Features_ENET_Patient_T1.csv')
patient_T1_feature_weight = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Features_ENET_Patient_T1.csv')

patient_T2_X = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Features_ENET_Patient_T2.csv')
patient_T2_feature_weight = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Weights_model_ENET_Patient_T2.csv')

control_variable=control_X.columns
control_feature_weight_name=control_feature_weight.iloc[:,0]
len(control_feature_weight_name)
patient_T1_variable = patient_T1_X.columns
patient_T1_feature_weight_name=patient_T1_feature_weight.iloc[:,0]
len(patient_T1_feature_weight_name)
patient_T2_variable = patient_T2_X.columns
patient_T2_feature_weight_name=patient_T2_feature_weight.iloc[:,0]

for idx, row in control_feature_weight.iterrows():
    name = row['Name']
    value = row['Value']
    if name in control_X.columns:
        control_X[name] = control_X[name] * value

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

from sklearn.manifold import TSNE
import seaborn as sns
import matplotlib.pyplot as plt

# Separate the labels and the data
labels = all_data['label']
data = all_data.drop('label', axis=1)

# Apply t-SNE
tsne = TSNE(n_components=2, random_state=0, perplexity=500, n_iter=300)
transformed_data = tsne.fit_transform(data)


print(len(all_data))
print((len(transformed_data)))

# Convert transformed data back to a DataFrame
tsne_df = pd.DataFrame(transformed_data, columns=['Dimension 1', 'Dimension 2'])
#tsne_df['label'] = labels
tsne_df['label'] = labels.reset_index(drop=True)

# Plotting t-SNE results
plt.figure(figsize=(10, 6))
sns.scatterplot(
    x="Dimension 1", y="Dimension 2",
    hue="label",
    palette=sns.color_palette("hsv", 3),
    data=tsne_df,
    legend="full",
    alpha=0.7
)
plt.title('t-SNE of Microbiome Data')
plt.show()

########

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# 1. Determine the optimal number of clusters using the Elbow Method
inertia = []
range_clusters = range(1,10) # can adjust the range as needed
#all_data
all_data_numeric = all_data.select_dtypes(include=[np.number])
#all_data_numeric
for k in range_clusters:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=15)
    kmeans.fit(all_data_numeric)
    inertia.append(kmeans.inertia_)

plt.plot(range_clusters, inertia, marker='o')
plt.xlabel('Number of clusters')
plt.ylabel('Inertia')
plt.show()

# Based on the elbow point, decide on the optimal k. Let's assume k=3 (change this based on your observation)
optimal_k = 9
# 2. Apply K-means clustering
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=15)
clusters = kmeans.fit_predict(all_data_numeric)

# 3. Apply t-SNE
tsne = TSNE(n_components=2, random_state=42)
tsne_results = tsne.fit_transform(all_data_numeric)

# 4. Visualize the results
plt.figure(figsize=(10,8))
for cluster in range(optimal_k):
    mask = clusters == cluster
    plt.scatter(tsne_results[mask, 0], tsne_results[mask, 1], label=f'Cluster {cluster}')
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], s=200, c='red', marker='X', label='Centroids')
plt.legend()
plt.title('t-SNE with K-means Clusters')
plt.xlabel('t-SNE Component 1')
plt.ylabel('t-SNE Component 2')
plt.show()




########

from sklearn.manifold import TSNE
import seaborn as sns
import matplotlib.pyplot as plt

# Separate the labels and the data
labels = all_data['label']
data = all_data.drop('label', axis=1)

# Apply t-SNE
tsne = TSNE(n_components=2, random_state=0, perplexity=30, n_iter=300)
transformed_data = tsne.fit_transform(data)

# Convert transformed data back to a DataFrame
tsne_df = pd.DataFrame(transformed_data, columns=['Dimension 1', 'Dimension 2'])
tsne_df['label'] = labels

# Plotting t-SNE results
plt.figure(figsize=(10, 6))
sns.scatterplot(
    x="Dimension 1", y="Dimension 2",
    hue="label",
    palette=sns.color_palette("hsv", 3),
    data=tsne_df,
    legend="full",
    alpha=0.7
)
plt.title('t-SNE of Microbiome Data')
plt.show()




########## PLotting######

import pandas as pd
all_names = adjusted_patient_T2_microbiome_values.keys()

df_patient_T1 = pd.DataFrame(adjusted_patient_T1_microbiome_values)
df_patient_T2 = pd.DataFrame(adjusted_patient_T2_microbiome_values)
df_control = pd.DataFrame(adjusted_control_microbiome_values)


df_patient_T1['label'] = 'Patient T1'
df_patient_T2['label'] = 'Patient T2'
df_control['label'] = 'Control'

all_data = pd.concat([df_patient_T1, df_patient_T2, df_control], ignore_index=True)

from sklearn.manifold import TSNE
#from Mult
import matplotlib.pyplot as plt
import seaborn as sns

# Separate the labels and the data
labels = all_data['label']
data = all_data.drop('label', axis=1)

# Perform t-SNE
tsne = TSNE(n_components=2, random_state=0, perplexity=100, init='pca')
transformed_data = tsne.fit_transform(data)

num_unique_labels = len(all_data['label'].unique())

#palette=sns.color_palette("hsv", num_unique_labels)


# Convert the transformed data back to a DataFrame
tsne_df = pd.DataFrame(transformed_data, columns=['Dimension 1', 'Dimension 2'])
tsne_df['label'] = labels

# Plotting
plt.figure(figsize=(10, 6))
sns.scatterplot(
    x="Dimension 1", y="Dimension 2",
    hue="label",
    palette=sns.color_palette("hsv", num_unique_labels),
    data=tsne_df,
    legend="full",
    alpha=0.7
)
plt.title('t-SNE of Microbiome Data')
plt.show()

#########


from sklearn.cluster import KMeans

kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(data)
tsne_df['cluster'] = clusters

plt.figure(figsize=(10, 6))
sns.scatterplot(
    x="Dimension 1", y="Dimension 2",
    hue="cluster",
    palette=sns.color_palette("hsv", 3),  # Adjust this based on your number of clusters
    data=tsne_df,
    legend="full",
    alpha=0.7
)
plt.title('Microbiome Data with K-means Clustering')
plt.show()
print(kmeans.cluster_centers_)
from sklearn.metrics import silhouette_score

score = silhouette_score(data, clusters)
print("Silhouette Score:", score)
###########

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans


labels = all_data['label']
data = all_data.drop('label', axis=1)

# Perform t-SNE
tsne = TSNE(n_components=2, random_state=0, perplexity=30, init='pca') # Reduced perplexity for speed
transformed_data = tsne.fit_transform(data)

# Convert the transformed data back to a DataFrame
tsne_df = pd.DataFrame(transformed_data, columns=['Dimension 1', 'Dimension 2'])
tsne_df['Label'] = labels

# Apply k-means clustering
kmeans = KMeans(n_clusters=3, random_state=0)
clusters = kmeans.fit_predict(data)
#tsne_df['Cluster'] = clusters
data['Cluster'] = clusters
# Set the x-axis and y-axis limits
x_min, x_max = transformed_data[:, 0].min() - 1, transformed_data[:, 0].max() + 1
y_min, y_max = transformed_data[:, 1].min() - 1, transformed_data[:, 1].max() + 1

custom_palette = ['red', 'green', 'orange']
custom_palette_cluster = ['red', 'green', 'blue']

fig, ax = plt.subplots(1, 2, figsize=(15, 6))

# Original labels
sns.scatterplot(data=tsne_df, x='Dimension 1', y='Dimension 2', hue='Label',
                alpha=1, s=24, palette=custom_palette, ax=ax[0])
ax[0].set_xlim(x_min, x_max)
ax[0].set_ylim(y_min, y_max)
ax[0].set_title('t-SNE Original Labels')

# K-means clusters
sns.scatterplot(data=data, x='Dimension 1', y='Dimension 2', hue='Cluster',
                alpha=1, s=24, palette=custom_palette_cluster, ax=ax[1])
ax[1].set_xlim(x_min, x_max)
ax[1].set_ylim(y_min, y_max)
ax[1].set_title(' K-means Clustering')

plt.tight_layout()
plt.show()


#############







###########  ##################

patient_T1_variable = patient_T1_X.columns
patient_T1_feature_weight_name=patient_T1_feature_weight.iloc[:,0]

patient_T2_variable = patient_T2_X.columns
patient_T2_feature_weight_name=patient_T2_feature_weight.iloc[:,0]


for name, weight in patient_T1_feature_weight.items():
    if name in ['Akkermansia', 'Alistipes', 'Anaerostipes', 'Bacteroides', 'Barnesiella', 'Bifidobacterium', 'Blautia',
                'Collinsella', 'Dialister', 'Erysipelatoclostridium', 'Eubacterium', 'Faecalibacterium',
                'Lachnoclostridium', 'Oscillibacter', 'Parabacteroides', 'Prevotella', 'Ruminiclostridium', 'Ruminococcus']:
        control_weight_microbiome.append(weight)
    else:
        control_weight_metabolome.append(weight)

for name, weight in patient_T1_feature_weight.items():
    if name in ['Akkermansia', 'Alistipes', 'Anaerostipes', 'Bacteroides', 'Barnesiella', 'Bifidobacterium', 'Blautia',
                'Collinsella', 'Dialister', 'Erysipelatoclostridium', 'Eubacterium', 'Faecalibacterium',
                'Lachnoclostridium', 'Oscillibacter', 'Parabacteroides', 'Prevotella', 'Ruminiclostridium', 'Ruminococcus']:
        control_value_microbiome.append(weight)
    else:
        control_value_metabolome.append(weight)

############
for name, weight in control_feature_weight.items():
    if name in ['Akkermansia', 'Alistipes', 'Anaerostipes', 'Bacteroides', 'Barnesiella', 'Bifidobacterium', 'Blautia',
                'Collinsella', 'Dialister', 'Erysipelatoclostridium', 'Eubacterium', 'Faecalibacterium',
                'Lachnoclostridium', 'Oscillibacter', 'Parabacteroides', 'Prevotella', 'Ruminiclostridium', 'Ruminococcus']:
        control_weight_microbiome.append(weight)
    else:
        control_weight_metabolome.append(weight)

for name, weight in control_X.items():
    if name in ['Akkermansia', 'Alistipes', 'Anaerostipes', 'Bacteroides', 'Barnesiella', 'Bifidobacterium', 'Blautia',
                'Collinsella', 'Dialister', 'Erysipelatoclostridium', 'Eubacterium', 'Faecalibacterium',
                'Lachnoclostridium', 'Oscillibacter', 'Parabacteroides', 'Prevotella', 'Ruminiclostridium', 'Ruminococcus']:
        control_value_microbiome.append(weight)
    else:
        control_value_metabolome.append(weight)




# Print the resulting lists
#print("Control Microbiome Weights:")
#print(weight_control_microbiome_weight)
#print("\nControl Metabolome Weights:")
#print(control_metabolome_weight)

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
#print("Patient 1 Weight (Microbiome):", patient1_weight_microbiome)
#print("Patient 1 Weight (Metabolome):", patient1_weight_metabolome)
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
#print("Microbiome Weights:")
#print(patient2_weight_microbiome)
#print("\nMetabolome Weights:")
#print(patient2_weight_metabolome)
########################
constant = 1e-10

G1=data_group1.fillna(constant)
GY1=feature_data_1.fillna(constant)

G2=data_group2.fillna(constant)
GY2=feature_data_2.fillna(constant)

G3=data_group3.fillna(constant)
GY3=feature_data_3.fillna(constant)

#GGY1=GY1.drop(columns=['BMI'])
#GGY2=GY2.drop(columns=['BMI'])
#GGY3=GY3.drop(columns=['BMI'])

GGY1 = G1
GGY2 = G2
GGY3 = G3
#len(weight_control_microbiome_weight)
#len(G1)
X1=weight_control_microbiome_weight*G1
Y1=control_metabolome_weight*GGY1
#print(control_metabolome_weight)
#print(patient1_weight_metabolome)
#print(patient2_weight_metabolome)
X2=patient1_weight_microbiome*G2
Y2=patient1_weight_metabolome*GGY2

X3= patient2_weight_microbiome*G3
Y3= patient2_weight_metabolome*GGY3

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


#tsne_result_y.shape
from scipy.spatial import distance
pairwise_distances = distance.cdist(tsne_result_y, tsne_result_y, 'euclidean')
from scipy.spatial.distance import squareform
condensed_distances = squareform(pairwise_distances)
from scipy.cluster.hierarchy import linkage, dendrogram
linkage_matrix = linkage(condensed_distances, method='centroid', metric='euclidean')
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import fcluster
threshold = 3.0  # Adjust this threshold based on the dendrogram
cluster_labels = fcluster(linkage_matrix, threshold, criterion='distance')
dendrogram(linkage_matrix)
plt.show()

from sklearn.cluster import DBSCAN
eps = 0.5  # Adjust this value based on your data
min_samples = 5  # Adjust this value based on your data

dbscan = DBSCAN(eps=eps, min_samples=min_samples, metric='precomputed')
cluster_labels = dbscan.fit_predict(pairwise_distances)

cluster_centers = []
for label in set(cluster_labels):
    cluster_centers.append(np.mean(pairwise_distances[cluster_labels == label], axis=0))

cluster_centers = np.array(cluster_centers)
plt.scatter(cluster_centers[:, 0], cluster_centers[:, 1], marker='x', s=100, c='black', label='Cluster Centers')


#pw_D = pd.DataFrame(pairwise_distances)
#pw_D.head()
#pairwise_distances.shape
# The result is a matrix where pairwise_distances[i, j] represents the distance between point i and point j
# Example: Distance between data points 0 and 1
#distance_0_to_1 = pairwise_distances[0, 1]
# Example: Distance between data points 2 and 3
#distance_2_to_3 = pairwise_distances[2, 3]
#print(distance_0_to_1)
#print(distance_2_to_3)
#print(pairwise_distances[173,173])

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
##############
import numpy as np
from scipy import stats
from scipy.stats import ranksums, wilcoxon, mannwhitneyu, shapiro, ttest_ind

control_group_tsne_1 = result_df_y[result_df_y['Label'] == 'Control group']['t-SNE_1']
patient_T1_tsne_1 = result_df_y[result_df_y['Label'] == '$\mathrm{Patient_{T1}}$']['t-SNE_1']
patient_T2_tsne_2 = result_df_y[result_df_y['Label'] == '$\mathrm{Patient_{T2}}$']['t-SNE_1']

print(control_group_tsne_1)
# Perform a two-sample t-test to compare means

def is_normal(data):
    _, p_value = shapiro(data)
    return p_value > 0.05

if is_normal(control_group_tsne_1) and is_normal(patient_T1_tsne_1):
    t_stat, p_value = stats.ttest_ind(control_group_tsne_1, patient_T1_tsne_1)
    print("Is noraml")
else:
    #t_stat, p_value = stats.ttest_ind(control_group_tsne_1, patient_T1_tsne_1)
    t_stat, p_value = stats.wilcoxon(control_group_tsne_1, patient_T1_tsne_1, alternative='two-sided')
    print("Is not noraml")

if is_normal(control_group_tsne_1) and is_normal(patient_T2_tsne_2):
    t_stat1, p_value1 = stats.ttest_ind(control_group_tsne_1, patient_T2_tsne_2)
    print("Is is noraml")
else:
    #t_stat, p_value = stats.ttest_ind(control_group_tsne_1, patient_T1_tsne_1)
    t_stat1, p_value1 = stats.wilcoxon(control_group_tsne_1, patient_T2_tsne_2, alternative='two-sided')
    print("Is p2 is not noraml")
#t_stat, p_value = stats.ttest_ind(control_group_tsne_1, patient_T1_tsne_1)
#t_stat1, p_value1 = stats.ttest_ind(control_group_tsne_1, patient_T2_tsne_2)
degrees_of_freedom = len(control_group_tsne_1) + len(patient_T1_tsne_1) - 2

# Report the results
print(f'Two-Sample T-Test (t-SNE_1) between Control group and Patient_T1:')
print(f'T-Statistic: {t_stat}')
print(f'P-Value: {p_value}')
print(f'Degrees of Freedom: {degrees_of_freedom}')

plt.figure(figsize=(10,8))
plt.text(-1,-3.2,f't-statistics(Control vs. Patient$T_1$):{t_stat: .4f}', fontsize =13, color='blue')
plt.text(-1,-3.5,f'p-value(Control vs. Patient$T_1$):{p_value: .4f}', fontsize =13, color='blue')
plt.text(-1,1.9,f't-statistics(Control vs. Patient$T_2$):{t_stat1: .6f}', fontsize =13, color='red')
plt.text(-1,1.6,f'p-value(Control vs. Patient$T_2$):{p_value1: .6f}', fontsize =13, color='red')

# t-SNE Plot using Seaborn
#plt.subplot(2, 2, 4)
#sns.swarmplot(data=result_df, x='t-SNE_1', y='t-SNE_2',hue='Label', alpha=0.9, s=5)
sns.scatterplot(data=result_df_y, x='t-SNE_1', y='t-SNE_2', hue='Label', alpha=1, s=24, palette=custom_palette)
plt.title('t-SNE (weighted) Metabolome')
plt.xlim(x_min_t_y, x_max_t_y)
plt.ylim(y_min_t_y, y_max_t_y)

plt.tight_layout()
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/weighted_3groups_metabolome_tSNE.pdf")



################## Quantification ###########################
################

from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

print(len(Y3))

# Assuming you have standardized Y1, Y2, Y3
tsne = TSNE(n_components=2, perplexity=60, random_state=42, init='pca')
tsne_result_y1 = tsne.fit_transform(Y1)
tsne_ = TSNE(n_components=2, perplexity=50, random_state=42, init='pca')
tsne_result_y2 = tsne_.fit_transform(Y2)
tsne_result_y3 = tsne_.fit_transform(Y3)

from sklearn.manifold import TSNE
from scipy.spatial import distance

# Assuming you have already computed Y1_tsne_result, Y2_tsne_result, and Y3_tsne_result

# Calculate centroids of each dataset
centroid_Y1 = tsne_result_y1.mean(axis=0)
centroid_Y2 = tsne_result_y2.mean(axis=0)
centroid_Y3 = tsne_result_y2.mean(axis=0)

# Calculate pairwise distances
distance_Y1_Y2 = distance.euclidean(centroid_Y1, centroid_Y2)
distance_Y1_Y3 = distance.euclidean(centroid_Y1, centroid_Y3)
distance_Y2_Y3 = distance.euclidean(centroid_Y2, centroid_Y3)

# Interpret the distances
print(f"Distance between Y1 and Y2 centroids: {distance_Y1_Y2}")
print(f"Distance between Y1 and Y3 centroids: {distance_Y1_Y3}")
print(f"Distance between Y2 and Y3 centroids: {distance_Y2_Y3}")

from scipy.spatial import distance

distance_Y1_Y2= pd.concat([Y1,centroid_Y2])
# Assuming tsne_result_y contains your t-SNE results in 2D
# Calculate pairwise Euclidean distances between data points
#pairwise_distances = distance.cdist(tsne_result_y, tsne_result_y, 'euclidean')
pairwise_distances = distance.cdist(centroid_Y1, centroid_Y1, 'euclidean')

# The result is a matrix where pairwise_distances[i, j] represents the distance between point i and point j

# Example: Distance between data points 0 and 1
distance_0_to_1 = pairwise_distances[0, 1]

# Example: Distance between data points 2 and 3
distance_2_to_3 = pairwise_distances[2, 3]



#########################  Un-Weighted ########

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


'''
import numpy as np
from scipy import stats

# Example: Compare t-SNE_1 values between Control group and Patient_T1
control_group_tsne_1 = result_df_y[result_df_y['Label'] == 'Control group']['t-SNE_1']
patient_T1_tsne_1 = result_df_y[result_df_y['Label'] == '$\mathrm{Patient_{T1}}$']['t-SNE_1']
patient_T2_tsne_2 = result_df_y[result_df_y['Label'] == '$\mathrm{Patient_{T2}}$']['t-SNE_1']
print(patient_T2_tsne_2)
patient_T21_tsne_21 = result_df_y[result_df_y['Label'] == '$\mathrm{Patient_{T2}}$']['t-SNE_2']
print(patient_T21_tsne_21)
def is_normal(data):
    _, p_value = shapiro(data)
    return p_value > 0.05

if is_normal(control_group_tsne_1) and is_normal(patient_T1_tsne_1):
    t_stat, p_value = stats.ttest_ind(control_group_tsne_1, patient_T1_tsne_1)
    print("Is noraml")
else:
    #t_stat, p_value = stats.ttest_ind(control_group_tsne_1, patient_T1_tsne_1)
    t_stat, p_value = stats.wilcoxon(control_group_tsne_1, patient_T1_tsne_1, alternative='two-sided')
    print("Is not noraml")

if is_normal(control_group_tsne_1) and is_normal(patient_T2_tsne_2):
    t_stat1, p_value1 = stats.ttest_ind(control_group_tsne_1, patient_T2_tsne_2)
    print("Is is noraml")
else:
    #t_stat, p_value = stats.ttest_ind(control_group_tsne_1, patient_T1_tsne_1)
    t_stat1, p_value1 = stats.wilcoxon(control_group_tsne_1, patient_T2_tsne_2, alternative='two-sided')
    print("Is p2 is not noraml")
#t_stat, p_value = stats.ttest_ind(control_group_tsne_1, patient_T1_tsne_1)
#t_stat1, p_value1 = stats.ttest_ind(control_group_tsne_1, patient_T2_tsne_2)
degrees_of_freedom = len(control_group_tsne_1) + len(patient_T1_tsne_1) - 2

# Report the results
print(f'Two-Sample T-Test (t-SNE_1) between Control group and Patient_T1:')
print(f'T-Statistic: {t_stat}')
print(f'P-Value: {p_value}')
print(f'Degrees of Freedom: {degrees_of_freedom}')

plt.figure(figsize=(10,8))
plt.text(-1,-3.2,f't-statistics(Control vs. Patient$T_1$):{t_stat: .4f}', fontsize =13, color='blue')
plt.text(-1,-3.5,f'p-value(Control vs. Patient$T_1$):{p_value: .4f}', fontsize =13, color='blue')
plt.text(-1,1.9,f't-statistics(Control vs. Patient$T_2$):{t_stat1: .6f}', fontsize =13, color='red')
plt.text(-1,1.6,f'p-value(Control vs. Patient$T_2$):{p_value1: .6f}', fontsize =13, color='red')
'''














# Perform a two-sample t-test to compare means
t_stat, p_value = stats.ttest_ind(control_group_tsne_1, patient_T1_tsne_1)
degrees_of_freedom = len(control_group_tsne_1) + len(patient_T1_tsne_1) - 2

# Report the results
print(f'Two-Sample T-Test (t-SNE_1) between Control group and Patient_T1:')
print(f'T-Statistic: {t_stat}')
print(f'P-Value: {p_value}')
print(f'Degrees of Freedom: {degrees_of_freedom}')

'''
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
'''
plt.figure(figsize=(10,8))
plt.text(-2,0.2,f't-statistics:{t_stat: .3f}', fontsize =13, color='blue')
plt.text(-2,-0.1,f'p-value:{p_value: .3f}', fontsize =13, color='blue')
# Your existing code for creating the scatterplot
sns.scatterplot(data=result_df_y, x='t-SNE_1', y='t-SNE_2', hue='Label', alpha=1, s=24, palette=custom_palette)
plt.title('t-SNE (unweighted) Metabolome')
plt.xlim(x_min_t_y, x_max_t_y)
plt.ylim(y_min_t_y, y_max_t_y)
#plt.tight_layout()
plt.show()

#plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/un_weighted_3D_plots_3groups.pdf")
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/unweighted_3groups_metabolome_tSNE.pdf")
