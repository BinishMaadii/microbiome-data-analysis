import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import skopt
from sklearn.manifold import MDS, TSNE
from sklearn.preprocessing import StandardScaler, RobustScaler


#control_X = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Features_ENET_control.csv')
#control_X= pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Features_ENET_CV_control.csv')
control_X = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/k_fold_Features_ENET_control.csv')
#control_feature_weight = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Feature_weights_ENET_control.csv', index_col=False)
#control_feature_weight= pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Feature_weights_ENET_CV_control.csv', index_col=False)
#control_feature_weight = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/k_fold_Feature_weights_ENET_control.csv',index_col=False)
control_feature_weight = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/valid_k_fold_Feature_weights_ENET_control.csv',index_col=False)

#patient_T1_X = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Features_ENET_Patient_T1.csv')

#patient_T1_X = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Features_ENET_CV_patient_T1.csv')
patient_T1_X = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training//k_fold_Features_ENET_Patient_T1.csv')
#patient_T1_feature_weight = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Pateint_T1_Weights_model_ENET_Patient_T1.csv')
#patient_T1_feature_weight = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Feature_weights_ENET_CV_patient_T1.csv')
#patient_T1_feature_weight  = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/k_fold_Pateint_T1_Weights_model_ENET_Patient_T1.csv')
#patient_T1_feature_weight = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/k_fold_Pateint_T1_Weights_model_ENET_Patient_T1.csv')
patient_T1_feature_weight = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/valid_k_fold_Pateint_T1_Weights_model_ENET_Patient_T1.csv')




#patient_T2_X = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Features_ENET_Patient_T2.csv')
patient_T2_X = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/k_fold_Features_ENET_Patient_T2.csv')
#patient_T2_feature_weight = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Weights_model_ENET_Patient_T2.csv')
#patient_T2_feature_weight = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Feature_weights_ENET_CV_patient_T2.csv')
#patient_T2_feature_weight = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/k_fold_Weights_model_ENET_Patient_T2.csv')
patient_T2_feature_weight = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/valid_k_fold_Weights_model_ENET_Patient_T2.csv')



control_variable=control_X.columns
control_feature_weight_name=control_feature_weight.iloc[:,0]

patient_T1_variable = patient_T1_X.columns
patient_T1_feature_weight_name=patient_T1_feature_weight.iloc[:,0]

patient_T2_variable = patient_T2_X.columns
patient_T2_feature_weight_name=patient_T2_feature_weight.iloc[:,0]



'''
for idx, row in control_feature_weight.iterrows():
    name = row['Name']
    value = row['Value']
    if name in control_X.columns:
        control_X[name] = control_X[name] * value

'''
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
'''
for idx, row in control_feature_weight.iterrows():
    name = row['Feature']
    weight = row['Weight']
    if name in microbiome_names:
        control_weight_microbiome[name] = weight
    else:
        control_weight_metabolome[name] = weight
'''
for idx, row in control_feature_weight.iterrows():
    name = row['Feature']
    weight = row['Weight']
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
    name = row['Feature'] # Feature # Name
    weight = row['Weight'] # Weight # Value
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
    name = row['Feature'] # Feature
    weight = row['Weight'] # Weight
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


df_patient_T2_value_metabolome = pd.DataFrame(patient_T2_value_metabolome)
df_patient_T2_value_microbiome = pd.DataFrame(patient_T2_value_microbiome)
# Replace NaN with 0 before applying log10
df_patient_T2_value_microbiome_filled = df_patient_T2_value_microbiome.fillna(0)
df_patient_T2_value_microbiome_log10 = np.log10(df_patient_T2_value_microbiome_filled + 1)

df_patient_T2_value_microbiome_log10 = np.log10(df_patient_T2_value_microbiome+1)

df_control_value_microbiome = np.log10(pd.DataFrame(control_value_microbiome)+1)
df_control_value_metabolome = pd.DataFrame(control_value_metabolome)

df_patient_T1_value_metabolome  = pd.DataFrame(patient_T1_value_metabolome)
df_patient_T1_value_microbiome = np.log10(pd.DataFrame(patient_T1_value_microbiome)+1)

df_patient_T2_value_metabolome.to_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/patient_T2_value_metabolome_ENET_CV_patient_T2.csv", sep='\t' ,index=False)
df_patient_T2_value_microbiome.to_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/patient_T2_value_microbiome_ENET_CV_patient_T2.csv", index=False)

df_control_value_microbiome.to_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/control_value_microbiome ENET_CV_control.csv", sep='\t',index=False)
df_control_value_metabolome.to_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/control_value_metabolite_ENET_CV_control.csv", sep= '\t' , index=False)

df_patient_T1_value_metabolome.to_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/patient_T1_value_metabolome_ENET_CV_patient_T1.csv", sep= '\t' ,index=False)

df_patient_T1_value_microbiome.to_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/patient_T1_value_microbiome_ENET_CV_patient_T1.csv", sep='\t' ,index=False)



########### Multiplying Samples #######
# For control metabolome
weighted_control_metabolome_values = {}
for name, weight in control_weight_metabolome.items():
    values = control_value_metabolome.get(name, [])# Get the values for the name, or an empty list if not found
    #print("control name", name, "metabolome name", control_value_metabolome[name]) # control_value_metabolome.get(name), weight)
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


#############   Weighted Microbiome  Plotting  ##########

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
labels = ['Control Group'] * len(df_control) + ['$\mathrm{Patient_{T_{1}}}$'] * len(df_T1) + ['$\mathrm{Patient_{T_{2}}}$'] * len(df_T2)
tsne_y = TSNE(n_components=2, perplexity=50, random_state=42, init='pca')  # 250 and 300 was also fine
all_data_numeric = all_data.select_dtypes(include=np.number)
tsne_result_y = tsne_y.fit_transform(all_data_numeric)
custom_palette = ['red', 'green', 'orange']
#len(tsne_result_y)
#tsne_result_y
result_df_y = pd.DataFrame({'t-SNE_1': tsne_result_y[:, 0],
                          't-SNE_2': tsne_result_y[:, 1],
                          'Label': labels})
x_min_t_y, x_max_t_y = tsne_result_y[:, 0].min() - 1, tsne_result_y[:, 0].max() + 1
y_min_t_y, y_max_t_y = tsne_result_y[:, 1].min() - 1, tsne_result_y[:, 1].max() + 1

color_map = {
    'Control Group': 'red',
    '$\mathrm{Patient_{T_{1}}}$': 'green',
    '$\mathrm{Patient_{T_{2}}}$': 'orange'
}
plt.figure(figsize=(20,10))
#sns.scatterplot(data=result_df_y, x='t-SNE_1', y='t-SNE_2', hue='Label', alpha=1, s=24, palette=custom_palette)
sns.scatterplot(data=result_df_y, x='t-SNE_1', y='t-SNE_2', hue='Label', hue_order=['Control Group', '$\mathrm{Patient_{T_{1}}}$', '$\mathrm{Patient_{T_{2}}}$'], alpha=1, s=24, palette=color_map)
plt.title('t-SNE (Trained) Microbiome',fontsize =24)
plt.xlim(x_min_t_y, x_max_t_y)
plt.ylim(y_min_t_y, y_max_t_y)
plt.ylabel("t-SNE_2", fontsize = 18)
plt.xlabel("t-SNE_1", fontsize = 18)
plt.tight_layout()
plt.show()
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/valid_Weighted_microbiome_tSNE_50.pdf')
#plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Weighted_microbiome_tSNE_350.png')


##################### Weighted Metabolites Potting ###########

import pandas as pd
# Convert dictionaries to dataframes

#print(weighted_control_metabolome_values)
df_T2 = pd.DataFrame(weighted_patient_T2_metabolome_values)
df_T1 = pd.DataFrame(weighted_patient_T1_metabolome_values)
df_control = pd.DataFrame(weighted_control_metabolome_values)

df_T1=df_T1[df_control.columns]
df_T2 =df_T2[df_control.columns]
#df_T2.columns
# Label the datasets
df_T2['label'] = 'Patient_T2'
df_T1['label'] = 'Patient_T1'
df_control['label'] = 'Control'
import pandas as pd
# Convert dictionaries to dataframes

#print(weighted_control_metabolome_values)
df_T2 = pd.DataFrame(weighted_patient_T2_metabolome_values)
df_T1 = pd.DataFrame(weighted_patient_T1_metabolome_values)
df_control = pd.DataFrame(weighted_control_metabolome_values)

df_T1=df_T1[df_control.columns]
df_T2 =df_T2[df_control.columns]
#df_T2.columns
# Label the datasets
df_T2['label'] = 'Patient_T2'
df_T1['label'] = 'Patient_T1'
df_control['label'] = 'Control'

# Concatenate datasets
df_T2 = df_T2.reset_index(drop=True)
df_T1 = df_T1.reset_index(drop=True)
df_control = df_control.reset_index(drop=True)
all_data = pd.concat([df_control, df_T1, df_T2], axis=0)
#all_data

#constant = 0.00000000001
#all_data=all_data.fillna(constant)

labels = ['Control Group'] * len(df_control) + ['$\mathrm{Patient_{T_{1}}}$'] * len(df_T1) + ['$\mathrm{Patient_{T_{2}}}$'] * len(df_T2)
#tsne_y = TSNE(n_components=2, perplexity=500, random_state=42, init='random')
tsne_y = TSNE(n_components=2, perplexity=5, random_state=42, init='pca')
all_data_numeric = all_data.select_dtypes(include=np.number)
tsne_result_y = tsne_y.fit_transform(all_data_numeric)

custom_palette = ['red', 'green', 'orange']

#len(tsne_result_y)
#tsne_result_y
result_df_y = pd.DataFrame({'t-SNE_1': tsne_result_y[:, 0],
                          't-SNE_2': tsne_result_y[:, 1],
                          'Label': labels})
x_min_t_y, x_max_t_y = tsne_result_y[:, 0].min() - 1, tsne_result_y[:, 0].max() + 1
y_min_t_y, y_max_t_y = tsne_result_y[:, 1].min() - 1, tsne_result_y[:, 1].max() + 1

color_map = {
    'Control Group': 'red',
    '$\mathrm{Patient_{T_{1}}}$': 'green',
    '$\mathrm{Patient_{T_{2}}}$': 'orange'
}
plt.figure(figsize=(12,10))
#sns.scatterplot(data=result_df_y, x='t-SNE_1', y='t-SNE_2', hue='Label', alpha=1, s=24, palette=custom_palette)
sns.scatterplot(data=result_df_y, x='t-SNE_1', y='t-SNE_2', hue='Label', hue_order=['Control Group', '$\mathrm{Patient_{T_{1}}}$', '$\mathrm{Patient_{T_{2}}}$'], alpha=1, s=24, palette=color_map)
plt.title('t-SNE (Trained) Metabolome', fontsize=20)
plt.xlim(x_min_t_y, x_max_t_y)
plt.ylim(y_min_t_y, y_max_t_y)
plt.xlabel('t-SNE_1', fontsize = 16)
plt.ylabel('t-SNE_2', fontsize = 16)
plt.tight_layout()
plt.show()
#plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Weighted_Metabolites_PCA_10.pdf')
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/valid_Weighted_Metabolites_PCA_05.pdf')
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Weighted_Metabolites_PCA_05.pdf')



import pandas as pd
from sklearn.manifold import MDS
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# Reduce dimensions with PCA before applying MDS
pca = PCA(n_components=2)  # Reduce to 50 components or to a level that retains most of the variance
pca_result = pca.fit_transform(all_data_numeric)
# Now apply MDS on the reduced data from PCA
mds = MDS(n_components=2, random_state=42, normalized_stress='auto')
mds_result = mds.fit_transform(pca_result)
# Assuming `all_data_numeric` is already your numeric data ready for MDS
#mds = MDS(n_components=2, random_state=42, normalized_stress='auto')
#mds_result = mds.fit_transform(all_data_numeric)
# Creating a DataFrame for the MDS results
result_df_mds = pd.DataFrame({'MDS_1': mds_result[:, 0],
                              'MDS_2': mds_result[:, 1],
                              'Label': labels})
# Plotting the MDS results
plt.figure(figsize=(12, 10))
sns.scatterplot(data=result_df_mds, x='MDS_1', y='MDS_2', hue='Label', palette=color_map)
plt.title('MDS Metabolome', fontsize=20)
plt.xlabel('MDS_1', fontsize=16)
plt.ylabel('MDS_2', fontsize=16)
plt.legend(title='Label')
plt.tight_layout()
plt.show()




#patient_t2_df = result_df_y[result_df_y['Label'] == '$\mathrm{Patient_{T_{2}}}$']
sampled_data_numeric = all_data_numeric.sample(n=1000, random_state=42)  # Sample 1000 random rows
sampled_labels = [labels[i] for i in sampled_data_numeric.index]  # Get the corresponding labels

# Apply MDS on the sampled data
mds = MDS(n_components=2, random_state=42, normalized_stress='auto')
mds_result = mds.fit_transform(sampled_data_numeric)

# Create a DataFrame for the MDS results
result_df_mds = pd.DataFrame({'MDS_1': mds_result[:, 0],
                              'MDS_2': mds_result[:, 1],
                              'Label': sampled_labels})

color_map = {
    'Control Group': 'red',
    '$\mathrm{Patient_{T_{1}}}$': 'green',
    '$\mathrm{Patient_{T_{2}}}$': 'orange'
}
# Plot the MDS results
plt.figure(figsize=(12, 10))
sns.scatterplot(data=result_df_mds, x='MDS_1', y='MDS_2', hue='Label', palette=color_map)
plt.title('Sampled MDS Metabolome', fontsize=20)
plt.xlabel('MDS_1', fontsize=16)
plt.ylabel('MDS_2', fontsize=16)
plt.legend(title='Label')
plt.tight_layout()
plt.show()






import pandas as pd
from sklearn.manifold import MDS
import seaborn as sns
import matplotlib.pyplot as plt
# Make sure all_data includes the 'label' column before sampling
all_data = pd.concat([df_control, df_T1, df_T2], axis=0).reset_index(drop=True)
#all_data
# Now sample both the numeric data and the labels
sampled_data = all_data.sample(n=500, random_state=42)  # Sample 1000 random rows
sampled_data_numeric = sampled_data.select_dtypes(include=np.number)
sampled_data_numeric.columns
sampled_labels = sampled_data['label'].tolist()  # Get the corresponding labels
# Apply MDS on the sampled numeric data
mds = MDS(n_components=2, random_state=42, normalized_stress='auto')
mds_result = mds.fit_transform(sampled_data_numeric)

# Create a DataFrame for the MDS results
result_df_mds = pd.DataFrame({'MDS_1': mds_result[:, 0],
                              'MDS_2': mds_result[:, 1],
                              'Label': sampled_labels})
color_map = {
    'Control': 'red',  # Use the exact label text used when assigning labels
    'Patient_T1': 'green',
    'Patient_T2': 'orange'
}

patient_t2_data = result_df_mds[result_df_mds['Label'] == 'Patient_T2']
patient_t2_data
patient_t2_mds = patient_t2_data[['MDS_1', 'MDS_2']].values
patient_t2_indices = patient_t2_data.index.tolist()

# Plot the original MDS plot again
plt.figure(figsize=(12, 10))
sns.scatterplot(data=result_df_mds, x='MDS_1', y='MDS_2', hue='Label', palette=color_map, s=50)

# Remove the legend for clarity if you are going to annotate the points
plt.legend([],[], frameon=False)

# Annotate Patient_T2 points on the plot
for i, index in enumerate(patient_t2_indices):
    point_data = result_df_mds.loc[index]
    plt.text(point_data['MDS_1'], point_data['MDS_2'], str(index), horizontalalignment='center', size='small', color='black', weight='semibold')

plt.title('Sampled MDS Metabolome with Patient_T2 Annotations', fontsize=20)
plt.xlabel('MDS_1', fontsize=16)
plt.ylabel('MDS_2', fontsize=16)
plt.tight_layout()

# Now show the plot with annotations
plt.show()


###############
import numpy as np
import pandas as pd
from sklearn.manifold import MDS
import seaborn as sns
import matplotlib.pyplot as plt

# Transpose the dataframes so that features are rows and samples are columns
df_control = df_control.T
df_T1 = df_T1.T
df_T2 = df_T2.T

# Create a 'label' column in each transposed dataframe
df_control['label'] = 'Control'
df_T1['label'] = 'Patient_T1'
df_T2['label'] = 'Patient_T2'

# Concatenate the transposed dataframes
all_data = pd.concat([df_control, df_T1, df_T2])
# Check if there are any numeric columns
if not all_data.select_dtypes(include=[np.number]).columns.tolist():
    raise ValueError("No numeric columns found in the data")
# Sample the data
sampled_data = all_data.sample(n=27, random_state=42)

# Separate the numeric data for MDS
sampled_data_numeric = sampled_data.select_dtypes(include=[np.number])
sampled_labels = sampled_data['label']
# Apply MDS on the sampled numeric data
mds = MDS(n_components=2, random_state=42, normalized_stress='auto')
mds_result = mds.fit_transform(sampled_data_numeric)

# Create a DataFrame for the MDS results
result_df_mds = pd.DataFrame({
    'MDS_1': mds_result[:, 0],
    'MDS_2': mds_result[:, 1],
    'Label': sampled_labels
})
# Define the color map
color_map = {
    'Control': 'red',
    'Patient_T1': 'green',
    'Patient_T2': 'orange'
}
# Plot the MDS results
plt.figure(figsize=(12, 10))
scatter = sns.scatterplot(
    data=result_df_mds, x='MDS_1', y='MDS_2', hue='Label', palette=color_map, s=50)

# Annotate the plot with the feature names from the index
for _, row in result_df_mds.iterrows():
    if row['Label'] == 'Patient_T2':  # We only annotate 'Patient_T2'
        plt.text(row['MDS_1'], row['MDS_2'], row.name, horizontalalignment='center', size='small', color='black', weight='semibold')

plt.title('Sampled MDS Metabolome with Patient_T2 Annotations', fontsize=20)
plt.xlabel('MDS_1', fontsize=16)
plt.ylabel('MDS_2', fontsize=16)
plt.legend(title='Label')
plt.tight_layout()
# Show the plot with annotations
plt.show()










plt.figure(figsize=(12, 10))
scatter = sns.scatterplot(data=result_df_mds, x='MDS_1', y='MDS_2', hue='Label', palette=color_map)
plt.title('Sampled MDS Metabolome', fontsize=20)
plt.xlabel('MDS_1', fontsize=16)
plt.ylabel('MDS_2', fontsize=16)
plt.legend(title='Label')
plt.tight_layout()
# Annotating the points corresponding to 'Patient_T2'
for i in range(len(result_df_mds)):
    if result_df_mds.iloc[i]['Label'] == 'Patient_T2':
        plt.annotate(result_df_mds.iloc[i].name,  # This could be an identifier from your DataFrame
                     (result_df_mds.iloc[i]['MDS_1'], result_df_mds.iloc[i]['MDS_2']),
                     textcoords="offset points",  # how to position the text
                     xytext=(0,10),  # distance from text to points (x,y)
                     ha='center')  # horizontal alignment can be left, right or center

plt.show()





############### Unweighted Microbiome Plotting ###############

import pandas as pd
# Convert dictionaries to dataframes
df_T2 = pd.DataFrame(patient_T2_value_microbiome)
df_T1 = pd.DataFrame(patient_T1_value_microbiome)
df_control = pd.DataFrame(control_value_microbiome)

# Label the datasets
df_T2['label'] = 'Patient_T2'
df_T1['label'] = 'Patient_T1'
df_control['label'] = 'Control'

# Concatenate datasets
df_T2 = df_T2.reset_index(drop=True)
df_T1 = df_T1.reset_index(drop=True)
df_control = df_control.reset_index(drop=True)
all_data = pd.concat([df_control, df_T1, df_T2], axis=0)
labels = ['Control Group'] * len(df_control) + ['$\mathrm{Patient_{T_{1}}}$'] * len(df_T1) + ['$\mathrm{Patient_{T_{2}}}$'] * len(df_T2)
#tsne_y = TSNE(n_components=2, perplexity=500, random_state=42, init='pca', learning_rate=1500)
#tsne_y = TSNE(n_components=2, perplexity=350, random_state=42, init='random')
tsne_y = TSNE(n_components=2, perplexity=50, random_state=42, init='pca')
all_data_numeric = all_data.select_dtypes(include=np.number)
tsne_result_y = tsne_y.fit_transform(all_data_numeric)

custom_palette = ['red', 'green', 'orange']

#len(tsne_result_y)
#tsne_result_y
result_df_y = pd.DataFrame({'t-SNE_1': tsne_result_y[:, 0],
                          't-SNE_2': tsne_result_y[:, 1],
                          'Label': labels})
x_min_t_y, x_max_t_y = tsne_result_y[:, 0].min() - 1, tsne_result_y[:, 0].max() + 1
y_min_t_y, y_max_t_y = tsne_result_y[:, 1].min() - 1, tsne_result_y[:, 1].max() + 1

color_map = {
    'Control Group': 'red',
    '$\mathrm{Patient_{T_{1}}}$': 'green',
    '$\mathrm{Patient_{T_{2}}}$': 'orange'
}
plt.figure(figsize=(12,10))
#sns.scatterplot(data=result_df_y, x='t-SNE_1', y='t-SNE_2', hue='Label', alpha=1, s=24, palette=custom_palette)
sns.scatterplot(data=result_df_y, x='t-SNE_1', y='t-SNE_2', hue='Label', hue_order=['Control Group', '$\mathrm{Patient_{T_{1}}}$', '$\mathrm{Patient_{T_{2}}}$'], alpha=1, s=24, palette=color_map)
plt.title('t-SNE (un-Trained) Microbiome', fontsize =24)
plt.xlim(x_min_t_y, x_max_t_y)
plt.ylim(y_min_t_y, y_max_t_y)
plt.ylabel('t-SNE_2', fontsize = 18)
plt.xlabel('t-SNE_1',fontsize = 18)
plt.tight_layout()
plt.show()
#plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Unweighted_microbiome_PCA_100.png')
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/valid_Unweighted_microbiome_PCA_50.pdf')
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Unweighted_microbiome_PCA_50.pdf')





############### Unweighted Metabolite Plotting ###############

import pandas as pd
# Convert dictionaries to dataframes
df_T2 = pd.DataFrame(patient_T2_value_metabolome)
df_T1 = pd.DataFrame(patient_T1_value_metabolome)
df_control = pd.DataFrame(control_value_metabolome)
print(df_control)

# Label the datasets
df_T2['label'] = 'Patient_T2'
df_T1['label'] = 'Patient_T1'
df_control['label'] = 'Control'

# Concatenate datasets
df_T2 = df_T2.reset_index(drop=True)
df_T1 = df_T1.reset_index(drop=True)
df_control = df_control.reset_index(drop=True)
all_data = pd.concat([df_control, df_T1, df_T2], axis=0)
#all_data
constant = 0.00000000001
all_data=all_data.fillna(constant)
#all_data
labels = ['Control Group'] * len(df_control) + ['$\mathrm{Patient_{T_{1}}}$'] * len(df_T1) + ['$\mathrm{Patient_{T_{2}}}$'] * len(df_T2)
#tsne_y = TSNE(n_components=2, perplexity=500, random_state=42, init='pca', learning_rate=1500)
#tsne_y = TSNE(n_components=2, perplexity=400, random_state=42, init='random')
tsne_y = TSNE(n_components=2, perplexity=5, random_state=42, init='pca')
all_data_numeric = all_data.select_dtypes(include=np.number)
tsne_result_y = tsne_y.fit_transform(all_data_numeric)

custom_palette = ['red', 'green', 'orange']

#len(tsne_result_y)
#tsne_result_y
result_df_y = pd.DataFrame({'t-SNE_1': tsne_result_y[:, 0],
                          't-SNE_2': tsne_result_y[:, 1],
                          'Label': labels})
x_min_t_y, x_max_t_y = tsne_result_y[:, 0].min() - 1, tsne_result_y[:, 0].max() + 1
y_min_t_y, y_max_t_y = tsne_result_y[:, 1].min() - 1, tsne_result_y[:, 1].max() + 1

color_map = {
    'Control Group': 'red',
    '$\mathrm{Patient_{T_{1}}}$': 'green',
    '$\mathrm{Patient_{T_{2}}}$': 'orange'
}
plt.figure(figsize=(12,10))
#sns.scatterplot(data=result_df_y, x='t-SNE_1', y='t-SNE_2', hue='Label', alpha=1, s=24, palette=custom_palette)
sns.scatterplot(data=result_df_y, x='t-SNE_1', y='t-SNE_2', hue='Label', hue_order=['Control Group', '$\mathrm{Patient_{T_{1}}}$', '$\mathrm{Patient_{T_{2}}}$'], alpha=1, s=24, palette=color_map)
plt.title('t-SNE (un-Trained) Metabolome', fontsize = 24)
plt.xlim(x_min_t_y, x_max_t_y)
plt.xlabel("t-SNE_1", fontsize = 18)
plt.ylim(y_min_t_y, y_max_t_y)
plt.ylabel('t-SNE_2', fontsize = 18)
plt.tight_layout()
plt.show()
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/valid_Unweighted_metabolites_PCA_05.pdf')
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Unweighted_metabolites_PCA_05.pdf')
#plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Unweighted_metabolites_PCA_10.pdf')



############### Quantification  ##############


unweighted_df_T2_microbiome = pd.DataFrame(patient_T2_value_microbiome)
unweighted_df_T1_microbiome = pd.DataFrame(patient_T1_value_microbiome)
unweighted_df_control_microbiome = pd.DataFrame(control_value_microbiome)


unweighted_df_T2_metabolome = pd.DataFrame(patient_T2_value_metabolome)
unweighted_df_T1_metabolome = pd.DataFrame(patient_T1_value_metabolome)
unweighted_df_control_metabolome = pd.DataFrame(control_value_metabolome)

#len(patient_T2_value_metabolome)


weighted_df_T2_metabolome = pd.DataFrame(weighted_patient_T2_metabolome_values)
weighted_df_T1_metabolome = pd.DataFrame(weighted_patient_T1_metabolome_values)
weighted_df_control_metabolome = pd.DataFrame(weighted_control_metabolome_values)


weighted_df_T2_microbiome = pd.DataFrame(weighted_patient_T2_microbiome_values)
weighted_df_T1_microbiome = pd.DataFrame(weighted_patient_T1_microbiome_values)
weighted_df_control_microbiome = pd.DataFrame(weighted_control_microbiome_values)


weighted_metabolome_microbiome_control = pd.concat([weighted_df_control_metabolome, weighted_df_control_microbiome], axis=1)
weighted_metabolome_microbiome_patient_T1 = pd.concat([weighted_df_T1_metabolome, weighted_df_T1_microbiome], axis=1)
weighted_metabolome_microbiome_patient_T2 = pd.concat([weighted_df_T2_metabolome ,weighted_df_T2_microbiome], axis=1)


#X= weighted_metabolome_microbiome_control
#Y= weighted_metabolome_microbiome_patient_T2


#########
import matplotlib.pyplot as plt
plt.rcParams['text.usetex'] = True
text1 = r'$\text{Matrix norm control and } T_2$'
text2 = r'$\text{Matrix norm control and } T_1$'
plt.figure()
plt.plot([0,1], [0,1]) # dummy plot
plt.title(text1)
plt.xlabel(text2)
plt.show()


import matplotlib.pyplot as plt

plt.rcParams['text.usetex'] = True
plt.rcParams["text.latex.preamble"] = r"\usepackage{amsmath}"
text1 = r'$\text{Matrix norm control and } T_2$'
text2 = r'$\text{Matrix norm control and } T_1$'
plt.figure()
plt.plot([0,1], [0,1]) # dummy plot
plt.title(text1)
plt.xlabel(text2)
plt.show()



########  The calculation for Gamma for datasets ########
# Assuming you have already read these datasets into pandas dataframes
datasets = {
    'weighted_df_control_metabolome': weighted_df_control_metabolome,
    'weighted_df_T1_metabolome': weighted_df_T1_metabolome,
    'weighted_df_T2_metabolome': weighted_df_T2_metabolome,
    'weighted_df_control_microbiome': weighted_df_control_microbiome,
    'weighted_df_T1_microbiome': weighted_df_T1_microbiome,
    'weighted_df_T2_microbiome': weighted_df_T2_microbiome,
    'unweighted_df_control_metabolome': unweighted_df_control_metabolome,
    'unweighted_df_T1_metabolome': unweighted_df_T1_metabolome,
    'unweighted_df_T2_metabolome': unweighted_df_T2_metabolome,
    'unweighted_df_control_microbiome': unweighted_df_control_microbiome,
    'unweighted_df_T1_microbiome': unweighted_df_T1_microbiome,
    'unweighted_df_T2_microbiome': unweighted_df_T2_microbiome,
}
pairs = [
    ('weighted_df_control_metabolome', 'weighted_df_T1_metabolome'),  #  gamma 0.6872244565316409
    ('weighted_df_control_metabolome', 'weighted_df_T2_metabolome'),   #  gamma 0.08170809198120636
    ('weighted_df_control_microbiome', 'weighted_df_T1_microbiome'),   # gamma 0.34848852917212014
    ('weighted_df_control_microbiome', 'weighted_df_T2_microbiome'),    # gamma  0.2237128493344109
    ('unweighted_df_control_metabolome', 'unweighted_df_T1_metabolome'), # gamma 0.0671131853950317
    ('unweighted_df_control_metabolome', 'unweighted_df_T2_metabolome'),  # gamma 0.021698356286811615
    ('unweighted_df_control_microbiome', 'unweighted_df_T1_microbiome'),  #  gamma 0.03012942254855362
    ('unweighted_df_control_microbiome', 'unweighted_df_T2_microbiome')   # gamma 0.016114756306931967
]
#print(weighted_df_T1_metabolome)
#print(weighted_df_control_metabolome)
#print(weighted_df_T2_metabolome)
def compute_gamma(X, Y):
    Y = Y[X.columns]
    combined_data = pd.concat([X, Y], ignore_index=True).values
    pairwise_distances = np.linalg.norm(combined_data[:, np.newaxis] - combined_data, axis=2)
    np.fill_diagonal(pairwise_distances, np.nan)
    median_distance = np.nanmedian(pairwise_distances) # this nan-median is to ignore nan values.
    #median_distance = np.median(pairwise_distances)
    gamma = 1 / (2 * median_distance**2)
    return gamma
gammas = {}
for pair in pairs:
    X_name, Y_name = pair
    gamma_value = compute_gamma(datasets[X_name], datasets[Y_name])
    gammas[pair] = gamma_value
    print(f"Gamma for {X_name} and {Y_name}: {gamma_value}")



####### heuristic approach  for Unwieghted sampels ##########



datasets = {
#    'weighted_df_control_metabolome': weighted_df_control_metabolome,
#    'weighted_df_T1_metabolome': weighted_df_T1_metabolome,
#    'weighted_df_T2_metabolome': weighted_df_T2_metabolome,
#    'weighted_df_control_microbiome': weighted_df_control_microbiome,
#    'weighted_df_T1_microbiome': weighted_df_T1_microbiome,
#    'weighted_df_T2_microbiome': weighted_df_T2_microbiome,
    'unweighted_df_control_metabolome': unweighted_df_control_metabolome,
    'unweighted_df_T1_metabolome': unweighted_df_T1_metabolome,
    'unweighted_df_T2_metabolome': unweighted_df_T2_metabolome,
    'unweighted_df_control_microbiome': unweighted_df_control_microbiome,
    'unweighted_df_T1_microbiome': unweighted_df_T1_microbiome,
    'unweighted_df_T2_microbiome': unweighted_df_T2_microbiome,
}
pairs = [
#    ('weighted_df_control_metabolome', 'weighted_df_T1_metabolome'),  #  gamma 0.6872244565316409
#    ('weighted_df_control_metabolome', 'weighted_df_T2_metabolome'),   #  gamma 0.08170809198120636
#    ('weighted_df_control_microbiome', 'weighted_df_T1_microbiome'),   # gamma 0.34848852917212014
#    ('weighted_df_control_microbiome', 'weighted_df_T2_microbiome'),    # gamma  0.2237128493344109
    ('unweighted_df_control_metabolome', 'unweighted_df_T1_metabolome'), # gamma 0.0671131853950317
    ('unweighted_df_control_metabolome', 'unweighted_df_T2_metabolome'),  # gamma 0.021698356286811615
    ('unweighted_df_control_microbiome', 'unweighted_df_T1_microbiome'),  #  gamma 0.03012942254855362
    ('unweighted_df_control_microbiome', 'unweighted_df_T2_microbiome')   # gamma 0.016114756306931967
]
#print(weighted_df_T1_metabolome)
#print(weighted_df_control_metabolome)
#print(weighted_df_T2_metabolome)
def compute_gamma(X, Y):
    Y = Y[X.columns]
    combined_data = pd.concat([X, Y], ignore_index=True).values
    pairwise_distances = np.linalg.norm(combined_data[:, np.newaxis] - combined_data, axis=2)
    np.fill_diagonal(pairwise_distances, np.nan)
    median_distance = np.nanmedian(pairwise_distances) # this nan-median is to ignore nan values.
    #median_distance = np.median(pairwise_distances)
    gamma = 1 / (2 * median_distance**2)
    return gamma
gammas = {}
for pair in pairs:
    X_name, Y_name = pair
    gamma_value = compute_gamma(datasets[X_name], datasets[Y_name])
    gammas[pair] = gamma_value
    print(f"Gamma for {X_name} and {Y_name}: {gamma_value}")









############ Mean  Gamma ##############

datasets = {
    'weighted_df_control_metabolome': weighted_df_control_metabolome,
    'weighted_df_T1_metabolome': weighted_df_T1_metabolome,
    'weighted_df_T2_metabolome': weighted_df_T2_metabolome,
    'weighted_df_control_microbiome': weighted_df_control_microbiome,
    'weighted_df_T1_microbiome': weighted_df_T1_microbiome,
    'weighted_df_T2_microbiome': weighted_df_T2_microbiome,
    'unweighted_df_control_metabolome': unweighted_df_control_metabolome,
    'unweighted_df_T1_metabolome': unweighted_df_T1_metabolome,
    'unweighted_df_T2_metabolome': unweighted_df_T2_metabolome,
    'unweighted_df_control_microbiome': unweighted_df_control_microbiome,
    'unweighted_df_T1_microbiome': unweighted_df_T1_microbiome,
    'unweighted_df_T2_microbiome': unweighted_df_T2_microbiome,
}
pairs = [
    ('weighted_df_control_metabolome', 'weighted_df_T1_metabolome'),  #  gamma 0.6872244565316409
    ('weighted_df_control_metabolome', 'weighted_df_T2_metabolome'),   #  gamma 0.08170809198120636
    ('weighted_df_control_microbiome', 'weighted_df_T1_microbiome'),   # gamma 0.34848852917212014
    ('weighted_df_control_microbiome', 'weighted_df_T2_microbiome'),    # gamma  0.2237128493344109
    ('unweighted_df_control_metabolome', 'unweighted_df_T1_metabolome'), # gamma 0.0671131853950317
    ('unweighted_df_control_metabolome', 'unweighted_df_T2_metabolome'),  # gamma 0.021698356286811615
    ('unweighted_df_control_microbiome', 'unweighted_df_T1_microbiome'),  #  gamma 0.03012942254855362
    ('unweighted_df_control_microbiome', 'unweighted_df_T2_microbiome')   # gamma 0.016114756306931967
]

def compute_gamma(X, Y):
    Y = Y[X.columns]
    combined_data = pd.concat([X, Y], ignore_index=True).values
    pairwise_distances = np.linalg.norm(combined_data[:, np.newaxis] - combined_data, axis=2)
    np.fill_diagonal(pairwise_distances, np.nan)
    mean_distance = np.nanmean(pairwise_distances) # this nan-median is to ignore nan values.
    #median_distance = np.median(pairwise_distances)
    gamma = 1 / (2 * mean_distance**2)
    return gamma
gammas = {}
for pair in pairs:
    X_name, Y_name = pair
    gamma_value = compute_gamma(datasets[X_name], datasets[Y_name])
    gammas[pair] = gamma_value
    print(f"Gamma from Mean for {X_name} and {Y_name}: {gamma_value}")


####################  SVM STARTS Here  ##################
M1 = np.array([[1, 5, 6],
               [3, 9, 10]])

M2 = np.array([[11, 15, 6],
               [13, 9, 2]])

MT_1 = M1.T
MT_2 = M2.T

MT_1
######  Metabolome Control and Patient T1



import skopt
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import  train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.pipeline import make_pipeline
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('svm', SVC())
])
# Define the parameter grid to search
parameter_grid = {
    #'svm__C': [80,85,90,95,100,105,110,120],  # Example values
    # 'svm__gamma': [0.05,0.055,0.056,0.057,0.058,0.059,0.06, 0.065 ,0.07],
    #'svm__gamma': [0.001, 0.002, 0.004, 0.01, 0.05, 0.06, 0.07,0.08 ,0.09, 1],
    # 'svm__C': [20,25,30,35,40],
    # 'svm__gamma': [0.001,0.005,0.01,0.02],
    'svm__C': np.logspace(np.log10(40), np.log10(100), num=60),
    'svm__gamma': ['auto', 'scale'],
    #'svm__gamma': skopt.space.Categorical(['scale', 'auto']),
    #'svm__gamma_numeric': skopt.space.Real(0.1, 1, prior='log-uniform', base=10),
    #'svm__gamma': ['scale', 'auto'] + list(np.logspace(np.log10(0.1), np.log10(1), num=500).astype(float)),
    'svm__kernel': ['rbf']
}
weighted_df_T1_metabolome = weighted_df_T1_metabolome[weighted_df_control_metabolome.columns]

# Combine the two datasets and create labels
X = pd.concat([weighted_df_control_metabolome, weighted_df_T1_metabolome], ignore_index=True)
y = [0]*len(weighted_df_control_metabolome) + [1]*len(weighted_df_T1_metabolome)  # 0 for control, 1 for T1
# Split the combined dataset into training and testing sets
X_main, X_val, y_main, y_val = train_test_split(X, y, test_size=0.2, random_state=42) # it is 0.2
X_train, X_test, y_train, y_test = train_test_split(X_main, y_main, test_size=0.2, random_state=42) # 0.2
#grid_search = GridSearchCV(pipeline, parameter_grid, cv=5, verbose=2)
grid_search= skopt.BayesSearchCV(pipeline, parameter_grid, cv=5, verbose=1, n_iter=100)
grid_search.fit(X_train,y_train)
print("Metabolome Control and Patient at T1",grid_search.best_estimator_)

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
# Use the best estimator found by the grid search on the test data
best_estimator = grid_search.best_estimator_
y_pred = best_estimator.predict(X_test)
# Calculate various performance metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
#conf_matrix = confusion_matrix(y_test, y_pred)

print(f'Accuracy: {accuracy}')
print(f'Precision: {precision}')
print(f'Recall: {recall}')
print(f'F1 Score: {f1}')
#print(f'Confusion Matrix:\n{conf_matrix}')

#{'svm__C': 1.0, 'svm__gamma': 0.003956850068054569, 'svm__kernel': 'rbf'}

from sklearn.model_selection import cross_validate
scoring = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']
scores = cross_validate(SVC(C=1, gamma=0.003,kernel='rbf', random_state=42), X_val, y_val, scoring=scoring, cv=5)
print("Cross-validation scores:")
for metric_name in scores.keys():
    print(metric_name, "mean :", scores[metric_name].mean())
    #print(metric_name, "std  :", scores[metric_name].std())


######## Metabolite  control and Patient T2

import skopt
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import  train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.pipeline import make_pipeline
pipeline = Pipeline([
    #('scaler', StandardScaler()),
    ('svm', SVC())
])

# Define the parameter grid to search
parameter_grid = {
    #'svm__C': [80,85,90,95,100,105,110,120],  # Example values
    # 'svm__gamma': [0.05,0.055,0.056,0.057,0.058,0.059,0.06, 0.065 ,0.07],
    #'svm__gamma': [0.001, 0.002, 0.004, 0.01, 0.05, 0.06, 0.07,0.08 ,0.09, 1],
    # 'svm__C': [20,25,30,35,40],
    # 'svm__gamma': [0.001,0.005,0.01,0.02],
    'svm__C': np.logspace(np.log10(1), np.log10(50), num=50),
    'svm__gamma': np.logspace(np.log10(0.1), np.log10(1), num=500),
    'svm__kernel': ['rbf']
}

weighted_df_T2_metabolome = weighted_df_T2_metabolome[weighted_df_control_metabolome.columns]
# Combine the two datasets and create labels
X = pd.concat([weighted_df_control_metabolome, weighted_df_T2_metabolome], ignore_index=True)
y = [0]*len(weighted_df_control_metabolome) + [1]*len(weighted_df_T2_metabolome)  # 0 for control, 1 for T1
# Split the combined dataset into training and testing sets
X_main, X_val, y_main, y_val = train_test_split(X, y, test_size=0.2, random_state=42) # it is 0.2
X_train, X_test, y_train, y_test = train_test_split(X_main, y_main, test_size=0.2, random_state=42) # 0.2
#grid_search = GridSearchCV(pipeline, parameter_grid, cv=5, verbose=2)
grid_search = skopt.BayesSearchCV(pipeline, parameter_grid, cv=5,verbose=1, n_iter=100)
grid_search.fit(X_train,y_train)
print("Metabolome Control and Patient at T2" , grid_search.best_estimator_)


from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
# Use the best estimator found by the grid search on the test data
best_estimator = grid_search.best_estimator_
y_pred = best_estimator.predict(X_test)
# Calculate various performance metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
#conf_matrix = confusion_matrix(y_test, y_pred)

print(f'Accuracy: {accuracy}')
print(f'Precision: {precision}')
print(f'Recall: {recall}')
print(f'F1 Score: {f1}')

############# Microbiome  control and Patient at T1 ####


import skopt
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import  train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.pipeline import make_pipeline
pipeline = Pipeline([
    #('scaler', StandardScaler()),
    ('svm', SVC())
])
# Define the parameter grid to search
parameter_grid = {
    'svm__C': np.logspace(np.log10(1), np.log10(50), num=50),
    'svm__gamma': np.logspace(np.log10(0.1), np.log10(1), num=500),
    'svm__kernel': ['rbf']
}
weighted_df_T1_microbiome = weighted_df_T1_microbiome[weighted_df_control_microbiome.columns]
# Combine the two datasets and create labels
X = pd.concat([weighted_df_control_microbiome, weighted_df_T1_microbiome], ignore_index=True)
y = [0]*len(weighted_df_control_microbiome) + [1]*len(weighted_df_T1_microbiome)  # 0 for control, 1 for T1
# Split the combined dataset into training and testing sets
X_main, X_val, y_main, y_val = train_test_split(X, y, test_size=0.2, random_state=42) # it is 0.2
X_train, X_test, y_train, y_test = train_test_split(X_main, y_main, test_size=0.2, random_state=42) # 0.2
#grid_search = GridSearchCV(pipeline, parameter_grid, cv=5, verbose=2, n_jobs=-1)
grid_search = skopt.BayesSearchCV(pipeline, parameter_grid, cv=5,verbose=1, n_iter=100)
grid_search.fit(X_train,y_train)
print(" Microbiome Control and Patient at T1 ", grid_search.best_estimator_)


from sklearn.model_selection import cross_validate
scoring = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']
scores = cross_validate(SVC(C=3.05, gamma=1,kernel='rbf', random_state=42), X_val, y_val, scoring=scoring, cv=10)
print("Cross-validation scores for second Pair:")
for metric_name in scores.keys():
    print(metric_name, "mean :", scores[metric_name].mean())


############# Microbiome  control and Patient at T2 ####

import skopt
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import  train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.pipeline import make_pipeline
pipeline = Pipeline([
    #('scaler', StandardScaler()),
    ('svm', SVC())
])
# Define the parameter grid to search
parameter_grid = {
    'svm__C': np.logspace(np.log10(1), np.log10(10), num=50),
    'svm__gamma': np.logspace(np.log10(0.1), np.log10(1), num=500),
    'svm__kernel': ['rbf']
}
weighted_df_T2_microbiome = weighted_df_T2_microbiome[weighted_df_control_microbiome.columns]
# Combine the two datasets and create labels
X = pd.concat([weighted_df_control_microbiome, weighted_df_T2_microbiome], ignore_index=True)
y = [0]*len(weighted_df_control_microbiome) + [1]*len(weighted_df_T2_microbiome)  # 0 for control, 1 for T1
# Split the combined dataset into training and testing sets
X_main, X_val, y_main, y_val = train_test_split(X, y, test_size=0.2, random_state=42) # it is 0.2
X_train, X_test, y_train, y_test = train_test_split(X_main, y_main, test_size=0.2, random_state=42) # 0.2
grid_search= skopt.BayesSearchCV(pipeline, parameter_grid, cv=5, verbose=1, n_iter=100)
#grid_search = GridSearchCV(pipeline, parameter_grid, cv=5, verbose=2, n_jobs=-1)
grid_search.fit(X_train,y_train)
print(" Microbiome Control and Patient at T2 ", grid_search.best_estimator_)


from sklearn.model_selection import cross_validate
scoring = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']
scores = cross_validate(SVC(C=3.05, gamma=1,kernel='rbf', random_state=42), X_val, y_val, scoring=scoring, cv=10)
print("Cross-validation scores for second Pair:")
for metric_name in scores.keys():
    print(metric_name, "mean :", scores[metric_name].mean())


##################  SVM Ends here  ##################
from sklearn.metrics.pairwise import rbf_kernel
kernel_matrix_between = rbf_kernel(weighted_df_control_metabolome, weighted_df_T1_metabolome, gamma=0.1)
kernel_matrix_between
'''
pairs = [
    ('weighted_df_control_metabolome', 'weighted_df_T1_metabolome', 0.7017534210053041),
    ('weighted_df_control_metabolome', 'weighted_df_T2_metabolome', 0.11151340082619032),
    ('weighted_df_control_microbiome', 'weighted_df_T1_microbiome', 0.38183819343553016),
    ('weighted_df_control_microbiome', 'weighted_df_T2_microbiome', 0.24896528549400243),
    ('unweighted_df_control_metabolome', 'unweighted_df_T1_metabolome', 0.06483319944485555),
    ('unweighted_df_control_metabolome', 'unweighted_df_T2_metabolome', 0.021446011098976002),
    ('unweighted_df_control_microbiome', 'unweighted_df_T1_microbiome', 0.029330369720069003),
    ('unweighted_df_control_microbiome', 'unweighted_df_T2_microbiome', 0.015902863014648685)
]
'''
### With validation Sample
pairs = [
    ('weighted_df_control_metabolome', 'weighted_df_T1_metabolome', 0.6102280901823561),
    ('weighted_df_control_metabolome', 'weighted_df_T2_metabolome', 0.19007726016268892),
    ('weighted_df_control_microbiome', 'weighted_df_T1_microbiome', 0.29540876634216356),
    ('weighted_df_control_microbiome', 'weighted_df_T2_microbiome', 0.22786632200643175),
    ('unweighted_df_control_metabolome', 'unweighted_df_T1_metabolome', 0.0771410679195509),
    ('unweighted_df_control_metabolome', 'unweighted_df_T2_metabolome', 0.02413171706411032),
    ('unweighted_df_control_microbiome', 'unweighted_df_T1_microbiome', 0.029297777126265283),
    ('unweighted_df_control_microbiome', 'unweighted_df_T2_microbiome', 0.015893312960014876)
]

import numpy as np
def rbf_kernel(x, y, gamma):
    distance = np.linalg.norm(x - y) ** 2
    #print("distance is = ",distance)
    return np.exp(-gamma * distance)

weighted_df_control_metabolome = weighted_df_control_metabolome.reindex(sorted(weighted_df_control_metabolome.columns), axis=1)
weighted_df_T2_metabolome = weighted_df_T2_metabolome.reindex(sorted(weighted_df_T2_metabolome.columns), axis=1)
weighted_df_T1_metabolome = weighted_df_T1_metabolome.reindex(sorted(weighted_df_T1_metabolome.columns), axis=1)

df_aligned_weighted_df_T1_metabolome = weighted_df_T1_metabolome[weighted_df_control_metabolome.columns]
df_aligned_weighted_df_T2_metabolome = weighted_df_T2_metabolome[weighted_df_control_metabolome.columns]

for column_name in weighted_df_control_metabolome.columns:
    #similarity = rbf_kernel(weighted_df_control_metabolome[column_name].values, weighted_df_T1_metabolome[column_name].values, gamma=0.07)
    similarity = rbf_kernel(df_aligned_weighted_df_T1_metabolome[column_name].values, weighted_df_control_metabolome[column_name].values, gamma=0.0001)
    #print(f"Radial basis between control and and T1 between {column_name}")
    print(f"Radial basis between control and and T1 between {column_name} is: {similarity}")

for column_name in weighted_df_control_metabolome.columns:
    similarity = rbf_kernel(df_aligned_weighted_df_T2_metabolome[column_name].values, weighted_df_control_metabolome[column_name].values, gamma=0.00001)
    print(f"Radial basis between control and and T2 between {column_name} is: {similarity}")


df_aligned_weighted_df_T1_microbiome = weighted_df_T1_microbiome[weighted_df_control_microbiome.columns]
df_aligned_weighted_df_T2_microbiome = weighted_df_T2_microbiome[weighted_df_control_microbiome.columns]

for column_name in weighted_df_control_microbiome.columns:
    #similarity = rbf_kernel(weighted_df_control_metabolome[column_name].values, weighted_df_T1_metabolome[column_name].values, gamma=0.07)
    similarity = rbf_kernel(df_aligned_weighted_df_T1_microbiome[column_name].values, weighted_df_control_microbiome[column_name].values, gamma=0.5616929824163808)
    print(f"Radial basis between control and and T1 between {column_name} is: {similarity}")

for column_name in weighted_df_control_microbiome.columns:
    similarity = rbf_kernel(df_aligned_weighted_df_T2_microbiome[column_name].values, weighted_df_control_microbiome[column_name].values, gamma=0.6188468238624384)
    print(f"Radial basis between control and and T2 between {column_name} is: {similarity}")




##########
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import rbf_kernel
# Assuming your datasets are pandas DataFrames, convert them to NumPy arrays
metabolome_control = weighted_df_control_metabolome.drop(['EDE-Q'], axis=1)
metabolome_patient_T1 = weighted_df_T1_metabolome.drop(['EDE-Q'], axis=1)
X_control = metabolome_control.values
X_T1 = metabolome_patient_T1.values
# Combine the datasets to scale them together
X_combined = np.vstack((X_control, X_T1))
# Scale the combined dataset
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_combined)
# Now, separate them back out
X_control_scaled = X_scaled[:len(X_control), :]
X_T1_scaled = X_scaled[len(X_control):, :]
# Compute the average squared distance after scaling
avg_dist = np.mean([np.linalg.norm(x-y)**2 for x in X_control_scaled for y in X_control_scaled])
# Use this average distance to set gamma
gamma = 1 / (2 * avg_dist)
print(gamma)
# Compute the RBF kernel between the control and T1 datasets
rbf_kernel_values_metabolome_T1 = rbf_kernel(X_control_scaled, X_T1_scaled, gamma=gamma)




import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import rbf_kernel
# Assuming your datasets are pandas DataFrames, convert them to NumPy arrays
metabolome_control = weighted_df_control_metabolome #.drop(['EDE-Q'], axis=1)
metabolome_patient_T2 = weighted_df_T2_metabolome # .drop(['EDE-Q'], axis=1)
X_control = metabolome_control.values
X_T1 = metabolome_patient_T2.values
# Combine the datasets to scale them together
X_combined = np.vstack((X_control, X_T1))
# Scale the combined dataset
#scaler = StandardScaler()
#X_scaled = scaler.fit_transform(X_combined)
# Now, separate them back out
X_scaled = X_combined
X_control_scaled = X_scaled[:len(X_control), :]
X_T1_scaled = X_scaled[len(X_control):, :]
# Compute the average squared distance after scaling
avg_dist = np.mean([np.linalg.norm(x-y)**2 for x in X_control_scaled for y in X_control_scaled])
# Use this average distance to set gamma
gamma = 1 / (2 * avg_dist)
print(gamma)
# Compute the RBF kernel between the control and T1 datasets
rbf_kernel_values_patient_T2 = rbf_kernel(X_control_scaled, X_T1_scaled, gamma=gamma)

total_sum_T1 = np.sum(rbf_kernel_values_metabolome_T1)
total_sum_T2 = np.sum(rbf_kernel_values_patient_T2)

print("Total kernel sum for control and T1:", total_sum_T1)
print("Total kernel sum for control and T2:", total_sum_T2)




import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import rbf_kernel
# Assuming your datasets are pandas DataFrames, convert them to NumPy arrays
X_control = weighted_df_control_microbiome.values
X_T1 = weighted_df_T1_microbiome.values
# Combine the datasets to scale them together
X_combined = np.vstack((X_control, X_T1))
# Scale the combined dataset
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_combined)
# Now, separate them back out
X_control_scaled = X_scaled[:len(X_control), :]
X_T1_scaled = X_scaled[len(X_control):, :]
# Compute the average squared distance after scaling
avg_dist = np.mean([np.linalg.norm(x-y)**2 for x in X_control_scaled for y in X_control_scaled])
# Use this average distance to set gamma
gamma = 1 / (2 * avg_dist)
print(gamma)
# Compute the RBF kernel between the control and T1 datasets
rbf_kernel_values_microbiome_T1 = rbf_kernel(X_control_scaled, X_T1_scaled, gamma=gamma)


import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import rbf_kernel
# Assuming your datasets are pandas DataFrames, convert them to NumPy arrays
X_control = weighted_df_control_microbiome.values
X_T1 = weighted_df_T2_microbiome.values
# Combine the datasets to scale them together
X_combined = np.vstack((X_control, X_T1))
# Scale the combined dataset
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_combined)
# Now, separate them back out
X_control_scaled = X_scaled[:len(X_control), :]
X_T1_scaled = X_scaled[len(X_control):, :]
# Compute the average squared distance after scaling
avg_dist = np.mean([np.linalg.norm(x-y)**2 for x in X_control_scaled for y in X_control_scaled])
# Use this average distance to set gamma
gamma = 1 / (2 * avg_dist)
print(gamma)
# Compute the RBF kernel between the control and T1 datasets
rbf_kernel_values_microbiome_patient_T2 = rbf_kernel(X_control_scaled, X_T1_scaled, gamma=gamma)

total_sum_T1 = np.sum(rbf_kernel_values_microbiome_T1)
total_sum_T2 = np.sum(rbf_kernel_values_microbiome_patient_T2)

print("Total kernel sum for control and T1:", total_sum_T1)
print("Total kernel sum for control and T2:", total_sum_T2)


#import numpy as np
#def rbf_kernel(x, y, gamma):
#    distance = np.linalg.norm(x - y) ** 2
#    return np.exp(-gamma * distance)

# Assuming you have already defined the DataFrames like 'weighted_df_control_metabolome', 'weighted_df_T1_metabolome', etc.

                            # OLD numbers
pairs = [
    ('weighted_df_control_metabolome', 'weighted_df_T1_metabolome', 0.6872244565316409),
    ('weighted_df_control_metabolome', 'weighted_df_T2_metabolome', 0.08170809198120636),
    ('weighted_df_control_microbiome', 'weighted_df_T1_microbiome', 0.34848852917212014),
    ('weighted_df_control_microbiome', 'weighted_df_T2_microbiome', 0.2237128493344109),
    ('unweighted_df_control_metabolome', 'unweighted_df_T1_metabolome', 0.0671131853950317),
    ('unweighted_df_control_metabolome', 'unweighted_df_T2_metabolome', 0.021698356286811615),
    ('unweighted_df_control_microbiome', 'unweighted_df_T1_microbiome', 0.03012942254855362),
    ('unweighted_df_control_microbiome', 'unweighted_df_T2_microbiome', 0.016114756306931967)
]


pairs = [
    ('weighted_df_control_metabolome', 'weighted_df_T1_metabolome', 0.7017534210053041),
    ('weighted_df_control_metabolome', 'weighted_df_T2_metabolome', 0.11151340082619032),
    ('weighted_df_control_microbiome', 'weighted_df_T1_microbiome', 0.38183819343553016),
    ('weighted_df_control_microbiome', 'weighted_df_T2_microbiome', 0.24896528549400243),
    ('unweighted_df_control_metabolome', 'unweighted_df_T1_metabolome', 0.06483319944485555),
    ('unweighted_df_control_metabolome', 'unweighted_df_T2_metabolome', 0.021446011098976002),
    ('unweighted_df_control_microbiome', 'unweighted_df_T1_microbiome', 0.029330369720069003),
    ('unweighted_df_control_microbiome', 'unweighted_df_T2_microbiome', 0.015902863014648685)
]


'''
weighted_df_control_metabolome.columns
kernel_matrices = {}
for pair in pairs:
    df1_name, df2_name, gamma = pair
    df1 = globals()[df1_name]
    df2 = globals()[df2_name]
    kernel_matrix = np.zeros((len(df1), len(df2)))
    for i, x in enumerate(df1.values):
        for j, y in enumerate(df2.values):
            kernel_matrix[i, j] = rbf_kernel(x, y, gamma)
    kernel_matrices[(df1_name, df2_name)] = kernel_matrix
    # To access the kernel matrix for a specific pair, use:
    kernel_matrices[('weighted_df_control_metabolome', 'weighted_df_T1_metabolome')]

'''

from sklearn.metrics.pairwise import cosine_similarity
df1 = weighted_df_control_metabolome
df2 = weighted_df_T1_metabolome
common_cols = df1.columns.intersection(df2.columns).tolist()
common_cols.sort()
# Reindex both dataframes to have the same column order
df1 = df1.reindex(common_cols, axis=1)
df2 = df2.reindex(common_cols, axis=1)
# Now, since we are interested in the similarity of features across all observations,
# we transpose the matrices to have features as rows before calculating cosine similarity.
cos_sim = cosine_similarity(df1.T, df2.T)
# If you want to make a dataframe out of the cosine similarity matrix for better readability:
cos_sim_df = pd.DataFrame(cos_sim, index=common_cols, columns=common_cols)
print(cos_sim_df)


from sklearn.metrics.pairwise import cosine_similarity
df1 = weighted_df_T1_metabolome
df2 = weighted_df_T2_metabolome

weighted_df_control_metabolome.columns
similarity = cosine_similarity(weighted_df_control_metabolome['tyramine'],weighted_df_T2_metabolome['tyramine'])
print("Similarity between (dash) and (dash)", similarity )


print (" ######### Metabolomes ")####

weighted_df_control_metabolome = weighted_df_control_metabolome.reindex(sorted(weighted_df_control_metabolome.columns), axis=1)
weighted_df_T2_metabolome = weighted_df_T2_metabolome.reindex(sorted(weighted_df_T2_metabolome.columns), axis=1)
weighted_df_T1_metabolome = weighted_df_T1_metabolome.reindex(sorted(weighted_df_T1_metabolome.columns), axis=1)
# Function to calculate cosine similarity between two vectors

weighted_df_T2_metabolome = weighted_df_T2_metabolome[weighted_df_control_metabolome.columns]
weighted_df_T1_metabolome = weighted_df_T1_metabolome[weighted_df_control_metabolome.columns]
def cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm_vec1 = np.linalg.norm(vec1)
    norm_vec2 = np.linalg.norm(vec2)
    return dot_product / (norm_vec1 * norm_vec2)
# Calculate cosine similarity for each column
for column_name in weighted_df_control_metabolome.columns:
    similarity = cosine_similarity(weighted_df_control_metabolome[column_name].values, weighted_df_T1_metabolome[column_name].values)
    print(f"Similarity metabolome control and T1 between {column_name} is: {similarity}")

print(" ######  Control and T2   ###### ")

def cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm_vec1 = np.linalg.norm(vec1)
    norm_vec2 = np.linalg.norm(vec2)
    return dot_product / (norm_vec1 * norm_vec2)
# Calculate cosine similarity for each column
for column_name in weighted_df_control_metabolome.columns:
    similarity = cosine_similarity(weighted_df_control_metabolome[column_name].values, weighted_df_T2_metabolome[column_name].values)
    print(f"Similarity metabolome control and T2 between {column_name} is: {similarity}")


weighted_df_control_microbiome = weighted_df_control_microbiome.reindex(sorted(weighted_df_control_microbiome.columns), axis=1)
weighted_df_T2_microbiome = weighted_df_T2_microbiome.reindex(sorted(weighted_df_T2_microbiome.columns), axis=1)
weighted_df_T1_microbiome = weighted_df_T1_microbiome.reindex(sorted(weighted_df_T1_microbiome.columns), axis=1)

# Function to calculate cosine similarity between two vectors
def cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm_vec1 = np.linalg.norm(vec1)
    norm_vec2 = np.linalg.norm(vec2)
    return dot_product / (norm_vec1 * norm_vec2)
# Calculate cosine similarity for each column
for column_name in weighted_df_control_microbiome.columns:
    similarity_after = cosine_similarity(weighted_df_control_microbiome[column_name].values, weighted_df_T2_microbiome[column_name].values)
    print(f" Microbiome Cosine Similarity after therapy {column_name} is: {similarity_after}")

print(" ################ ")
def cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm_vec1 = np.linalg.norm(vec1)
    norm_vec2 = np.linalg.norm(vec2)
    return dot_product / (norm_vec1 * norm_vec2)
    # Calculate cosine similarity for each column
for column_name in weighted_df_control_microbiome.columns:
        similarity_before = cosine_similarity(weighted_df_control_microbiome[column_name].values, weighted_df_T1_microbiome[column_name].values)
        print(f" Microbiome Cosine Similarity  before therapy {column_name} is: {similarity_before}")

weighted_df_control_metabolome
weighted_df_T1_metabolome
weighted_df_T2_metabolome

########## Between Unweighted ##########
unweighted_df_control_microbiome = unweighted_df_control_microbiome.reindex(sorted(unweighted_df_control_microbiome.columns), axis=1)
unweighted_df_T2_microbiome = unweighted_df_T2_microbiome.reindex(sorted(unweighted_df_T2_microbiome.columns), axis=1)
unweighted_df_T1_microbiome = unweighted_df_T1_microbiome.reindex(sorted(unweighted_df_T1_microbiome.columns), axis=1)

# Function to calculate cosine similarity between two vectors
def cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm_vec1 = np.linalg.norm(vec1)
    norm_vec2 = np.linalg.norm(vec2)
    return dot_product / (norm_vec1 * norm_vec2)
# Calculate cosine similarity for each column
for column_name in unweighted_df_control_microbiome.columns:
    similarity_after = cosine_similarity(unweighted_df_control_microbiome[column_name].values, unweighted_df_T2_microbiome[column_name].values)
    print(f" unweighted Microbiome Cosine Similarity after therapy {column_name} is: {similarity_after}")

print(" ################ ")
def cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm_vec1 = np.linalg.norm(vec1)
    norm_vec2 = np.linalg.norm(vec2)
    return dot_product / (norm_vec1 * norm_vec2)
    # Calculate cosine similarity for each column
for column_name in unweighted_df_control_microbiome.columns:
        similarity_before = cosine_similarity(unweighted_df_control_microbiome[column_name].values, unweighted_df_T1_microbiome[column_name].values)
        print(f" unweighted Microbiome Cosine Similarity  before therapy {column_name} is: {similarity_before}")


print("##########")


unweighted_df_control_metabolome = unweighted_df_control_metabolome.reindex(sorted(unweighted_df_control_metabolome.columns), axis=1)
unweighted_df_T2_metabolome = unweighted_df_T2_metabolome.reindex(sorted(unweighted_df_T2_metabolome.columns), axis=1)
unweighted_df_T1_metabolome = unweighted_df_T1_metabolome.reindex(sorted(unweighted_df_T1_metabolome.columns), axis=1)
# Function to calculate cosine similarity between two vectors

unweighted_df_T2_metabolome = unweighted_df_T2_metabolome[unweighted_df_control_metabolome.columns]
unweighted_df_T1_metabolome = unweighted_df_T1_metabolome[unweighted_df_control_metabolome.columns]
def cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm_vec1 = np.linalg.norm(vec1)
    norm_vec2 = np.linalg.norm(vec2)
    return dot_product / (norm_vec1 * norm_vec2)
# Calculate cosine similarity for each column
for column_name in unweighted_df_control_metabolome.columns:
    similarity = cosine_similarity(unweighted_df_control_metabolome[column_name].values, unweighted_df_T1_metabolome[column_name].values)
    print(f"Similarity metabolome control and T1 between {column_name} is: {similarity}")

print("#################")
def cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm_vec1 = np.linalg.norm(vec1)
    norm_vec2 = np.linalg.norm(vec2)
    return dot_product / (norm_vec1 * norm_vec2)
# Calculate cosine similarity for each column
for column_name in unweighted_df_control_metabolome.columns:
    similarity = cosine_similarity(unweighted_df_control_metabolome[column_name].values, unweighted_df_T2_metabolome[column_name].values)
    print(f"Similarity metabolome control and T2 between {column_name} is: {similarity}")



###### Cohn-d effect size

# Function to calculate Cohen's d
def cohens_d(group1, group2):
    # Calculate the difference in means
    diff = group2.mean() - group1.mean()

    # Calculate pooled standard deviation
    n1, n2 = len(group1), len(group2)
    var1, var2 = group1.var(), group2.var()
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))

    # Calculate Cohen's d
    d = diff / pooled_std
    return d

# Calculate Cohen's d for each metabolite comparing Control vs T1 and Control vs T2
cohens_d_control_T1 = cohens_d(weighted_df_control_metabolome, weighted_df_T1_metabolome)
cohens_d_control_T2 = cohens_d(weighted_df_control_metabolome, weighted_df_T2_metabolome)

cohens_d_control_T1

cohens_d_control_T2


########## Generalized Fold Chain Formula #########


def generalized_fold_change_quantiles(ctrl, treatment):
    quantiles = np.arange(0.1, 1, 0.1)
    gfc_quantiles = []

    # Conditional log transformation
    log_ctrl = np.where(ctrl <= 0, 0, np.log(ctrl))
    log_treatment = np.where(treatment <= 0, 0, np.log(treatment))

    for q in quantiles:
        quantile_ctrl = np.quantile(log_ctrl, q)
        quantile_treat = np.quantile(log_treatment, q)
        gfc_quantiles.append(quantile_treat - quantile_ctrl)

    gfc_mean = np.mean(gfc_quantiles)
    return gfc_mean

# Re-calculate GFC
gfc_results_T1 = {metabolite: generalized_fold_change_quantiles(weighted_df_control_metabolome[metabolite],
                                                                weighted_df_T1_metabolome[metabolite])
                  for metabolite in weighted_df_control_metabolome.columns}

gfc_results_T2 = {metabolite: generalized_fold_change_quantiles(weighted_df_control_metabolome[metabolite],
                                                                weighted_df_T2_metabolome[metabolite])
                  for metabolite in weighted_df_control_metabolome.columns}


##### Table Formation #####

microbiomes = ['Akkermansia', 'Alistipes', 'Anaerostipes']
before_therapy_values = [-0.4277403787300808, 0.5822726599514165, 0.5228323957287891]
after_therapy_values = [-0.05625742616192755, 0.15006992451706128, 0.08589241868790823]
# Ensure the lists are of the same length
assert len(microbiomes) == len(before_therapy_values) == len(after_therapy_values), "Lists must be of the same length"
# Create DataFrame
df = pd.DataFrame({
    'Microbiome': microbiomes,
    'Before Therapy': before_therapy_values,
    'After Therapy': after_therapy_values
})
# Convert the DataFrame to LaTeX table
latex_table = df.to_latex(index=False, column_format='lcc', header=True)
# Print the LaTeX table
print(latex_table)


#kernel_matrices_df = pd.DataFrame(kernel_matrices)

pairs = [
    ('weighted_df_control_metabolome', 'weighted_df_T1_metabolome', 0.899306672318762),
    ('weighted_df_control_metabolome', 'weighted_df_T2_metabolome', 0.7903065678861346),
    ('weighted_df_control_microbiome', 'weighted_df_T1_microbiome', 0.5616929824163808),
    ('weighted_df_control_microbiome', 'weighted_df_T2_microbiome', 0.6188468238624384)
#    ('unweighted_df_control_metabolome', 'unweighted_df_T1_metabolome', 0.06483319944485555),
#    ('unweighted_df_control_metabolome', 'unweighted_df_T2_metabolome', 0.021446011098976002),
#    ('unweighted_df_control_microbiome', 'unweighted_df_T1_microbiome', 0.029330369720069003),
#    ('unweighted_df_control_microbiome', 'unweighted_df_T2_microbiome', 0.015902863014648685)
]

#### Without EDE-Q from Control
 ### Using Vaidation and mean vaues from each fold
pairs = [
    ('weighted_df_control_metabolome', 'weighted_df_T1_metabolome', 0.6102280901823561),
    ('weighted_df_control_metabolome', 'weighted_df_T2_metabolome', 0.19007726016268892),
    ('weighted_df_control_microbiome', 'weighted_df_T1_microbiome', 0.29540876634216356),
    ('weighted_df_control_microbiome', 'weighted_df_T2_microbiome', 0.22786632200643175),
    ('unweighted_df_control_metabolome', 'unweighted_df_T1_metabolome', 0.0771410679195509),
    ('unweighted_df_control_metabolome', 'unweighted_df_T2_metabolome', 0.02413171706411032),
    ('unweighted_df_control_microbiome', 'unweighted_df_T1_microbiome', 0.029297777126265283),
    ('unweighted_df_control_microbiome', 'unweighted_df_T2_microbiome', 0.015893312960014876)
]


'''

pairs = [
    ('weighted_df_control_metabolome', 'weighted_df_T1_metabolome', 0.7389914813128681),
    ('weighted_df_control_metabolome', 'weighted_df_T2_metabolome', 0.24419861084884473),
    ('weighted_df_control_microbiome', 'weighted_df_T1_microbiome', 0.3823559960880394),
    ('weighted_df_control_microbiome', 'weighted_df_T2_microbiome', 0.22894727251028255),
    ('unweighted_df_control_metabolome', 'unweighted_df_T1_metabolome', 0.0771410679195509),
    ('unweighted_df_control_metabolome', 'unweighted_df_T2_metabolome', 0.02413171706411032),
    ('unweighted_df_control_microbiome', 'unweighted_df_T1_microbiome', 0.029297777126265283),
    ('unweighted_df_control_microbiome', 'unweighted_df_T2_microbiome', 0.015893312960014876)
]
'''

############ For the alignment of data #########
def rbf_kernel(x, y, gamma):
    return np.exp(-gamma * np.linalg.norm(x - y) ** 2)
kernel_matrices = {}
for pair in pairs:
    df1_name, df2_name, gamma = pair
    df1 = globals()[df1_name]
    df2 = globals()[df2_name]
    # Align the columns of df2 to match the order of df1
    df2_aligned = df2[df1.columns]
    kernel_matrix = np.zeros((len(df1), len(df2_aligned)))
    for i, x in enumerate(df1.values):
        for j, y in enumerate(df2_aligned.values):
            kernel_matrix[i, j] = rbf_kernel(x, y, gamma)
    kernel_matrices[(df1_name, df2_name)] = kernel_matrix
# Convert the tuple keys to strings
kernel_matrices_str_keys = {'_'.join(k): v for k, v in kernel_matrices.items()}
#np.savez('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/kernel_matrices_old_ENET.npz', **kernel_matrices_str_keys)
np.savez('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/valid_kernel_matrices_without_EDE_Q_in_control.npz',**kernel_matrices_str_keys)

#Loading Kernel Matrix
#data = np.load('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/kernel_matrices_old_ENET.npz')
#data = np.load('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/kernel_matrices.npz')
#data= np.load('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/kernel_matrices_with_SVC_gamma.npz')
data= np.load('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/valid_kernel_matrices_without_EDE_Q_in_control.npz')
kernel_matrix_weighted_df_control_metabolome_weighted_df_T1_metabolome = data['weighted_df_control_metabolome_weighted_df_T1_metabolome']
kernel_matrix_weighted_df_control_metabolome_weighted_df_T2_metabolome = data['weighted_df_control_metabolome_weighted_df_T2_metabolome']

#kernel_matrix_weighted_df_control_metabolome_weighted_df_T2_metabolome[0]
kernel_matrix_weighted_df_control_microbiome_weighted_df_T1_microbiome = data['weighted_df_control_microbiome_weighted_df_T1_microbiome']
kernel_matrix_weighted_df_control_microbiome_weighted_df_T2_microbiome = data['weighted_df_control_microbiome_weighted_df_T2_microbiome']

kernel_matrix_unweighted_df_control_metabolome_unweighted_df_T1_metabolome = data['unweighted_df_control_metabolome_unweighted_df_T1_metabolome']
kernel_matrix_unweighted_df_control_metabolome_unweighted_df_T2_metabolome = data['unweighted_df_control_metabolome_unweighted_df_T2_metabolome']

kernel_matrix_unweighted_df_control_microbiome_unweighted_df_T1_microbiome= data['unweighted_df_control_microbiome_unweighted_df_T1_microbiome']
kernel_matrix_unweighted_df_control_microbiome_unweighted_df_T2_microbiome = data['unweighted_df_control_microbiome_unweighted_df_T2_microbiome']

data.close()

frobenius_distances = {}
# Iterate over all pairs of keys (matrix names) in the loaded data
for key1 in data.files:
    for key2 in data.files:
        if key1 < key2:  # This ensures that we don't repeat pairs and don't compare the same matrix
            # Compute the Frobenius distance and store it
            frobenius_distance = np.linalg.norm(data[key1] - data[key2], 'fro')
            frobenius_distances[(key1, key2)] = frobenius_distance
# If you need to save the Frobenius distances, you can convert the dictionary to an array or other format if needed.
# For example, to print them or save to a file:
for pair, distance in frobenius_distances.items():
    print(f"Frobenius distance between {pair[0]} and {pair[1]}: {distance}")

def frobenius_norm(matrix):
    return np.sqrt(np.sum(matrix ** 2))

print("Control and Patient T1 Metabolites ", frobenius_norm(kernel_matrix_weighted_df_control_metabolome_weighted_df_T1_metabolome))
print("Control and Patient T2 Metabolites ",frobenius_norm(kernel_matrix_weighted_df_control_metabolome_weighted_df_T2_metabolome))

print("Control and Patient T1 Microbiome ",frobenius_norm(kernel_matrix_weighted_df_control_microbiome_weighted_df_T1_microbiome))
print("Control and Patient T2 Microbiome ",frobenius_norm(kernel_matrix_weighted_df_control_microbiome_weighted_df_T2_microbiome))

print("####Unweighted####")
print("Control and Patient T1 Metabolites" ,frobenius_norm(kernel_matrix_unweighted_df_control_metabolome_unweighted_df_T1_metabolome))
print("Control and Patient T2 Metabolites ",frobenius_norm(kernel_matrix_unweighted_df_control_metabolome_unweighted_df_T2_metabolome))

print("Control and Patient T1 Microbiome ",frobenius_norm(kernel_matrix_unweighted_df_control_microbiome_unweighted_df_T1_microbiome))
print("Control and Patient T2 Microbiome ",frobenius_norm(kernel_matrix_unweighted_df_control_microbiome_unweighted_df_T2_microbiome))


diagonal_values = np.diag(kernel_matrix_weighted_df_control_metabolome_weighted_df_T1_metabolome)
diagonal_values
len(diagonal_values)
 ####### Example Data #################
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.datasets import make_moons
# Generate two moons dataset
X, y = make_moons(n_samples=100, noise=0.1)
# Choose a random point which will act as the landmark
landmark = np.array([X[np.random.choice(range(len(X)))]])
# Define a gaussian kernel function
def gaussian_kernel(x, l, gamma):
    return np.exp(-gamma * np.linalg.norm(x - l, axis=1)**2)
# Apply the Gaussian kernel to project the data onto a new feature
gamma = 0.7
X_new_feature = gaussian_kernel(X, landmark, gamma)
# For visualization, add the new feature as a z-axis
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
# Scatter with the original features on x and y, and the new feature on z
ax.scatter(X[:, 0], X[:, 1], X_new_feature, c=y, cmap=plt.cm.bwr)
ax.set_xlabel('Feature 1')
ax.set_ylabel('Feature 2')
ax.set_zlabel('Transformed Feature')
plt.title('Gaussian Kernel Transformation')
plt.show()

#################
'''
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
# Gaussian kernel function
def gaussian_kernel(x, l, gamma):
    return np.exp(-gamma * np.linalg.norm(x - l, axis=1)**2)
# Simulate some data for the first dataset (2D for simplicity)
X1 = weighted_df_control_metabolome #np.random.rand(100, 2)
# Simulate some data for the second dataset
X2 = weighted_df_T2_metabolome #np.random.rand(100, 2) + 1  # Offset the second dataset
# Select three landmarks from the combined dataset
combined_X = np.vstack((X1, X2))
landmarks = combined_X[np.random.choice(range(combined_X.shape[0]), 3, replace=False), :]
# Apply the Gaussian kernel with the given gamma value to these landmarks for both datasets
features2 = np.column_stack([gaussian_kernel(combined_X, l, 0.08170809198120636) for l in landmarks])
#features1 = np.column_stack([gaussian_kernel(X2, l, 0.08170809198120636) for l in landmarks])
# Now 'features1' and 'features2' are 3D representations of the original datasets
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
# Plot the transformed features in 3D
#ax.scatter(features1[:, 0], features1[:, 1], features1[:, 2], c='b', marker='o', label='Dataset 1')
ax.scatter(features2[:, 0], features2[:, 1], features2[:, 2], c='r', marker='^', label='Dataset 2')
ax.set_xlabel('Transformed Feature 1')
ax.set_ylabel('Transformed Feature 2')
ax.set_zlabel('Transformed Feature 3')
ax.set_title('Visualization of Gaussian Kernel Transformation')

ax.legend()
plt.show()



import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.datasets import make_moons
# Generate two moons dataset
X, y = make_moons(n_samples=100, noise=0.1)
# Choose a random point which will act as the landmark
landmark = np.array([X[np.random.choice(range(len(X)))]])
# Define a gaussian kernel function
def gaussian_kernel(x, l, gamma):
    return np.exp(-gamma * np.linalg.norm(x - l, axis=1)**2)
# Apply the Gaussian kernel to project the data onto a new feature
gamma = 0.7
X_new_feature = gaussian_kernel(X, landmark, gamma)
# For visualization, add the new feature as a z-axis
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
# Scatter with the original features on x and y, and the new feature on z
ax.scatter(X[:, 0], X[:, 1], X_new_feature, c=y, cmap=plt.cm.bwr)
ax.set_xlabel('Feature 1')
ax.set_ylabel('Feature 2')
ax.set_zlabel('Transformed Feature')
plt.title('Gaussian Kernel Transformation')
plt.show()





import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Assuming weighted_df_control_metabolome and weighted_df_T2_metabolome are pandas DataFrames
# and you have at least two features, e.g., 'tyramine' and 'dopamine'.

# Extract two features for the control group
X_control = weighted_df_control_metabolome[['tyramine', 'dopamine']].values
# Extract the same two features for the T2 group
X_t2 = weighted_df_T2_metabolome[['tyramine', 'dopamine']].values
# Stack them together for visualization
X_combined = np.vstack((X_control, X_t2))
# Choose a random point which will act as the landmark from the combined dataset
landmark = X_combined[np.random.choice(X_combined.shape[0]), :]
# Define a gaussian kernel function
def gaussian_kernel(x, l, gamma):
    return np.exp(-gamma * np.linalg.norm(x - l, axis=1)**2)

# Apply the Gaussian kernel to project the data onto a new feature
gamma = 1
X_control_new_feature = gaussian_kernel(X_control, landmark, gamma)
X_t2_new_feature = gaussian_kernel(X_t2, landmark, gamma)
# Combine the transformed features for visualization
X_new_feature_combined = np.concatenate((X_control_new_feature, X_t2_new_feature))
# For visualization, create a 3D plot
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
# The categories/colors for the scatter plot
# Assuming you have a binary category, hence '0' for control and '1' for T2 group
y = np.concatenate((np.zeros(X_control.shape[0]), np.ones(X_t2.shape[0])))

# Scatter with the original features on x and y, and the new feature on z
ax.scatter(X_combined[:, 0], X_combined[:, 1], X_new_feature_combined, c=y, cmap=plt.cm.bwr)

ax.set_xlabel('Tyramine')
ax.set_ylabel('Dopamine')
ax.set_zlabel('Transformed Feature')

plt.title('3D Visualization of Gaussian Kernel Transformation')
plt.show()





sampled_control = weighted_df_control_metabolome.sample(n=100, random_state=42)
sampled_t2 = weighted_df_T2_metabolome.sample(n=100, random_state=42)
# Extract two features for the sampled control group
X_control_sampled = sampled_control[['tyramine', 'dopamine']].values
# Extract the same two features for the sampled T2 group
X_t2_sampled = sampled_t2[['tyramine', 'dopamine']].values
# Stack the sampled datasets together for visualization
X_sampled_combined = np.vstack((X_control_sampled, X_t2_sampled))
# Choose a random point which will act as the landmark from the combined sampled dataset
landmark = X_sampled_combined[np.random.choice(X_sampled_combined.shape[0]), :]
# Define a gaussian kernel function
def gaussian_kernel(x, l, gamma):
    return np.exp(-gamma * np.linalg.norm(x - l, axis=1)**2)
# Apply the Gaussian kernel to project the data onto a new feature
gamma = 0.8
X_control_sampled_new_feature = gaussian_kernel(X_control_sampled, landmark, gamma)
X_t2_sampled_new_feature = gaussian_kernel(X_t2_sampled, landmark, gamma)
# Combine the transformed features for visualization
X_new_feature_sampled_combined = np.concatenate((X_control_sampled_new_feature, X_t2_sampled_new_feature))
# Create a 3D plot for the sampled data
#fig = plt.figure()
#ax = fig.add_subplot(111, projection='3d')
# The categories/colors for the scatter plot
# '0' for control and '1' for T2 group, matching the number of samples
y_sampled = np.concatenate((np.zeros(100), np.ones(100)))
# Scatter with the original features on x and y, and the new feature on z

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
# Plot the control group points and keep a reference to the output
scatter1 = ax.scatter(X_control_sampled[:, 0], X_control_sampled[:, 1], X_control_sampled_new_feature, color='blue', label='Control Group')
# Plot the T2 group points and keep a reference to the output
scatter2 = ax.scatter(X_t2_sampled[:, 0], X_t2_sampled[:, 1], X_t2_sampled_new_feature, color='red', label='T2 Group')
# Set labels for axes
ax.set_xlabel('Tyramine')
ax.set_ylabel('Dopamine')
ax.set_zlabel('Transformed Feature')
# Add a legend with the labels
ax.legend()
# Add title
plt.title('Gaussian Kernel Transformation (Sampled Data)')
# Show the plot
plt.show()

'''



#kernel_matrices_df.to_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/whole_data_kernel_trick_paired_values.csv", index=False)

import pandas as pd
# Loop through the dictionary
for keys, matrix in kernel_matrices.items():
    # Create a file name based on the keys
    file_name = "_".join(keys) + ".csv"
    file_path = "/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/" + file_name
    # Convert the numpy array to a DataFrame and save to CSV
    df = pd.DataFrame(matrix)
    df.to_csv(file_path, index=False)

import pandas as pd
import os
# Directory where the CSV files were saved
directory_path = "/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/kernel_trick_files/"
# List all files in the directory
files = os.listdir(directory_path)
# Create an empty dictionary to hold the matrices
loaded_matrices = {}
# Loop through the files and read them into the dictionary
for file in files:
    if file.endswith(".csv"):
        # The key will be the entire filename without the '.csv' for simplicity
        key_name = file.replace(".csv", "")
        # Read the CSV file into a DataFrame
        df = pd.read_csv(directory_path + file)
        # Convert the DataFrame back to a numpy array and store it in the dictionary
        loaded_matrices[key_name] = df.to_numpy()
# Now, the loaded_matrices dictionary is populated with your data.
specific_matrix = loaded_matrices['weighted_df_control_metabolome_weighted_df_T1_metabolome']
specific_matrix_2 = loaded_matrices['weighted_df_control_metabolome_weighted_df_T2_metabolome']
len(specific_matrix)
len(specific_matrix[0])
specific_matrix_2




specific_matrix_3 = loaded_matrices['unweighted_df_control_metabolome_unweighted_df_T1_metabolome']
specific_matrix_4 = loaded_matrices['unweighted_df_control_metabolome_unweighted_df_T2_metabolome']
specific_matrix_3
specific_matrix_4
#####  Weighted ######
observed_difference = np.sum(np.abs(specific_matrix - specific_matrix_2))
# Permutation test
n_permutations = 999 # 9999 have ran for
greater_diffs = 0
for _ in range(n_permutations):
    # Shuffle matrix_2
    shuffled_matrix = np.random.permutation(specific_matrix.ravel()).reshape(specific_matrix_2.shape)
    # Calculate difference for the shuffled matrix
    perm_difference = np.sum(np.abs(specific_matrix - shuffled_matrix))
    # Count how many permuted differences are greater than the observed difference
    if perm_difference >= observed_difference:
        greater_diffs += 1
# Calculate p-value
p_value = (greater_diffs + 1) / (n_permutations + 1)
print(f"Observed difference: {observed_difference:.4f}")
print(f"P-value: {p_value:.7f}")
if p_value < 0.05:
    print("The two matrices are statistically different.")
else:
    print("The two matrices are not statistically different.")

############ Un-weighted ####

observed_difference = np.sum(np.abs(specific_matrix_3 - specific_matrix_4))
n_permutations = 999 # running for
greater_diffs = 0
for _ in range(n_permutations):
    # Shuffle matrix_2
    shuffled_matrix = np.random.permutation(specific_matrix_3.ravel()).reshape(specific_matrix_4.shape)
    # Calculate difference for the shuffled matrix
    perm_difference = np.sum(np.abs(specific_matrix_3 - shuffled_matrix))
    # Count how many permuted differences are greater than the observed difference
    if perm_difference >= observed_difference:
        greater_diffs += 1
# Calculate p-value
p_value = (greater_diffs + 1) / (n_permutations + 1)
print(f"Observed difference: {observed_difference:.4f}")
print(f"P-value: {p_value:.7f}")
if p_value < 0.05:
    print("The two matrices are statistically different.")
else:
    print("The two matrices are not statistically different.")





##################    #################
import numpy as np
# Given matrices
specific_matrix_3 = np.array([
    # ... (fill with your matrix values)
])
specific_matrix_4 = np.array([
    # ... (fill with your matrix values)
])
# Compute the real difference
real_diff = specific_matrix_3 - specific_matrix_4
# Permutation Test
num_permutations = 100
permuted_diffs = []
for _ in range(num_permutations):
    permuted_matrix = np.random.permutation(specific_matrix_3.ravel()).reshape(specific_matrix_3.shape)
    permuted_diff = np.mean(permuted_matrix - specific_matrix_4)
    permuted_diffs.append(permuted_diff)
permuted_diffs = np.array(permuted_diffs)
real_mean_diff = np.mean(real_diff)
# Calculate p-value
p_value = np.sum(permuted_diffs >= real_mean_diff) / num_permutations
print(f"Mean Real Difference: {real_mean_diff}")
print(f"P-value: {p_value:.7f}")



# Compute the real difference
#real_diff = (specific_matrix - specific_matrix_2)/specific_matrix
real_diff = (specific_matrix - specific_matrix_2)/specific_matrix
#real_diff
# Permutation Test
num_permutations = 5
permuted_diffs = []
for _ in range(num_permutations):
    permuted_matrix = np.random.permutation(specific_matrix.ravel()).reshape(specific_matrix.shape)
    permuted_matrix_2 = np.random.permutation(specific_matrix_2.ravel()).reshape(specific_matrix_2.shape)
    permuted_diff = np.mean((permuted_matrix - permuted_matrix_2)/permuted_matrix)
    permuted_diffs.append(permuted_diff)
permuted_diffs = np.array(permuted_diffs)
permuted_diffs
real_mean_diff = np.mean(real_diff)
real_mean_diff
# Calculate p-value
p_value = np.sum(permuted_diffs >= real_mean_diff) / num_permutations
print(f"Mean Real Difference: {real_mean_diff}")
print(f"P-value: {p_value:.10f}")
###########################

len(specific_matrix_3[1])
num_feature = specific_matrix_3.shape[0]
num_feature
specific_matrix_3 = weighted_df_T1_metabolome
specific_matrix_4 = weighted_df_T2_metabolome

real_diff = (specific_matrix_3 - specific_matrix_4)/specific_matrix_3
num_permutations = 100
permuted_diffs = []
for _ in range(num_permutations):
    permuted_matrix = np.copy(specific_matrix_3)
    permuted_matrix_ii = np.copy(specific_matrix_4)
    for col in range(permuted_matrix.shape[1]):
        permuted_matrix[:, col] = np.random.permutation(permuted_matrix[:, col])
        permuted_matrix_ii[:, col] = np.random.permutation(permuted_matrix_ii[:, col])
    permuted_diff = np.mean((permuted_matrix - permuted_matrix_ii)/permuted_matrix)
    permuted_diffs.append(permuted_diff)
permuted_diffs = np.array(permuted_diffs)
real_mean_diff = np.mean(real_diff)
# Calculate p-value
p_value = np.sum(permuted_diffs >= real_mean_diff) / num_permutations
print(f"Mean Real Difference: {real_mean_diff}")
print(f"P-value: {p_value:.10f}")




########### Qunatification ########## this method is shuffled ########

weighted_df_T1_metabolome.shape[1]
weighted_df_T2_metabolome.iloc
type(weighted_df_T2_metabolome)
#specific_matrix_3 = ... # Your matrix 3
#specific_matrix_4 = ... # Your matrix 4
num_permutations = 5
features = weighted_df_T2_metabolome.columns
num_features = weighted_df_T1_metabolome.shape[1]
from statsmodels.stats.multitest import multipletests
real_diffs = (weighted_df_T1_metabolome - weighted_df_T2_metabolome) / weighted_df_T1_metabolome
p_values = []
for col in range(num_features):
    #real_diff = np.mean(real_diffs[:, col])
    real_diff=real_diffs[features]
    permuted_diffs = []
    # Permutation test for each feature
    for _ in range(num_permutations):
        permuted_matrix_3 = np.copy(weighted_df_T1_metabolome[features].values)
        permuted_matrix_4 = np.copy(weighted_df_T2_metabolome[features].values)
        # Shuffle data
        permuted_matrix_3 = np.random.permutation(permuted_matrix_3)
        permuted_matrix_4 = np.random.permutation(permuted_matrix_4)
        perm_diff = np.mean((permuted_matrix_3 - permuted_matrix_4) / permuted_matrix_3)
        permuted_diffs.append(perm_diff)
    # Calculate p-value for current feature
    p_pvals = [np.sum(np.array(permuted_diffs) >= diff) / num_permutations for diff in permuted_diffs]
    #p_value = np.sum(np.array(permuted_diffs) >= real_diff) / num_permutations
    p_values.append(p_values)
# FDR correction
fdr_corrected_pvals = multipletests(p_values, method='fdr_bh')[1]
index = 0
for feature in features:
    for diff, pval in zip(real_diffs[feature], fdr_corrected_pvals[index:index+len(real_diffs)]):
        print(f"Feature {feature}: Difference = {diff:.4f}, Corrected P-value = {pval:.4f}")
        index += 1
print(fdr_corrected_pvals)

##################

scaler =StandardScaler()
weighted_df_T1_metabolome_df = pd.DataFrame(scaler.fit_transform(weighted_df_T1_metabolome), columns=weighted_df_T1_metabolome.columns)

scaler =StandardScaler()
weighted_df_T2_metabolome_df = pd.DataFrame(scaler.fit_transform(weighted_df_T2_metabolome), columns=weighted_df_T2_metabolome.columns)

import numpy as np
from statsmodels.stats.multitest import multipletests
num_permutations = 100
features = weighted_df_T1_metabolome_df.columns
num_features = len(features)
#permuted_matrix_4 = weighted_df_T2_metabolome_df
real_diffs = (weighted_df_T1_metabolome_df - weighted_df_T2_metabolome_df) / weighted_df_T1_metabolome_df
p_values = []
for col in features:
    real_diff = real_diffs[col].mean()  # Mean difference for the current feature
    permuted_diffs = []
    for _ in range(num_permutations):
        permuted_matrix_3 = np.random.permutation(weighted_df_T1_metabolome_df[col].values)
        permuted_matrix_4 = np.random.permutation(weighted_df_T2_metabolome_df[col].values)
        perm_diff = ((permuted_matrix_3 - permuted_matrix_4) / permuted_matrix_3).mean()
        #perm_diff = ((permuted_matrix_3 - weighted_df_T1_metabolome_df) / permuted_matrix_3).mean()
        permuted_diffs.append(perm_diff)
    p_value = np.sum(np.array(permuted_diffs) >= real_diff) / num_permutations
    p_values.append(p_value)
# FDR correction
fdr_corrected_pvals = multipletests(p_values, method='fdr_bh', maxiter=-1)[1]
for feature, diff, pval in zip(features, real_diffs.mean(), fdr_corrected_pvals):
    print(f"Feature {feature}: Mean Difference = {diff:.5f}, Corrected P-value = {pval:.5f}")


####### #####    Metabolome ########

#weighted_df_T1_metabolome_df = weighted_df_T1_metabolome
#weighted_df_T2_metabolome_df = weighted_df_T2_metabolome

#scaler =StandardScaler()
#weighted_df_T1_metabolome_df = pd.DataFrame(scaler.fit_transform(weighted_df_T1_metabolome), columns=weighted_df_T1_metabolome.columns)

#scaler =StandardScaler()
#weighted_df_T2_metabolome_df = pd.DataFrame(scaler.fit_transform(weighted_df_T2_metabolome), columns=weighted_df_T2_metabolome.columns)


scaler =StandardScaler()
weighted_df_T1_metabolome_df = pd.DataFrame(scaler.fit_transform(weighted_df_T1_metabolome), columns=weighted_df_T1_metabolome.columns)


scaler =StandardScaler()
weighted_df_control_metabolome_df = pd.DataFrame(scaler.fit_transform(weighted_df_control_metabolome), columns=weighted_df_control_metabolome.columns)


scaler =StandardScaler()
weighted_df_T2_metabolome_df = pd.DataFrame(scaler.fit_transform(weighted_df_T2_metabolome), columns=weighted_df_T2_metabolome.columns)



weighted_df_T1_metabolome_df = unweighted_df_T1_metabolome
weighted_df_T2_metabolome_df = weighted_df_T2_metabolome
weighted_df_T1_metabolome


import numpy as np
from statsmodels.stats.multitest import multipletests
num_permutations = 100000
features = weighted_df_T2_metabolome_df.columns
#real_diffs = (weighted_df_T2_metabolome_df - weighted_df_control_metabolome) / weighted_df_T2_metabolome_df
real_diffs = (weighted_df_control_metabolome_df - weighted_df_T2_metabolome_df) / weighted_df_control_metabolome_df
p_values = []
for col in features:
    real_diff = real_diffs[col].mean()  # Mean difference for the current feature
    permuted_diffs = []
    # Calculate differences for the current feature
    differences = (weighted_df_control_metabolome_df[col] - weighted_df_T2_metabolome_df[col]) / weighted_df_control_metabolome_df[col]
    for _ in range(num_permutations):
        # Shuffle the differences
        shuffled_diffs = np.random.permutation(differences)
        perm_diff = shuffled_diffs.mean()
        permuted_diffs.append(perm_diff)
    p_value = np.sum(np.array(permuted_diffs) >= real_diff) / num_permutations
    p_values.append(p_value)
# FDR correction
fdr_corrected_pvals = multipletests(p_values, method='fdr_bh')[1]
# Display results
for feature, diff, raw_pval, corr_pval in zip(features, real_diffs.mean(), p_values, fdr_corrected_pvals):
    print(f"Feature {feature}: Mean Difference = {diff:.5f}, Raw P-value = {raw_pval:.5f}, FDR Corrected P-value = {corr_pval:.5f}")

################
'''
data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')
feature_data_1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
onecolumn = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/one_column_control.csv', sep ='\s+')
data1 = pd.concat([onecolumn, feature_data_1], axis='columns')
data11 = pd.concat([data1, data_group1], axis= 'columns')
from sklearn.impute import IterativeImputer
constant = 0.0000009
imputer = IterativeImputer(random_state=0)
data11_imputed = imputer.fit_transform(data11)
data11_ = pd.DataFrame(data11_imputed, columns=data11.columns)
dataas = (data11_.replace(0,constant))
####
data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T2.txt',sep='\s+')
#data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_patient_T2.txtt',sep='\s+')
feature_data_3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T2_Metadata.txt',sep='\s+')
onecolumn = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/one_column_patient2.csv', sep ='\s+')
#group4 = pd.concat([data_group3, feature_data_3], axis=0)
data2 = pd.concat([onecolumn, feature_data_3], axis='columns')
data11 = pd.concat([data2,  data_group3], axis= 'columns')
'''

########################
weighted_df_T1_metabolome_df = weighted_df_T1_metabolome
weighted_df_T2_metabolome_df = weighted_df_T2_metabolome

scaler =StandardScaler()
weighted_df_T1_metabolome_df = pd.DataFrame(scaler.fit_transform(weighted_df_T1_microbiome), columns=weighted_df_T1_microbiome.columns)

scaler =StandardScaler()
weighted_df_T2_metabolome_df = pd.DataFrame(scaler.fit_transform(weighted_df_T2_microbiome), columns=weighted_df_T2_microbiome.columns)

scaler =StandardScaler()
weighted_df_T1_metabolome_df = pd.DataFrame(scaler.fit_transform(unweighted_df_T1_microbiome), columns=unweighted_df_T1_microbiome.columns)

scaler =StandardScaler()
weighted_df_T2_metabolome_df = pd.DataFrame(scaler.fit_transform(unweighted_df_T2_microbiome), columns=unweighted_df_T2_microbiome.columns)

#weighted_df_T1_metabolome_df  = weighted_df_T1_microbiome
#weighted_df_T2_metabolome_df = weighted_df_T2_microbiome

import numpy as np
from statsmodels.stats.multitest import multipletests
num_permutations = 100000
features = weighted_df_T1_metabolome_df.columns
real_diffs = (weighted_df_T2_metabolome_df - weighted_df_T1_metabolome_df) / weighted_df_T2_metabolome_df
p_values = []
for col in features:
    real_diff = real_diffs[col].mean()  # Mean difference for the current feature
    permuted_diffs = []
    # Calculate differences for the current feature
    differences = (weighted_df_T2_metabolome_df[col] - weighted_df_T1_metabolome_df[col]) / weighted_df_T2_metabolome_df[col]
    for _ in range(num_permutations):
        # Shuffle the differences
        shuffled_diffs = np.random.permutation(differences)
        perm_diff = shuffled_diffs.mean()
        permuted_diffs.append(perm_diff)
    p_value = np.sum(np.array(permuted_diffs) >= real_diff) / num_permutations
    p_values.append(p_value)
# FDR correction
fdr_corrected_pvals = multipletests(p_values, method='fdr_bh')[1]
# Display results
for feature, diff, raw_pval, corr_pval in zip(features, real_diffs.mean(), p_values, fdr_corrected_pvals):
    print(f"Feature {feature}: Mean Difference = {diff:.5f}, Raw P-value = {raw_pval:.5f}, FDR Corrected P-value = {corr_pval:.5f}")




#############################
from scipy.spatial.distance import pdist, squareform
from skbio.stats.distance import permanova
from skbio import DistanceMatrix
#df_before = weighted_df_T1_metabolome_df
#df_after = weighted_df_T2_metabolome_df
df_after  = weighted_df_T1_microbiome
df_before = weighted_df_T2_microbiome
# Ensure they have the same columns (NaN filled with zeros for simplicity)
combined_data = pd.concat([df_before, df_after], ignore_index=True).fillna(0)
# Compute pairwise distance matrix
#distance_matrix = pdist(combined_data, metric='euclidean')
distance_matrix = pdist(combined_data, metric='Jaccard') # BrayCurtis
distance_matrix = squareform(distance_matrix)
distance_matrix = DistanceMatrix(squareform(distance_matrix))
# Create a grouping vector
grouping = ['Before'] * len(df_before) + ['After'] * len(df_after)
# Perform PERMANOVA
result = permanova(distance_matrix, grouping, permutations=1)
print(result)



from scipy.spatial.distance import pdist, squareform
from skbio.stats.distance import permanova
from skbio import DistanceMatrix
#df_before = weighted_df_T1_metabolome_df
#df_after = weighted_df_T2_metabolome_df
#df_after  = unweighted_df_T1_microbiome
#df_before = unweighted_df_T2_microbiome

df_after  = weighted_df_T1_microbiome
df_before = weighted_df_T2_microbiome
# Ensure they have the same columns (NaN filled with zeros for simplicity)
combined_data = pd.concat([df_before, df_after], ignore_index=True).fillna(0)
# Compute pairwise distance matrix
#distance_matrix = pdist(combined_data, metric='euclidean')
distance_matrix = pdist(combined_data, metric='BrayCurtis') # BrayCurtis #
distance_matrix = squareform(distance_matrix)
distance_matrix = DistanceMatrix(squareform(distance_matrix))
# Create a grouping vector
grouping = ['Before'] * len(df_before) + ['After'] * len(df_after)
# Perform PERMANOVA
result = permanova(distance_matrix, grouping, permutations=10)
print(result)


##################################

scaler =StandardScaler()
weighted_df_T1_metabolome_df = pd.DataFrame(scaler.fit_transform(weighted_df_T1_microbiome), columns=weighted_df_T1_microbiome.columns)

scaler =StandardScaler()
weighted_df_T2_metabolome_df = pd.DataFrame(scaler.fit_transform(weighted_df_T2_microbiome), columns=weighted_df_T2_microbiome.columns)

#weighted_df_T1_metabolome_df = weighted_df_T1_microbiome
#weighted_df_T2_metabolome_df  = weighted_df_T2_microbiome

weighted_df_T1_microbiome
weighted_df_T2_microbiome

import numpy as np
from statsmodels.stats.multitest import multipletests
num_permutations = 1000
features = weighted_df_T1_metabolome_df.columns
num_features = len(features)
real_diffs = (weighted_df_T1_metabolome_df - weighted_df_T2_metabolome_df) / weighted_df_T1_metabolome_df
p_values = []
#permuted_matrix_3 = weighted_df_T2_microbiome
for col in features:
    real_diff = real_diffs[col].mean()  # Mean difference for the current feature
    permuted_diffs = []
    for _ in range(num_permutations):
        permuted_matrix_3 = np.random.permutation(weighted_df_T1_metabolome_df[col].values)
        permuted_matrix_4 = np.random.permutation(weighted_df_T2_metabolome_df[col].values)
        perm_diff = ((permuted_matrix_3 - permuted_matrix_4) / permuted_matrix_3).mean()
        permuted_diffs.append(perm_diff)
    p_value = np.sum(np.array(permuted_diffs) >= real_diff) / num_permutations
    p_values.append(p_value)
# FDR correction
fdr_corrected_pvals = multipletests(p_values, method='fdr_bh', maxiter=-1)[1]
for feature, diff, pval in zip(features, real_diffs.mean(), fdr_corrected_pvals):
    print(f"Feature microbiome {feature}: Mean Difference = {diff:.5f}, Corrected P-value = {pval:.5f}")


#######################

import numpy as np
from statsmodels.stats.multitest import multipletests
num_permutations = 1000
features = unweighted_df_T1_metabolome.columns
num_features = len(features)
real_diffs = (unweighted_df_T1_metabolome - unweighted_df_T2_metabolome) / unweighted_df_T2_metabolome
p_values = []
for col in features:
    real_diff = real_diffs[col].mean()  # Mean difference for the current feature
    permuted_diffs = []
    for _ in range(num_permutations):
        permuted_matrix_3 = np.random.permutation(unweighted_df_T1_metabolome[col].values)
        permuted_matrix_4 = np.random.permutation(unweighted_df_T2_metabolome[col].values)
        perm_diff = ((permuted_matrix_3 - permuted_matrix_4) / permuted_matrix_4).mean()
        permuted_diffs.append(perm_diff)
    p_value = np.sum(np.array(permuted_diffs) >= real_diff) / num_permutations
    p_values.append(p_value)
# FDR correction
fdr_corrected_pvals = multipletests(p_values, method='bonferroni', maxiter=-1)[1]
for feature, diff, pval in zip(features, real_diffs.mean(), fdr_corrected_pvals):
    print(f"Feature {feature}: Mean Difference = {diff:.5f}, Corrected P-value = {pval:.5f}")


##############
import seaborn as sns
from scipy.stats import ranksums, wilcoxon, mannwhitneyu, shapiro, ttest_ind
import os
control = weighted_df_control_metabolome
patient_T1 = weighted_df_T1_metabolome
patient_T2 = weighted_df_T2_metabolome
################# Annotated Box ###############
def is_normal(data):
    _, p_value = shapiro(data)
    return p_value > 0.05

# Create an empty DataFrame to store results
results = pd.DataFrame(columns=['Comparison', 'p-value'])
output_directory = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Annotated_Box'
# Loop through each column
for column in control.columns[0:]:
    data_group1 = control[column]
    data_group2 = patient_T1[column]
    data_group3 = patient_T2[column]
    # Create a DataFrame for the data
    data = pd.DataFrame({'Control': data_group1, 'Patient at T1': data_group2, 'Patient at T2': data_group3})
    # Create a box plot using Seaborn
    plt.figure(figsize=(10, 8))
    #ax = sns.stripplot(data=data)
    ax = sns.boxplot(data=data)
    # Perform the Wilcoxon rank-sum tests for all pairwise combinations
    groups = [data_group1, data_group2, data_group3]
    # Find the maximum length among the groups
    max_length = max(len(group) for group in groups)
    # Pad the shorter groups to match the maximum length with NaN values
    for i in range(len(groups)):
        if len(groups[i]) < max_length:
            padding = pd.Series([0] * (max_length - len(groups[i])))
            groups[i] = pd.concat([groups[i], padding], ignore_index=True)  # Now, all data groups have the same length with padding using 0
    #p_values = []
    log10_p_values_without_adjusting= []
    adjusted_p_value_ = []
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            if is_normal(groups[i]) and is_normal(groups[j]):
            #if i == 0:
                #statistic, p_value = mannwhitneyu(groups[i], groups[j], alternative = 'less', method = 'exact')
                statistic, p_value = ttest_ind(groups[i], groups[j])
                #log10_p_values_without_adjusting.append(p_value)
                #print("i = ", i , "j = ", j, "p_Value", p_value )
            else:
                statistic, p_value = wilcoxon(groups[i], groups[j], alternative= 'two-sided')
                #statistic, p_value = ranksums(groups[i], groups[j])
                #print('in else', "i = ", i, "j = ", j, "p_value", p_value)
            #statistic, p_value = wilcoxon(grou)
            #log10_p_values_without_adjusting.append(math.log10(p_value))
            log10_p_values_without_adjusting.append(p_value)
    col = 'k'
    # Loop through each comparison
    for i, (x1, x2, y_offset) in enumerate([(0, 1, 2), (2, 0, 8), (1, 2, 5)]):
        y = max(data_group1) + y_offset
        p_value = log10_p_values_without_adjusting[i]
        # Check whether the p-value is from a t-test or Mann-Whitney U test
        test_type = "*" if is_normal(groups[x1]) and is_normal(groups[x2]) else "†"  # if normal and t test = *, otherwise for wilcoxon †
        if p_value < 0.05:
            # Set the label text based on the test type
            label = f'p = {p_value:.1e} ({test_type})'
            color = 'red'
        else:
            label = f'p = {p_value:.1e} ({test_type})'
            color = 'blue'
        # Plot and label the p-value
        plt.plot([x1, x1, x2, x2], [y, y + 2, y + 2, y], lw=1.5, c=col)
        plt.text((x1 + x2) * .5, y + 2, label, ha='center', va='bottom', color=color)
        results.loc[f'{column} - {data.columns[x1]} vs {data.columns[x2]}'] = [f'{column}',log10_p_values_without_adjusting[i]]
    plt.subplots_adjust(top=0.85, bottom=0.8, left=0.93, right=0.95)
    # Add labels
    plt.xticks(range(len(data.columns)), data.columns, fontsize = 20)
    #plt.title('Data spread comparison for ' + column, fontsize=19)
    #plt.ylabel('log10(rel.ab) for ' + column, fontsize=16.5, labelpad=2)
    plt.ylabel(column, fontsize=20, labelpad=2)
    plt.tight_layout()
    plt.show()
    # Save the plot with a corresponding label
    #plot_filename = os.path.join(output_directory, f'log10_plot_{column}.pdf')
    plot_filename = os.path.join(output_directory, f'plot_{column}.png')
    plt.savefig(plot_filename)



############### #####################

# Define the equation parts
#main_eq = r"$K_{i,j} = e^{-\gamma{||a_{i}-b_{j}||^2}}$"
main_eq = r"$K_{i,j} = e^{-\gamma{||a_{i}-b_{j}||^2}}$"
part_a = r"$a_i$ is the $i-th$ row in matrix A,"
part_b = r"$b_j$ is the $j-th$ row of matrix B,"
gamma = r"$\gamma$ is the parameter of Gaussian Kernel"
# Combine the parts with adequate spacing for the explanatory text
explanation_text = "Where:\n\n" + part_a + "\n" + part_b + "\n" + gamma
# Plotting the equation and explanation
fig, ax = plt.subplots(figsize=(6, 2.5))
#Set the size for the main equation larger
ax.text(-0.05, 0.8, main_eq, size=25, ha='left', va='center')
# Use the regular size for the explanatory text
ax.text(-0.05, 0.2, explanation_text, size=18, ha='left', va='center')
ax.axis('off')
plt.tight_layout()
plt.show()
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Kernel_equation.png')

##########

main_eq = r"$W_{i,j} = \omega_{j} \times M_{i,j}$"
part_a = r"Weighted matrix M for all $i,j$ values,"
part_b = r"$\omega_j$ are list of weights for each $j$,"
gamma = r"$M_{i,j}$ is the Matrix with features"
# Combine the parts with adequate spacing for the explanatory text
explanation_text = "Where:\n\n" + part_a + "\n" + part_b + "\n" + gamma
# Plotting the equation and explanation
fig, ax = plt.subplots(figsize=(4, 2.5))
#Set the size for the main equation larger
ax.text(-0.05, 0.8, main_eq, size=25, ha='left', va='center')
# Use the regular size for the explanatory text
ax.text(-0.05, 0.2, explanation_text, size=18, ha='left', va='center')
ax.axis('off')
plt.tight_layout()
plt.show()
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Weighted_equation.png')



##############
import numpy as np
from skbio.stats.distance import DistanceMatrix
from skbio.stats.distance import permanova
# Your provided distance matrices
dist_control_T1 = np.array(specific_matrix)  # the first 2D array you provided
dist_control_T2 = np.array(specific_matrix_2)  # the second 2D array you provided
dist_control_T1

specific_matrix
specific_matrix_2
# Combine distance matrices
combined_distance_matrix = np.vstack((dist_control_T1, dist_control_T2))
combined_distance_matrix = np.vstack((np.hstack((specific_matrix, np.zeros_like(specific_matrix))),
                                      np.hstack((np.zeros_like(specific_matrix_2), specific_matrix_2))))
group_labels = ['T1'] * 5000 + ['T2'] * 5000
# Create a combined distance matrix
dm = DistanceMatrix(combined_distance_matrix)
# Assign group labels for each sample
# Assuming the matrices are of the same size
labels = ['T1'] * len(dist_control_T1) + ['T2'] * len(dist_control_T2)
# Perform PERMANOVA
results = permanova(dm, labels, permutations=1000)
print(results)





import numpy as np
# Generate synthetic data: 10 samples with 5 species each
np.random.seed(42)
data = np.random.randint(0, 10, (5, 5))
data
def bray_curtis_distance(x, y):
    numerator = np.sum(np.abs(x - y))
    denominator = np.sum(x + y)
    return numerator / denominator
# Calculate Bray-Curtis dissimilarity matrix
num_samples = data.shape[0]
bray_curtis_matrix = np.zeros((num_samples, num_samples))
for i in range(num_samples):
    for j in range(num_samples):
        bray_curtis_matrix[i, j] = bray_curtis_distance(data[i], data[j])
print(bray_curtis_matrix)


#print(kernel_matrices)
#### I need to calculate the Matrix Norms
# is smaller is the matrix norm that means the observed matrices are closer to each other, which is what we expect in any therapy
'''
import numpy as np
from scipy.stats import mannwhitneyu
import matplotlib.pyplot as plt

flat_K_XY1 = K_XY_1.flatten()
flat_K_XY2 = K_XY_2.flatten()

# Mann-Whitney U Test
stat, p_value = mannwhitneyu(flat_K_XY1, flat_K_XY2, alternative='two-sided')
print(f"Statistic: {stat}, P-value: {p_value}")

# Visualization
plt.figure(figsize=(10,5))
plt.hist(flat_K_XY1, bins=50, alpha=0.5, label='K_XY1')
plt.hist(flat_K_XY2, bins=50, alpha=0.5, label='K_XY2')
plt.legend()
plt.title('Distribution of Kernel Values')
plt.xlabel('Kernel Value')
plt.ylabel('Frequency')
plt.show()


D_XY = np.sqrt(-2 * K_XY + np.sum(K_XY, axis=1).reshape(-1, 1) + np.sum(K_XY, axis=0))

print(D_XY)

'''
#############    This calculated kernel Trick              #####

print(weighted_df_T1_metabolome)
print(weighted_df_T2_metabolome)
def rbf_kernel(x, y, gamma):
    distance = np.linalg.norm(x - y)**2
    return np.exp(-gamma * distance)

#len(weighted_df_control_metabolome)
#weighted_df_control_metabolome.values
#kernel_matrix = np.zeros((len(weighted_df_control_metabolome), len(weighted_df_T1_metabolome)))
kernel_matrix_after_therapy = np.zeros((len(weighted_df_control_metabolome), len(weighted_df_T2_metabolome)))
#gamma = 0.6872244565316409 # before therapy
gamma = 0.08170809198120636
for i, x in enumerate(weighted_df_control_metabolome.values):
    for j, y in enumerate(weighted_df_T2_metabolome.values):
        kernel_matrix_after_therapy[i, j] = rbf_kernel(x, y, gamma)

print(kernel_matrix_after_therapy)

def rbf_kernel(x, y, gamma):
    distance = np.linalg.norm(x - y)**2
    return np.exp(-gamma * distance)

#len(unweighted_df_control_metabolome)
#unweighted_df_control_metabolome.values
#kernel_matrix_unweighted= np.zeros((len(unweighted_df_control_metabolome), len(unweighted_df_T1_metabolome)))
kernel_matrix_unweighted_after_therapy = np.zeros((len(unweighted_df_control_metabolome), len(unweighted_df_T2_metabolome)))
# gamma = 0.0671131853950317 # before therapy
gamma = 0.021698356286811615
for i, x in enumerate(weighted_df_control_metabolome.values):
    for j, y in enumerate(weighted_df_T1_metabolome.values):
        kernel_matrix_unweighted_after_therapy[i, j] = rbf_kernel(x, y, gamma)

print(kernel_matrix_unweighted_after_therapy)


######################## Matrix Norm   #########
from numpy import linalg as LA

k_value_1 = np.array(kernel_matrix_after_therapy)
k_value_2 = np.array(kernel_matrix_unweighted_after_therapy)
# Compute Frobenius norms
norm_K_XY_1 = np.linalg.norm(k_value_1, 'fro')
norm_K_XY_2 = np.linalg.norm(k_value_2, 'fro')
print("Frobenius norm of K_XY_1:", norm_K_XY_1)
print("Frobenius norm of K_XY_2:", norm_K_XY_2)
# Compare the norms
if norm_K_XY_1 < norm_K_XY_2:
    print("K_XY_1 is smaller in terms of its Frobenius norm.")
elif norm_K_XY_1 > norm_K_XY_2:
    print("K_XY_2 is smaller in terms of its Frobenius norm.")
else:
    print("Both matrices have the same Frobenius norm.")

##################
head_control_metabolome=pd.DataFrame(weighted_df_control_metabolome.head())
head_T1_metabolome=pd.DataFrame(weighted_df_T1_metabolome.head())
head_T1_metabolome.columns
head_control_metabolome.columns
head_T1_metabolome = head_T1_metabolome[head_control_metabolome.columns]
import numpy as np
def rbf_kernel(x, y, gamma):
    distance = np.linalg.norm(x - y) ** 2
    return np.exp(-gamma * distance)
# Assuming you have already defined the DataFrames like 'weighted_df_control_metabolome', 'weighted_df_T1_metabolome', etc.
pairs = [
    ('head_control_metabolome', 'head_T1_metabolome', 0.6872244565316409)
#    ('weighted_df_control_metabolome', 'weighted_df_T2_metabolome', 0.08170809198120636),
#    ('weighted_df_control_microbiome', 'weighted_df_T1_microbiome', 0.34848852917212014),
#    ('weighted_df_control_microbiome', 'weighted_df_T2_microbiome', 0.2237128493344109),
#    ('unweighted_df_control_metabolome', 'unweighted_df_T1_metabolome', 0.0671131853950317),
#    ('unweighted_df_control_metabolome', 'unweighted_df_T2_metabolome', 0.021698356286811615),
#    ('unweighted_df_control_microbiome', 'unweighted_df_T1_microbiome', 0.03012942254855362),
#    ('unweighted_df_control_microbiome', 'unweighted_df_T2_microbiome', 0.016114756306931967)
]
kernel_matrices = {}
for pair in pairs:
    df1_name, df2_name, gamma = pair
    df1 = globals()[df1_name]
    df2 = globals()[df2_name]
    kernel_matrix = np.zeros((len(df1), len(df2)))
    for i, x in enumerate(df1.values):
        for j, y in enumerate(df2.values):
            kernel_matrix[i, j] = rbf_kernel(x, y, gamma)
            print(" ith index is = ", head_control_metabolome.columns[i], " jth index is = " , head_T1_metabolome.columns[j] ," kernel matrix = " , rbf_kernel(x,y,gamma))
    kernel_matrices[(df1_name, df2_name)] = kernel_matrix
    # To access the kernel matrix for a specific pair, use:
    kernel_matrices[('weighted_df_control_metabolome', 'weighted_df_T1_metabolome')]


###########


import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform
from skbio.stats.distance import mantel

# Synthesize datasets
np.random.seed(0)
samples = 100
features = 10

data1 = np.random.rand(samples, features)
data2 = np.random.rand(samples, features)

# Compute pairwise distance matrices for each feature
distance_matrices1 = [squareform(pdist(data1[:, [i]], metric='euclidean')) for i in range(features)]
distance_matrices2 = [squareform(pdist(data2[:, [i]], metric='euclidean')) for i in range(features)]

# Perform Mantel test for each combination
correlation_matrix = np.zeros((features, features))

for i in range(features):
    for j in range(features):
        corr_coeff, _, _ = mantel(distance_matrices1[i], distance_matrices2[j], method='pearson', permutations=999)
        correlation_matrix[i, j] = corr_coeff
# Visualize
sns.heatmap(correlation_matrix, annot=True, cmap='viridis', vmin=-0.1, vmax=0.1)
plt.xlabel('Features from Data2')
plt.ylabel('Features from Data1')
plt.show()

