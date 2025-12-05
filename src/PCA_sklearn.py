
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # Importing 3D plotting module
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

# Create DataFrames for the three groups (replace with your actual data)
'''
data_group1 = pd.DataFrame({
    'BMI': [16.10, 11.26, 14.95, 14.67],
    'butyrate': [2.187, 1.984, 6.043, 2.404],
    'propionate': [2.881, 2.599, 4.411, 2.161],
    'hydroxytryptophan': [0.035, 0.078, 0.057, 0.044],
    'GABA': [0.952, 3.208, 3.541, 1.206],
    'tyramine': [4.832, 20.234, 2.886, 3.705]
})

data_group2 = pd.DataFrame({
    'BMI': [22.83, 20.15, 24.71, 21.32],
    'butyrate': [1.418, 3.232, 0.767, 2.789],
    'propionate': [1.561, 3.222, 1.188, 2.125],
    'hydroxytryptophan': [0.028, 0.082, 0.165, 0.089],
    'GABA': [1.577, 1.941, 1.127, 1.600],
    'tyramine': [2.578, 5.507, 2.401, 2.505]
})

data_group3 = pd.DataFrame({
    'BMI': [12.83, 20.15, 24.71, 34.32],
    'butyrate': [2.418, 5, 0.767, 2.789],
    'propionate': [2.561, 7, 1.188, 3],
    'hydroxytryptophan': [0.04, 0.082, 2, 0.089],
    'GABA': [1.9, 1.941, 5, 1.600],
    'tyramine': [2.4, 5.507, 2.401, 5]
})

'''
#control = pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt", delimiter = '\t')
control = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/full_metagenomic_metabolimic_per_subject_data_control.txt',sep='\s+')
#print(control)
keys = control.columns.tolist()
values=control.iloc[0:].to_numpy()
#control_dic = dict(zip(keys,values.T))
cancer = dict(zip(keys,values.T))
#print (cancer)
pd_cancer= pd.DataFrame(cancer)
#print("pd_cancer", pd_cancer)

#control_1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')
control_1 = pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/full_metagenomic_metabolimic_per_subject_data_patient_T1.txt", delimiter = '\t')
#print(control)
keys = control_1.columns.tolist()
values=control_1.iloc[0:].to_numpy()
#control_dic = dict(zip(keys,values.T))
cancer_1 = dict(zip(keys,values.T))
pd_cancer_1=pd.DataFrame(cancer_1)

control_2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/full_metagenomic_metabolimic_per_subject_data_patient_T2.txt',sep='\s+')
#print(control)
keys = control_2.columns.tolist()
values=control_2.iloc[0:].to_numpy()
#control_dic = dict(zip(keys,values.T))
cancer_2 = dict(zip(keys,values.T))
pd_cancer_2=pd.DataFrame(cancer_2)

# Combine both group data into a single DataFrame
combined_data = pd.concat([pd_cancer, pd_cancer_1, pd_cancer_2])

# Combine all group data into a single DataFrame
#combined_data = pd.concat([data_group1, data_group2, data_group3])

# Standardize the data
scaler = StandardScaler()
scaled_data_withNAN = scaler.fit_transform(combined_data)
imputer = SimpleImputer(missing_values=np.nan,strategy='mean')
scaled_data = imputer.fit_transform(scaled_data_withNAN)
print(scaled_data)


# Perform PCA
pca = PCA(n_components=3)  # Set n_components to 3 for 3D visualization
pca_result = pca.fit_transform(scaled_data)

# Create a DataFrame for the PCA results
pca_df = pd.DataFrame(pca_result, columns=[f'PC{i+1}' for i in range(pca_result.shape[1])])

# Calculate the percentage of variance explained by each component
per_var = np.round(pca.explained_variance_ratio_ * 100, decimals=1)

# Create a 3D scatter plot for visualization
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

'''
# Scatter plots for each group
group1_pca = pca_df.iloc[:data_group1.shape[0]]
group2_pca = pca_df.iloc[data_group1.shape[0]:data_group1.shape[0] + data_group2.shape[0]]
group3_pca = pca_df.iloc[data_group1.shape[0] + data_group2.shape[0]:]
'''
group1_pca = pca_df.iloc[:pd_cancer.shape[0]]
group2_pca = pca_df.iloc[pd_cancer.shape[0]:pd_cancer.shape[0] + pd_cancer_2.shape[0]]
group3_pca = pca_df.iloc[pd_cancer.shape[0] + pd_cancer_2.shape[0]:]

scatter_group1 = ax.scatter(group1_pca['PC1'], group1_pca['PC2'], group1_pca['PC3'], label='Control', cmap='coolwarm', marker='^')
scatter_group2 = ax.scatter(group2_pca['PC1'], group2_pca['PC2'], group2_pca['PC3'], label='Before therapy', cmap='coolwarm', marker='*')
scatter_group3 = ax.scatter(group3_pca['PC1'], group3_pca['PC2'], group3_pca['PC3'], label='After therapy', cmap='coolwarm', marker='o')

# Set labels and legend
ax.set_title('PCA Visualization of Group Separation (3D)')
ax.set_xlabel(f'PC1 - {per_var[0]}%')
ax.set_ylabel(f'PC2 - {per_var[1]}%')
ax.set_zlabel(f'PC3 - {per_var[2]}%')
ax.legend()
# Annotate variance explained in each component
#for i in range(len(per_var)):
#    ax.text(0.05, 0.9 - i*0.05, f'PC{i+1}: {per_var[i]}%', transform=ax.transAxes, color='gray')
plt.show()
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/three_D_PCA_control_patient_T1_patient_T2.pdf')



################################
 #### perfect working for two data sets
################################
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Create DataFrames for both groups (replace with your actual data)
data_group1 = pd.DataFrame({
    'BMI': [16.10, 11.26, 14.95, 14.67],
    'butyrate': [2.187, 1.984, 6.043, 2.404],
    'propionate': [2.881, 2.599, 4.411, 2.161],
    'hydroxytryptophan': [0.035, 0.078, 0.057, 0.044],
    'GABA': [0.952, 3.208, 3.541, 1.206],
    'tyramine': [4.832, 20.234, 2.886, 3.705]
})

data_group2 = pd.DataFrame({
    'BMI': [22.83, 20.15, 24.71, 21.32],
    'butyrate': [1.418, 3.232, 0.767, 2.789],
    'propionate': [1.561, 3.222, 1.188, 2.125],
    'hydroxytryptophan': [0.028, 0.082, 0.165, 0.089],
    'GABA': [1.577, 1.941, 1.127, 1.600],
    'tyramine': [2.578, 5.507, 2.401, 2.505]
})

# Combine both group data into a single DataFrame
combined_data = pd.concat([data_group1, data_group2])

# Standardize the data
scaler = StandardScaler()
scaled_data = scaler.fit_transform(combined_data)

# Perform PCA
pca = PCA()
pca_result = pca.fit_transform(scaled_data)

# Create a DataFrame for the PCA results
pca_df = pd.DataFrame(pca_result, columns=[f'PC{i+1}' for i in range(pca_result.shape[1])])

# Calculate the percentage of variance explained by each component
per_var = np.round(pca.explained_variance_ratio_ * 100, decimals=1)

# Create separate scatter plots for each group
group1_pca = pca_df.iloc[:data_group1.shape[0]]
group2_pca = pca_df.iloc[data_group1.shape[0]:]

# Visualize the PCA results using scatter plots
plt.figure(figsize=(10, 6))
scatter_group1 = plt.scatter(group1_pca['PC1'], group1_pca['PC2'], label='Group 1', cmap='coolwarm')
scatter_group2 = plt.scatter(group2_pca['PC1'], group2_pca['PC2'], label='Group 2', cmap='coolwarm')

plt.title('PCA Visualization of Group Separation')
plt.xlabel(f'PC1 - {per_var[0]}%')
plt.ylabel(f'PC2 - {per_var[1]}%')

# Combine the scatter plots for the legend
handles = [scatter_group1, scatter_group2]
labels = ['Group 1', 'Group 2']
plt.legend(handles, labels, loc='upper right')

# Annotate variance explained in each component
for i in range(len(per_var)):
    plt.annotate(f'PC{i+1}: {per_var[i]}%', (0.05, 0.95 - i*0.05), xycoords='axes fraction', color='gray')

plt.show()




import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Create DataFrames for both groups (replace with your actual data)
data_group1 = pd.DataFrame({
    'BMI': [16.10, 11.26, 14.95, 14.67],
    'butyrate': [2.187, 1.984, 6.043, 2.404],
    'propionate': [2.881, 2.599, 4.411, 2.161],
    'hydroxytryptophan': [0.035, 0.078, 0.057, 0.044],
    'GABA': [0.952, 3.208, 3.541, 1.206],
    'tyramine': [4.832, 20.234, 2.886, 3.705]
})

data_group2 = pd.DataFrame({
    'BMI': [22.83, 20.15, 24.71, 21.32],
    'butyrate': [1.418, 3.232, 0.767, 2.789],
    'propionate': [1.561, 3.222, 1.188, 2.125],
    'hydroxytryptophan': [0.028, 0.082, 0.165, 0.089],
    'GABA': [1.577, 1.941, 1.127, 1.600],
    'tyramine': [2.578, 5.507, 2.401, 2.505]
})

# Combine both group data into a single DataFrame
combined_data = pd.concat([data_group1, data_group2])

# Standardize the data
scaler = StandardScaler()
scaled_data = scaler.fit_transform(combined_data)

# Perform PCA
pca = PCA()
pca_result = pca.fit_transform(scaled_data)

# Create a DataFrame for the PCA results
pca_df = pd.DataFrame(pca_result, columns=[f'PC{i+1}' for i in range(pca_result.shape[1])])

# Calculate the percentage of variance explained by each component
per_var = np.round(pca.explained_variance_ratio_ * 100, decimals=1)

# Visualize the PCA results using a scatter plot
plt.figure(figsize=(10, 6))
scatter = plt.scatter(pca_df['PC1'], pca_df['PC2'], c=np.arange(len(pca_df)), cmap='coolwarm')
plt.title('PCA Visualization of Group Separation')
plt.xlabel(f'PC1 - {per_var[0]}%')
plt.ylabel(f'PC2 - {per_var[1]}%')

# Create colorbar and legend
cbar = plt.colorbar(scatter)
cbar.set_label('Data Point Index')
plt.legend(loc='upper right')

# Annotate variance explained in each component
for i in range(len(per_var)):
    plt.annotate(f'PC{i+1}: {per_var[i]}%', (0.05, 0.95 - i*0.05), xycoords='axes fraction', color='gray')

plt.show()



#####
######


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Create DataFrames for both groups (replace with your actual data)
data_group1 = pd.DataFrame({
    'BMI': [16.10, 11.26, 14.95, 14.67],
    'butyrate': [2.187, 1.984, 6.043, 2.404],
    'propionate': [2.881, 2.599, 4.411, 2.161],
    'hydroxytryptophan': [0.035, 0.078, 0.057, 0.044],
    'GABA': [0.952, 3.208, 3.541, 1.206],
    'tyramine': [4.832, 20.234, 2.886, 3.705]
})

data_group2 = pd.DataFrame({
    'BMI': [22.83, 20.15, 24.71, 21.32],
    'butyrate': [1.418, 3.232, 0.767, 2.789],
    'propionate': [1.561, 3.222, 1.188, 2.125],
    'hydroxytryptophan': [0.028, 0.082, 0.165, 0.089],
    'GABA': [1.577, 1.941, 1.127, 1.600],
    'tyramine': [2.578, 5.507, 2.401, 2.505]
})

# Combine both group data into a single DataFrame
combined_data = pd.concat([data_group1, data_group2])

# Standardize the data
scaler = StandardScaler()
scaled_data = scaler.fit_transform(combined_data)

# Perform PCA
pca = PCA()
pca_result = pca.fit_transform(scaled_data)

# Create a DataFrame for the PCA results
pca_df = pd.DataFrame(pca_result, columns=[f'PC{i+1}' for i in range(pca_result.shape[1])])

# Visualize the PCA results using a scatter plot
plt.figure(figsize=(10, 6))
plt.scatter(pca_df['PC1'], pca_df['PC2'], c=['blue']*len(data_group1) + ['red']*len(data_group2))
plt.title('PCA Visualization of Group Separation')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.legend(['Group 1', 'Group 2'])
plt.show()




import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
#matplotlib inline



########################


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

#control = pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt", delimiter = '\t')
control = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')
#print(control)
keys = control.columns.tolist()
values=control.iloc[0:].to_numpy()
#control_dic = dict(zip(keys,values.T))
cancer = dict(zip(keys,values.T))
#print (cancer)
pd_cancer= pd.DataFrame(cancer)
#print("pd_cancer", pd_cancer)

control_1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')
#print(control)
keys = control_1.columns.tolist()
values=control_1.iloc[0:].to_numpy()
#control_dic = dict(zip(keys,values.T))
cancer_1 = dict(zip(keys,values.T))
pd_cancer_1=pd.DataFrame(cancer_1)

control_2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')
#print(control)
keys = control_2.columns.tolist()
values=control_2.iloc[0:].to_numpy()
#control_dic = dict(zip(keys,values.T))
cancer_2 = dict(zip(keys,values.T))
pd_cancer_2=pd.DataFrame(cancer_2)


# Combine both group data into a single DataFrame
combined_data = pd.concat([pd_cancer, pd_cancer_1, pd_cancer_2])

# Standardize the data
scaler = StandardScaler()
scaled_data = scaler.fit_transform(combined_data)

# Perform PCA
pca = PCA()
pca_result = pca.fit_transform(scaled_data)

# Create a DataFrame for the PCA results
pca_df = pd.DataFrame(pca_result, columns=[f'PC{i+1}' for i in range(pca_result.shape[1])])

# Visualize the PCA results using a scatter plot
plt.figure(figsize=(10, 6))
plt.scatter(pca_df['PC1'], pca_df['PC2'],pca_df['PC3'], c=['blue']*len(pd_cancer) + ['red']*len(pd_cancer_1)+['green']*len(pd_cancer_2))
plt.title('PCA Visualization of Group Separation')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.legend(['Group 1', 'Group 2', 'Group3'])
plt.show()


#print(control_dic.keys())
len(cancer)

pca= PCA(n_components=2)
pca_result=pca.fit_transform(values)
pca_df= pd.DataFrame(data=pca_result,columns=['PC1','PC2'])

fig=plt.scatter(pca_df['PC1'],pca_df['PC2'])
plt.figure(figsize= (10,10))
plt.xlabel("Principal Component 1 ")
plt.ylabel("Principal Component 2")
plt.title('Principal Component Analysis')
plt.show()

#from sklearn.datasets import load_breast_cancer

#cancer = load_breast_cancer()
#type(cancer)
#cancer
#cancer.head(6)
#cancer.keys()

#print(cancer['DESCR'])

df=pd.DataFrame(cancer['BMI'],columns=cancer['keys'])

#df.head(5)

from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import StandardScaler

scaler=StandardScaler()
scaler.fit(df)

print(scaler)
StandardScaler(copy=True,with_mean=True,with_std=True)
scaled_data =scaler.transform(df)
#scaled_data

from sklearn.decomposition import PCA
pca=PCA(n_components=2)
pca.fit(scaled_data)

x_pca = pca.transform(scaled_data)

scaled_data.shape

x_pca.shape

print(scaled_data)

print(x_pca)

plt.figure(figsize=(10,10))
plt.scatter(x_pca[:,0],x_pca[:,1],c=cancer['serotonin'])
plt.xlabel('First principle component')
plt.ylabel('Second principle component')
plt.show()

