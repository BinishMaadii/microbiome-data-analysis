import pandas as pd
import numpy as np
import random as rd
from sklearn.decomposition import PCA
from sklearn import preprocessing
import matplotlib.pyplot as plt  # NOTE: This was tested with matplotlib v. 2.1.0
from sklearn.preprocessing import MinMaxScaler, StandardScaler

#openfile = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/full_metagenomic_metabolimic_per_subject_data_control.txt'
metadata_file = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt'
with open(metadata_file, 'r') as file:
    mlines = file.readlines()
for mline in mlines[0:1]:
    metabolomic = mline.strip().split("\t")
    #print(mline_data)
#metabolomes = mlines[0]
#print(metabolomic)
metabolomes = [str(value) for value in metabolomic[0].split()]
#print (metabolomic_data)
#metabolomes = preprocessing.scale(metabolomic_data)
print(len(metabolomes),"the values", metabolomes)
metadata_file = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt'
with open(metadata_file, 'r') as file:
    mlines = file.readlines()
for mline in mlines[0:1]:
    genus = mline.strip().split('\t')
print(len(genus), "the values", genus)
openfile = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/full_file.txt'
with open(openfile,'r') as file:
    data= pd.read_csv(openfile,sep='\t',header=0)
# Initialize an empty list to store scaled data
scaled_data_list = []

# Iterate through each row in the DataFrame
for row in data.iterrows():
    row_data = row[1]  # Extract the row data
    # Extract the space-separated string and convert it into a list of floats
    numeric_values = [float(value) for value in row_data[0].split()]
    # Convert the list into a numpy array and reshape it if necessary
    #numeric_array = np.array(numeric_values).reshape(1, -1)
    # Scale the numeric array
    scaled_numeric_array = preprocessing.scale(numeric_values)
    # Combine the scaled numeric data with the remaining integer values
#    scaled_row = np.concatenate((scaled_numeric_array, np.array(row_data[1:])))
    scaled_row=np.concatenate((numeric_values,np.array(row_data[1:])))
    # Append the scaled row to the list
    scaled_data_list.append(scaled_row)

# Convert the list of scaled rows into a numpy array
scaled_data_with_integers = np.array(scaled_data_list)

print(scaled_data_with_integers)

#########################
#
# Perform PCA on the data
#
#########################
# First center and scale the data
scaled_data = preprocessing.scale(scaled_data_with_integers.T)
pca = PCA()  # create a PCA object
pca.fit(scaled_data)  # do the math
pca_data = pca.transform(scaled_data)  # get PCA coordinates for scaled_data

print(type(pca_data))
#########################
#
# Draw a scree plot and a PCA plot
#
#########################

# The following code constructs the Scree plot
per_var = np.round(pca.explained_variance_ratio_*100, decimals=1)
labels = ['PC' + str(x) for x in range(1, len(per_var) + 1)]
'''
plt.bar(x=range(1, len(per_var) + 1), height=per_var, tick_label=labels)
plt.ylabel('Percentage of Explained Variance')
plt.xlabel('Principal Component')
plt.title('Scree Plot')
plt.show()
'''
scaler = StandardScaler()
#scaler=MinMaxScaler(feature_range=(1,200)) # this number depends on the transformed data
normalized_pca_scores=scaler.fit_transform(pca_data)
components_data= [np.mean(scores) for scores in normalized_pca_scores]
# the following code makes a fancy looking plot using PC1 and PC2
pca_df = pd.DataFrame(pca_data, index=[*genus, *metabolomes], columns=labels)
#print(pca_df)
fig=plt.figure(figsize=(16,12))
color_list = ['red','green','blue']
#components_data= [1,2,3]
fig=plt.scatter(pca_df.PC1, pca_df.PC2, c = components_data,cmap='Set1')

colorbar =plt.colorbar(fig)
colorbar.set_label('Component')
fig=plt.title('Metagenomic and Metabolomic data')
fig=plt.xlabel('PC1 - {0}%'.format(per_var[0]))
fig=plt.ylabel('PC2 - {0}%'.format(per_var[1]))

#for sample in pca_df.index:
#   plt.annotate(sample, (pca_df.PC1.loc[sample], pca_df.PC2.loc[sample]))
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/PCA_controls_new.pdf")
