
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
import statistics
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import plotly.express as px
import seaborn as sns

import csv
# Read the first dataset
#data1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_controls_Metadata.txt', delimiter='\t') # I had to convert it to the tab separated form.
#data1.to_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt",sep='\t',index=False)
#data1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_controls_Metadata.txt', delimiter='\t')
data1=pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',delimiter='\t')
# Read the second dataset
data2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt', delimiter='\t')

data1.reset_index(drop=True,inplace=True)
data2.reset_index(drop=True,inplace=True)


# Combine the two datasets
combined_data = pd.concat([data1, data2], axis=1)

# Save the combined data to a new file
combined_data.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/full_metagenomic_metabolimic_per_subject_data_control.txt', sep='\t', index=False)

openfile = "/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Transposed_to_the_file_of_label_as_column_name_selected_mat_genus_high_prevelance_control.txt"
with open(openfile, 'r') as file:
    pdcsv_file_read= pd.read_csv(file, delimiter='\t')

#print(pdcsv_file_read)
datar = np.array(pdcsv_file_read)
# Convert the list to a NumPy array
data_array = np.array(datar)

#print(data_array)
print(type(data_array))
print(data_array.ndim)
print("########")

print(data_array)
# Transpose the array to change rows into columns and columns into rows
transposed_array = data_array.T

# Flatten the transposed array to obtain a 1-dimensional array
flattened_array = transposed_array.flatten()

# Convert the 1-dimensional array to a 1-dimensional list
result_list = flattened_array.tolist()

print(result_list)



'''
print (datar)
    read_line = file.readlines(delimiter='\t')
    print (read_line)
for eachline in read_line:
'''

# Synthetic dataset
data = np.array([[1, 'A', 5, 10],
                 [2, 'B', 7, 12],
                 [3, 'C', 0, 15],
                 [4, 'D', 8, 18],
                 [5, 'E', 6, 11]])

print (data)
colms = ['ID', 'Category', 'Feature1', 'Feature2'] # I can find the first row to get the labels to make it generic
data_df = pd.DataFrame(data, columns=colms)

# One-hot encode the 'Category' column
data_df = pd.get_dummies(data_df, columns=['Category'])

# Replace 'None' and 0 with np.nan
data_df.replace({'None': np.nan, 0: np.nan}, inplace=True)

# Convert numeric colms to appropriate data types (integers and floats)
numeric_colms = data_df.select_dtypes(include=[np.number]).columns
data_df[numeric_colms] = data_df[numeric_colms].astype(float)

# Check for occurrences of np.nan (including both 'None' and 0) in each numeric feature
for col_name in data_df.columns:
    column_values = data_df[col_name]
    if any(pd.isnull(value) or value == 0 for value in column_values):
        # Calculate the mean of the feature (ignoring np.nan values)
        feature_mean = np.nanmean(column_values)

        # Replace np.nan and 0 values with the calculated mean
        data_df[col_name].fillna(feature_mean, inplace=True)
        data_df[col_name].replace(0, feature_mean, inplace=True)

#print(data_df)

empty_value_remover= SimpleImputer(strategy="mean")
#print(empty_value_remover)

category_column= [col for col in data_df.columns if col.startswith('Category_')]
data_df[category_column]= empty_value_remover.fit_transform(data_df[category_column]) # .values.reshape(-1,1))[:,0]
#data_df[numeric_column] = empty_value_remover.fit_transform(data_df[numeric_column])
#print(data_df)

#Standarization
standard = StandardScaler()
data_df[category_column]=standard.fit_transform(data_df[category_column])
#print(data_df)

# Now the question is to choose principal components we can automate the process for them to be chosen and then decide on the results

def de_correlation(df):
    copy_data_df = df.copy() # reserving a dataframe for data_df
    for col in df.columns:
        #copy_data_df[col]=df[col].sample(len(df)).values
        copy_data_df[col]=np.random.permutation(df[col]) # to make sure the size of rows is intact
    return copy_data_df

# PCA for data as initialization and variance
pca_data = PCA()
pca_data.fit(data_df)
first_variance = pca_data.explained_variance_ratio_

#print(len(data_df), " first_variance", first_variance)

#Now finding the variance, and for this permutation test is performed to select the best variance due to its explanation capability
permutation_num = 10
#calculated_variance_initialization = np.zeros((permutation_num, len(data_df.colms)))
#calculated_variance_initialization = np.zeros((permutation_num, data_df.shape[1]))
calculated_variance_initialization = np.zeros((permutation_num, len(pca_data.explained_variance_ratio_)))

#print ("first variance", first_variance, '\n', "second variance", calculated_variance_initialization)

#Permutating over several principal components
#print(data_df)
for index in range(permutation_num):
    de_correlator = de_correlation(data_df)
    pca_data.fit(de_correlator)
    #print(pca_data.explained_variance_ratio_, "index =", index )
    #print("calculated_variance_initialization shape:", calculated_variance_initialization.shape)
    #print("pca_data.explained_variance_ratio_ shape:", pca_data.explained_variance_ratio_.shape)
    calculated_variance_initialization[index,:] = pca_data.explained_variance_ratio_

p_value = np.sum(first_variance > calculated_variance_initialization, axis = 0) /permutation_num
#print (p_value)

# Change the style to a predefined style (e.g., 'ggplot', 'seaborn', 'fivethirtyeight', etc.)
plt.style.use('ggplot')
x_values = [int (x) for x in range(len(p_value))]
y_values= p_value
# Create your plot using matplotlib functions (e.g., plt.plot(), plt.scatter(), etc.)
plt.plot(x_values, y_values)
plt.xlabel('X-axis label')
plt.ylabel('Y-axis label')
plt.title('Title of the plot')
plt.show()

 ##### I am going to calculate the index loading, for this I have to calculate the covariance matrix using the following formula

# Since my data has some non-numeric data, I have to extract the numeric data out of it
covariance_matrix = data_df.cov()
#print(covariance_matrix)
eig_val, eig_vec = np.linalg.eig(covariance_matrix)
#print("eigen values", eig_val, "\n", "eigen vector", eig_vec, "\n", "############")
# In order to remove the imaginary part due to numerical artifacts a tolerance factor can be decided and eigenvalues and eigenvectors can checked for them
real_eig_value = np.real(eig_val)
#print(real_eig_value)
real_eig_vector = np.real(eig_vec)
#print(real_eig_vector)
'''
#tolerance = 1e-5
#print(np.isclose(real_eig_value,atol=tolerance))
#real_mask = np.isclose(eig_val,eig_vec, atol=tolerance)
#print(real_mask)
real_eig_val = eig_val.real.copy()
real_eig_val[~real_mask] = 0
print("###################")
print ("real eigen values", real_eig_val)
# for eigenvector
real_eig_vec = eig_vec[:,real_mask]
print("real eigen vectors", real_eig_vec)
'''
r = np.zeros((len(real_eig_vector), covariance_matrix.shape[0]))
#print("r value", r)
for i in range(len(real_eig_vector)):
    for j in range(covariance_matrix.shape[0]):
        r[i][j] = (real_eig_vector[i][j] ** 2 * real_eig_value[i]) # ** 2  / np.sqrt(covariance_matrix[j][j])
print(r)
column_names = list(data_df.columns.values)
print (column_names)
indices_names = [f'PC{i+1}' for i in range(len(r))]
# in order to make one dataframe
index_dataFrame = pd.DataFrame(r,index=indices_names,columns=column_names)

plt.figure(figsize=(10, 13))

#sns.heatmap(index_dataFrame, annot=True,cmap='icefire', center=0, fmt='.2f')
#sns.heatmap(index_dataFrame,annot=True, cmap = 'viridis', center=0, fmt='.2f',linewidths=2)
#sns.heatmap(index_dataFrame,annot=True, cmap = 'Spectral', center=0, fmt='.2f',linewidths=2)
#sns.heatmap(index_dataFrame,annot=True, cmap = 'PiYG', center=0, fmt='.2f',linewidths=2)
#sns.heatmap(index_dataFrame,annot=True, cmap = 'tab20b', center=0, fmt='.2f',linewidths=2)
sns.heatmap(index_dataFrame,annot=True, cmap = 'plasma', center=0, fmt='.2f',linewidths=2)
plt.title("PCA index loadings")
plt.xlabel("original features")
plt.ylabel("Principal Components")
plt.show()


#####
####
##########

