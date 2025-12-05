import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

X = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
Y = [[12, 22, 33], [34, 15, 6], [17, 18, 19]]

# Calculate the size of the correlation matrix
rows = len(X)
cols = len(Y)

# Initialize the correlation matrix
M = np.zeros((rows, cols))

# Calculate the Pearson correlation coefficient between X and Y and fill the correlation matrix
for i in range(rows):
    for j in range(cols):
        correlation_coefficient = np.corrcoef(X[i], Y[j])[0, 1]
        M[i, j] = correlation_coefficient

# Create the heatmap of the correlation matrix
plt.figure(figsize=(8, 6))
sns.heatmap(data=M, annot=True, cmap='coolwarm', square=True)
plt.xlabel('Y Index')
plt.ylabel('X Index')
plt.title('Pearson Correlation Matrix')
plt.show()




############# Here I am calculating the correlation using indices of matrix and calculating the pearson correlation #############
#######################################################################################################################################

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr

prevelance_file= '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/selected_mat_genus_high_prevelance_control.txt'
df= pd.read_csv(prevelance_file, delimiter= '\t')
df_transpose = df.T
df_transpose.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/label_as_column_name_selected_mat_genus_high_prevelance_control.txt', sep='\t', index=False)

prevelance_file= '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/label_as_column_name_selected_mat_genus_high_prevelance_control.txt' # I openned and removed the first two rows (with 0 index and header or labels one)
df= pd.read_csv(prevelance_file, delimiter= '\t')
df_transpose = df.T
df_transpose.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Transposed_to_the_file_of_label_as_column_name_selected_mat_genus_high_prevelance_control.txt', sep='\t', index=False)

#################
#################
import pandas as pd
#metadata_file_transposed = "/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Transposed_cleaned_controls_Metadata.txt"
metadata_file_transposed =  '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/once_more_cleaned_control_metadata.txt' # '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_controls_Metadata.txt'
df=pd.read_csv(metadata_file_transposed, delimiter='\t')
#print(df)
df_retrasnposed= df.T
#print ("##########")
#print(df_retrasnposed)
df_retrasnposed.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/once_more_Transposed_cleaned_controls_Metadata.txt', sep='\t', index=False)

prevelance_file= '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/ReTransposed_cleaned_controls_Metadata.txt' # I openned and removed the first two rows (with 0 index and header or labels one)
df= pd.read_csv(prevelance_file, delimiter= '\t')
df_transpose = df.T
df_transpose.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Re_and_ReTransposed_cleaned_controls_Metadata.txt', sep='\t', index=False)

############################################################################################
################################# Working correlation matrix with indices is done ##########
############################################################################################


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
from scipy.stats import spearmanr

#metadata_file= "/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Transposed_cleaned_controls_Metadata.txt"
metadata_file= "/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Re_and_ReTransposed_cleaned_controls_Metadata.txt"
metadata_line =[]
with open(metadata_file, 'r') as file:
    mlines = file.readlines()
for mline in mlines[1:]:
    mline_data = mline.strip().split('\t')  # Assuming whitespace-separated values
    #print ("lenght of metadata  = ", len(mline_data))
    metadata_line.append(mline_data)
#print(metadata_line, "N its type", type(metadata_line))
print ("######################" )
print ("######################" )
print ("######################" )
prevdata_file= "/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Transposed_to_the_file_of_label_as_column_name_selected_mat_genus_high_prevelance_control.txt"
prevdata_line =[]
with open(prevdata_file, 'r') as file:
    prevlines = file.readlines()
for prevline in prevlines[1:]: # it actually depends on the indexing of the txt file
    prevline_data = prevline.strip().split('\t')  # Assuming whitespace-separated values
    #print ("lenght of prevelance data = ", len(prevline_data))
    prevdata_line.append(prevline_data)
#print(prevdata_line, "and its type", type(prevdata_line))

# Calculate the size of the correlation matrix
#rows = len(prevdata_line) # X # 16
#cols = len(metadata_line) # Y # 9

cols = len(prevdata_line) # X # 16
rows = len(metadata_line) # Y # 9

# Initialize the correlation matrix
M = np.zeros((rows, cols))

p_values = np.zeros((rows, cols)) # p value
# Set the size of the heatmap canvas
#plt.figure(figsize=(16, 15)) #####

# Calculate the Pearson correlation coefficient between X and Y and fill the correlation matrix
for i in range(rows):
    for j in range(cols):
        #correlation_coefficient = np.corrcoef(prevdata_line[i], metadata_line[j])[0, 1]
        #correlation_coefficient = np.corrcoef([float(x) for x in prevdata_line[i]], [float(y) for y in metadata_line[j]])[0, 1]
#        correlation_coefficient, p_value = np.corrcoef([float(x) for x in metadata_line[i]], [float(y) for y in prevdata_line[j]])
#        correlation_coefficient = np.corrcoef([float(x) for x in metadata_line[i]], [float(y) for y in prevdata_line[j]])[0, 1] # I commented this before including p-value
        correlation_coefficient, p_value= stats.pearsonr([float(x) for x in metadata_line[i]],[float(y) for y in prevdata_line[j]])
        M[i, j] = correlation_coefficient
        p_values[i, j] = p_value
# Create the heatmap of the correlation matrix
#plt.figure(figsize=(13, 10))

#column_names = ['butyrate', 'propionate', 'acetate', 'serotonin', 'dopamine', 'kynurenine', 'hydroxytryptophan', 'GABA', 'tyramine']
#selected_rows = ['Erysipelatoclostridium', 'Barnesiella', 'Collinsella', 'Dialister', 'Anaerostipes', 'Ruminiclostridium', 'Akkermansia', 'Ruminococcus', 'Lachnoclostridium', 'Oscillibacter','Parabacteroides','Eubacterium','Alistipes','Bifidobacterium','Blautia','Prevotella','Faecalibacterium','Bacteroides']
#selected_rows = ['Alistipes', 'Anaerostipes', 'Bacteroides', 'Barnesiella', 'Bifidobacterium', 'Blautia', 'Collinsella', 'Dialister', 'Erysipelatoclostridium', 'Eubacterium', 'Faecalibacterium', 'Lachnoclostridium', 'Oscillibacter', 'Parabacteroides', 'Prevotella', 'Ruminiclostridium', 'Ruminococcus']

column_names = ['butyrate', 'propionate', 'acetate', 'serotonin', 'dopamine', 'kynurenine', 'hydroxytryptophan', 'GABA', 'tyramine']
#selected_rows = ['Erysipelatoclostridium', 'Barnesiella', 'Collinsella', 'Dialister', 'Anaerostipes', 'Ruminiclostridium', 'Akkermansia', 'Ruminococcus', 'Lachnoclostridium', 'Oscillibacter','Parabacteroides','Eubacterium','Alistipes','Bifidobacterium','Blautia','Prevotella','Faecalibacterium','Bacteroides']
selected_rows = ['Alistipes', 'Anaerostipes', 'Bacteroides', 'Barnesiella', 'Bifidobacterium', 'Blautia', 'Collinsella', 'Dialister', 'Erysipelatoclostridium', 'Eubacterium', 'Faecalibacterium', 'Lachnoclostridium', 'Oscillibacter', 'Parabacteroides', 'Prevotella', 'Ruminiclostridium', 'Ruminococcus']

#column_names = [ BMI ,  butyrate ,  propionate ,  acetate ,  serotonin ,  dopamine ,  kynurenine ,  hydroxytryptophan ,  GABA ,  tyramine ]
#selected_rows = [ Erysipelatoclostridium ,  Barnesiella ,  Collinsella ,  Dialister ,  Anaerostipes ,  Ruminiclostridium ,  Akkermansia ,  Ruminococcus ,  Lachnoclostridium ,  Oscillibacter , Parabacteroides , Eubacterium , Alistipes , Bifidobacterium , Blautia , Prevotella , Faecalibacterium , Bacteroides ]
#sns.heatmap(data=M, annot=True, cmap='coolwarm', square=True, xticklabels=selected_rows, yticklabels=column_names)

df_correlation = pd.DataFrame(M,index=column_names, columns= selected_rows)
df_p_value = pd.DataFrame(p_values, index=column_names, columns=selected_rows)

        # Create a figure with two subplots
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 14))

        # Plot the correlation matrix heatmap
sns.heatmap(data=M, annot=True, cmap='coolwarm', xticklabels=selected_rows, yticklabels=column_names,ax=ax1,fmt='.2f', annot_kws={'size':12})
ax1.set_title('Pearson Correlation Coefficients', fontsize= 25, pad= 20, color='red')
ax1.set_xlabel('Genus', fontsize= 15, labelpad=15)
ax1.set_ylabel('Metabolomes', fontsize = 15, labelpad=10)
ax1.set_yticklabels(column_names,fontsize=12, rotation=20)
ax1.set_xticklabels(selected_rows,fontsize=12,rotation=35)
        # Plot the p-values heatmap
sns.heatmap(data=p_values, annot=True, cmap='coolwarm', xticklabels=selected_rows,yticklabels=column_names, ax=ax2, fmt='.2f', annot_kws={'size':12})
ax2.set_title('P-values', fontsize= 25, pad=20, color='red')
ax2.set_xlabel('Genus', fontsize= 15, labelpad=10)
ax2.set_ylabel('Metabolomes', fontsize=15, labelpad=10)
ax2.set_yticklabels(column_names, fontsize=12,rotation=20)
ax2.set_xticklabels(selected_rows,fontsize=12,rotation=25)
        # Adjust the spacing between subplots
plt.tight_layout()
        # Show the plot
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/p_values_correlation_control.pdf")




'''

fig, ax= plt.subplots(figsize=(17,16))
g=sns.heatmap(data=M, annot=True, cmap='coolwarm',xticklabels= selected_rows, yticklabels=column_names, fmt= ".2f", ax=ax, annot_kws={'size':15})
#plt.ylabel(column_names)
#plt.xlabel(selected_rows)
#plt.title('Pearson Correlation Matrix', fontsize=20,color='red')
g.set_title('Pearson Correlation Matrix', fontsize=30, color='red', pad=30)

bottom_offset= 0.15
#g.set_position([g.get_position().x0, g.get_position().y0 + bottom_offset, g.get_position().width, g.get_position().height - bottom_offset])
g.set_position([g.get_position().x0, g.get_position().y0 + bottom_offset, g.get_position().width, g.get_position().height - bottom_offset])
g.set_yticklabels(column_names, rotation=60, fontsize= 15)
g.set_xticklabels(selected_rows,rotation=90, fontsize=15)
#plt.subplots_adjust(top=0.95,bottom=0.15,left=0.15,right=0.95)
#plt.tight_layout(rect=[0,3,0,0]) # (left, bottom, right, top) f
#sns.set_yticklabels(sns.get_yticklabels(), rotation = 0, fontsize = 8)
plt.xlabel("Genus", fontsize=22, labelpad= 60)
plt.ylabel("Metabolites", fontsize= 22, labelpad= 5) # labelpad adjusts the value of the offset from the axis
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/correlation_control_metadata_metabolomes.pdf")

'''






# Print the correlation coefficients and p-values
for i in range(rows):
    for j in range(cols):
        print(f"Correlation coefficient at ({i}, {j}): {M[i, j]}")
        print(f"P-value at ({i}, {j}): {p_values[i, j]}")
############################################################################################
############################################################################################
############################################################################################
metadata_matrix_values = []
metadata_matrix_keys = []
for metaline in metadata_line:
    print (metaline[:0]) # this extracts only values of the list
    print("######################")
    print(metaline[1:])
    metadata_matrix_keys.append(metadata_line[:0])
    metadata_matrix_values.append(metadata_line[1:])

print(metadata_matrix_values)
print ("######################" )
print ("while the values are", metadata_matrix_keys)
    # , "while the values are", metadata_matrix_keys)
###################### This one I was checking for the sake calculating correlation using indices
###########################
one_metadata_line =[]
for index, line in enumerate(mlines):
    print("index is = ", index, "mlines, = ", mlines[index])
    one_metadata_line = mlines[index]
    print ("the length of one line = ", len(one_metadata_line), " type of variable one_metadata_line = ",type(one_metadata_line), " the datatype of mlines", type(mlines) ,"one line's index is = ", one_metadata_line[0])

my_metadata_appending = []
for index, line in enumerate(metadata_line):
    #print(index, "while the value for this index in data is :", metadata_line[index], "the lenght of that member is", len(metadata_line[index]))
    metadata_member=metadata_line[index]
    my_metadata_appending.append(metadata_line[index])
print(my_metadata_appending)
    #print(metadata_member[])
    for index_iter in range (len(metadata_line[index])):
        print(metadata_member[index_iter], "index  = ", index_iter)
        #index_member=index_member+1




#plt.show()
#Normalize
#sns.clustermap(df,z_score=1)
#plt.show()









import numpy as np

data = [['BMI', '22.83', '20.15', '24.71', '21.32', '21.59', '24.38', '18.8', '19.58', '24.06', '25.09', '23.15', '21.0', '18.27', '22.6', '23.8', '25.5', '18.9', '22.2', '18.9', '22.4', '19.0', '21.95', '21.9', '18.5', '32.3', '21.0', '22.5', '19.56', '20.02', '16.2', '23.7', '22.2', '23.5', '21.5', '18.9', '23.4', '24.6', '19.8', '20.7', '22.3', '19.3', '24.1', '21.7', '21.6', '24.3', '22.4', '23.7', '24.1', '30.4', '19.8', '22.7', '21.7', '19.6', '26.9', '21.8', '18.4', '25.1', '19.2', '20.8', '19.8', '23.7', '21.5', '24.4', '20.2', '20.8', '23.3', '21.65'], ['butyrate', '1.418', '3.232', '0.767', '2.789', '3.268', '2.185', '1.495', '2.314', '4.076', '3.539', '0.0', '0.0', '2.012', '1.552', '0.698', '0.0', '0.622', '2.748', '1.423', '0.839', '0.724', '4.254', '0.803', '1.749', '0.0', '1.288', '0.18', '0.683', '2.479', '0.0', '1.684', '4.059', '0.58', '1.589', '1.896', '1.367', '2.632', '0.455', '2.666', '2.237', '0.844', '0.0', '1.6', '2.8', '1.378', '2.498', '1.616', '3.641', '2.338', '1.403', '3.367', '3.107', '2.249', '1.076', '3.086', '2.794', '2.508', '6.115', '3.232', '4.002', '1.415', '2.78', '1.405', '1.274', '3.239', '0.788', '4.26']]

# Convert the data into the desired format
converted_data = {data[0][0]: np.array(data[1][1:], dtype=float)}

# Print the converted data
print(converted_data)



import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
# Create df1 with random data
np.random.seed(0)
df1 = pd.DataFrame({'A': np.random.rand(100),
                    'B': np.random.rand(100),
                    'C': np.random.rand(100)})

# Create df2 with random data
np.random.seed(1)
df2 = pd.DataFrame({'X': np.random.rand(100),
                    'Y': np.random.rand(100),
                    'Z': np.random.rand(100)})

import seaborn as sns
from scipy.stats import spearmanr


# Calculate Spearman correlation
correlation_matrix = df1.corrwith(df2, method='spearman')

# Create a DataFrame for the correlation coefficients
correlation_df = pd.DataFrame(correlation_matrix, columns=['Correlation'])

# Reset the index and add a 'Variable' column for labels
correlation_df.reset_index(inplace=True)
correlation_df.rename(columns={'index': 'Variable'}, inplace=True)

# Set the size of the heatmap canvas
plt.figure(figsize=(10, 8))

# Create the heatmap
sns.heatmap(data=correlation_df.pivot('Variable', 'Variable', 'Correlation'),
            annot=True, cmap='coolwarm', square=True)

# Set the plot title
plt.title('Spearman Correlation Heatmap')

# Show the plot
plt.show()


#####################


import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Example datasets
data1 = {
    'A': [1.2, 2.1, 3.3, 4.0, 5.2],
    'B': [0.5, 1.3, 2.6, 3.9, 4.7],
    'C': [1.0, 2.0, 3.0, 4.0, 5.0]
}

data2 = {
    'X': [5, 10, 15, 20, 25],
    'Y': [1, 2, 3, 4, 5],
    'Z': [10, 20, 30, 40, 50]
}

# Convert sample data to DataFrames
df1 = pd.DataFrame(data1)
df2 = pd.DataFrame(data2)

# Calculate Spearman correlation
correlation_matrix = df1.corrwith(df2, method='spearman')

# Create a DataFrame for the correlation coefficients
correlation_df = pd.DataFrame(correlation_matrix, columns=['Correlation'])

# Reset the index and add a 'Variable' column for labels
correlation_df.reset_index(inplace=True)
correlation_df.rename(columns={'index': 'Variable', 'Correlation': 'Correlation_coefficient'}, inplace=True)

# Set the size of the heatmap canvas
plt.figure(figsize=(10, 8))

# Create the heatmap
sns.heatmap(data=correlation_df.pivot(index='Variable', columns='Variable', values='Correlation'),
            annot=True, cmap='coolwarm', square=True)

# Set the plot title
plt.title('Spearman Correlation Heatmap')

# Show the plot
plt.show()













##############################
# Compute the Spearman correlation matrix
correlation_matrix = df1.corr(method='spearman', min_periods=1)

# Create the heatmap
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm')


from scipy.stats import spearmanr

# Compute Spearman correlation and p-value
correlation, p_value = spearmanr(df1, df2)

# Print the correlation coefficient and p-value
print(f"Spearman correlation coefficient: {correlation}")
print(f"P-value: {p_value}")



import pandas as pd
import numpy as np

data = [['BMI', '22.83', '20.15', '24.71', '21.32', '21.59', '24.38', '18.8', '19.58', '24.06', '25.09', '23.15', '21.0', '18.27', '22.6', '23.8', '25.5', '18.9', '22.2', '18.9', '22.4', '19.0', '21.95', '21.9', '18.5', '32.3', '21.0', '22.5', '19.56', '20.02', '16.2', '23.7', '22.2', '23.5', '21.5', '18.9', '23.4', '24.6', '19.8', '20.7', '22.3', '19.3', '24.1', '21.7', '21.6', '24.3', '22.4', '23.7', '24.1', '30.4', '19.8', '22.7', '21.7', '19.6', '26.9', '21.8', '18.4', '25.1', '19.2', '20.8', '19.8', '23.7', '21.5', '24.4', '20.2', '20.8', '23.3', '21.65'], ['butyrate', '1.418', '3.232', '0.767', '2.789', '3.268', '2.185', '1.495', '2.314', '4.076', '3.539', '0.0', '0.0', '2.012', '1.552', '0.698', '0.0', '0.622', '2.748', '1.423', '0.839', '0.724', '4.254', '0.803', '1.749', '0.0', '1.288', '0.18', '0.683', '2.479', '0.0', '1.684', '4.059', '0.58', '1.589', '1.896', '1.367', '2.632', '0.455', '2.666', '2.237', '0.844', '0.0', '1.6', '2.8', '1.378', '2.498', '1.616', '3.641', '2.338', '1.403', '3.367', '3.107', '2.249', '1.076', '3.086', '2.794', '2.508', '6.115', '3.232', '4.002', '1.415', '2.78', '1.405', '1.274', '3.239', '0.788', '4.26']]

column_labels = data[0][1:]
column_data = [float(value) for value in data[1][1:]]

df = pd.DataFrame({column_labels[i]: [column_data[i]] for i in range(len(column_labels))})
print(df)