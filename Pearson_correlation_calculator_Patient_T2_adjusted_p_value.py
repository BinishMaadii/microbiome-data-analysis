#####################################################################################
##################################  Data pre-processing  ##################################
#####################################################################################

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr

prevelance_file= '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/selected_mat_genus_high_prevelance_patient_T2.txt'
df= pd.read_csv(prevelance_file, delimiter= '\t')
df_transpose = df.T
df_transpose.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/label_as_column_name_selected_mat_genus_high_prevelance_patient_T2.txt', sep='\t', index=False)

import pandas as pd
prevelance_file= '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/label_as_column_name_selected_mat_genus_high_prevelance_patient_T2.txt' # I openned and removed the first two rows (with 0 index and header or labels one)
df= pd.read_csv(prevelance_file, delimiter= '\t')
df_transpose = df.T
df_transpose.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Transposed_to_the_file_of_label_as_column_name_selected_mat_genus_high_prevelance_patient_T2.txt', sep='\t', index=False)

#################
#################
import pandas as pd
metadata_file_copy = "/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T2_Metadata.txt"   # I am just making a copy of Metadata file
df=pd.read_csv(metadata_file_copy, delimiter='\t')
#df_retrasnposed= df.T
#print(df_retrasnposed)
df.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T2_Metadata_copy.txt', sep='\t', index=False)

import pandas as pd
prevelance_file= '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T2_Metadata_copy.txt' # I openned and removed the first two rows (with 0 index and header or labels one)
df= pd.read_csv(prevelance_file, delimiter= '\t')
df_transpose = df.T
df_transpose.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Transposed_cleaned_patient_T2_Metadata.txt', sep='\t', index=False)


######################################################################################################################
##############################
#######################################################################################################################

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
from scipy.stats import spearmanr
from scipy.stats import skew
from statsmodels.stats.multitest import multipletests
#metadata_file= "/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Transposed_cleaned_controls_Metadata.txt"
metadata_file= "/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Transposed_cleaned_patient_T2_Metadata.txt"
metadata_line =[]
with open(metadata_file, 'r') as file:
    mlines = file.readlines()
for mline in mlines[1:]:
    mline_data = mline.strip().split('\t')  # Assuming whitespace-separated values
    #print ("lenght of metadata  = ", len(mline_data))
    metadata_line.append(mline_data)
#print(metadata_line, "N its type", type(metadata_line))
print ("######################")
print ("######################")
print ("######################")
prevdata_file= "/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Transposed_to_the_file_of_label_as_column_name_selected_mat_genus_high_prevelance_patient_T2.txt"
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
adjusted_p_value= np.zeros((rows, cols))
# Set the size of the heatmap canvas
#plt.figure(figsize=(16, 15)) #####

#print("len (prevdata)", len(prevdata_line), "len(metadata)", len(metadata_line))

#metadata_line = [1, 2, 3, 4, 5]
#prevdata_line = [10, 9, 2.5, 6, 4]
#cols= len(prevdata_line)
#rows= len(metadata_line)
# Calculate the Pearson correlation coefficient between X and Y and fill the correlation matrix
for i in range(rows):
    for j in range(cols):
        #correlation_coefficient = np.corrcoef(prevdata_line[i], metadata_line[j])[0, 1]
        #correlation_coefficient = np.corrcoef([float(x) for x in prevdata_line[i]], [float(y) for y in metadata_line[j]])[0, 1]
#        correlation_coefficient, p_value = np.corrcoef([float(x) for x in metadata_line[i]], [float(y) for y in prevdata_line[j]])
#        correlation_coefficient = np.corrcoef([float(x) for x in metadata_line[i]], [float(y) for y in prevdata_line[j]])[0, 1] # I commented this before including p-value
        #print (i, "and ", j )
        #print("lenght of metadata", len(metadata_line[i]))
        #print("lenght of prevdata", len(prevdata_line[j]))
        while len(metadata_line[i])< len(prevdata_line[j]):
            metadata_line[i].append(0)
        while len(prevdata_line[j]) < len(metadata_line[i]):
            prevdata_line[j].append(0)
        #print("after lenght of metadata", len(metadata_line[i]))
        #print("after lenght of prevdata", len(prevdata_line[j]))
        correlation_coefficient, p_value= stats.pearsonr([float(x) for x in metadata_line[i]],[float(y) for y in prevdata_line[j]])
        M[i, j] = correlation_coefficient
        p_values[i, j] = p_value


# Adjusted p-values
flatten_p_values= p_values.flatten()
adjusted_p_value_ = multipletests(flatten_p_values, method='fdr_bh', maxiter=-1)[1]
adjusted_p_value=adjusted_p_value_.reshape((rows,cols))

# Create the heatmap of the correlation matrix
#plt.figure(figsize=(13, 10))

#column_names = ['butyrate', 'propionate', 'acetate', 'serotonin', 'dopamine', 'kynurenine', 'hydroxytryptophan', 'GABA', 'tyramine']
#selected_rows = ['Erysipelatoclostridium', 'Barnesiella', 'Collinsella', 'Dialister', 'Anaerostipes', 'Ruminiclostridium', 'Akkermansia', 'Ruminococcus', 'Lachnoclostridium', 'Oscillibacter','Parabacteroides','Eubacterium','Alistipes','Bifidobacterium','Blautia','Prevotella','Faecalibacterium','Bacteroides']
#selected_rows = ['Alistipes', 'Anaerostipes', 'Bacteroides', 'Barnesiella', 'Bifidobacterium', 'Blautia', 'Collinsella', 'Dialister', 'Erysipelatoclostridium', 'Eubacterium', 'Faecalibacterium', 'Lachnoclostridium', 'Oscillibacter', 'Parabacteroides', 'Prevotella', 'Ruminiclostridium', 'Ruminococcus']

column_names = ['BMI','butyrate', 'propionate', 'acetate', 'serotonin', 'dopamine', 'kynurenine', 'hydroxytryptophan', 'GABA', 'tyramine']
#selected_rows = ['Erysipelatoclostridium', 'Barnesiella', 'Collinsella', 'Dialister', 'Anaerostipes', 'Ruminiclostridium', 'Akkermansia', 'Ruminococcus', 'Lachnoclostridium', 'Oscillibacter','Parabacteroides','Eubacterium','Alistipes','Bifidobacterium','Blautia','Prevotella','Faecalibacterium','Bacteroides']
selected_rows = ['Alistipes', 'Anaerostipes', 'Bacteroides', 'Barnesiella', 'Bifidobacterium', 'Blautia', 'Collinsella', 'Dialister', 'Erysipelatoclostridium', 'Eubacterium', 'Faecalibacterium', 'Lachnoclostridium', 'Oscillibacter', 'Parabacteroides', 'Prevotella', 'Ruminiclostridium', 'Ruminococcus']
#column_names = [ BMI ,  butyrate ,  propionate ,  acetate ,  serotonin ,  dopamine ,  kynurenine ,  hydroxytryptophan ,  GABA ,  tyramine ]
#selected_rows = [ Erysipelatoclostridium ,  Barnesiella ,  Collinsella ,  Dialister ,  Anaerostipes ,  Ruminiclostridium ,  Akkermansia ,  Ruminococcus ,  Lachnoclostridium ,  Oscillibacter , Parabacteroides , Eubacterium , Alistipes , Bifidobacterium , Blautia , Prevotella , Faecalibacterium , Bacteroides ]
#sns.heatmap(data=M, annot=True, cmap='coolwarm', square=True, xticklabels=selected_rows, yticklabels=column_names)
df_correlation = pd.DataFrame(M,index=column_names, columns= selected_rows)
df_p_value = pd.DataFrame(p_values, index=column_names, columns=selected_rows)
        # Create a figure with two subplots
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(16, 14))
        # Plot the correlation matrix heatmap
sns.heatmap(data=M, annot=True, cmap='coolwarm', xticklabels=selected_rows, yticklabels=column_names,ax=ax1,fmt='.3f', annot_kws={'size':12})
ax1.set_title('Pearson Correlation Coefficients (Patients at T2)', fontsize= 25, pad= 20, color='red')
ax1.set_xlabel('Genus', fontsize= 15, labelpad=15)
ax1.set_ylabel('Metabolomes', fontsize = 15, labelpad=10)
ax1.set_yticklabels(column_names,fontsize=12, rotation=20)
ax1.set_xticklabels(selected_rows,fontsize=12,rotation=70)
        # Plot the p-values heatmap
sns.heatmap(data=p_values, annot=True, cmap='coolwarm', xticklabels=selected_rows,yticklabels=column_names, ax=ax2, fmt='.3f', annot_kws={'size':12})
ax2.set_title('P-values', fontsize= 25, pad=20, color='red')
ax2.set_xlabel('Genus', fontsize= 15, labelpad=10)
ax2.set_ylabel('Metabolomes', fontsize=15, labelpad=10)
ax2.set_yticklabels(column_names, fontsize=12,rotation=20)
ax2.set_xticklabels(selected_rows,fontsize=12,rotation=70)

#plot the adjusted p-values heatmaps
sns.heatmap(data=adjusted_p_value,annot=True, cmap='coolwarm',xticklabels=selected_rows,yticklabels=column_names,ax=ax3,fmt='.3f',annot_kws={'size':12})
ax3.set_title('Adjusted-P-values',fontsize=25,pad=20,color='red')
ax3.set_xlabel('Genus',fontsize=15,labelpad=10)
ax3.set_ylabel('Metabolomes',fontsize=15, labelpad=10)
ax3.set_xticklabels(selected_rows,fontsize=12,rotation=70)
ax3.set_yticklabels(column_names,fontsize=12,rotation=20)
        # Adjust the spacing between subplots
plt.tight_layout()
        # Show the plot
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/p_values_correlation_patient_T2_adjusted_p_value.pdf")