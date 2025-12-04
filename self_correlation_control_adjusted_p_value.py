

######################################################################################################################
############################## Metabolome to Metabolome ##############################################################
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

#metadata_file # = "/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Re_and_ReTransposed_cleaned_controls_Metadata.txt"

metadata_file = "/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/once_more_Transposed_cleaned_controls_Metadata.txt"
#metadata_file= "/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Transposed_to_the_file_of_label_as_column_name_selected_mat_genus_high_prevelance_patient_T1.txt"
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
prevdata_file=  "/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/once_more_Transposed_cleaned_controls_Metadata.txt"
#prevdata_file= "/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Transposed_to_the_file_of_label_as_column_name_selected_mat_genus_high_prevelance_patient_T1.txt"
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


# Adjusted p-values
flatten_p_values= p_values.flatten()
adjusted_p_value_ = multipletests(flatten_p_values, method='fdr_bh', maxiter=-1)[1]
adjusted_p_value=adjusted_p_value_.reshape((rows,cols))


# Create the heatmap of the correlation matrix
#plt.figure(figsize=(13, 10))

#column_names = ['butyrate', 'propionate', 'acetate', 'serotonin', 'dopamine', 'kynurenine', 'hydroxytryptophan', 'GABA', 'tyramine']

#selected_rows = ['Alistipes', 'Anaerostipes', 'Bacteroides', 'Barnesiella', 'Bifidobacterium', 'Blautia', 'Collinsella', 'Dialister', 'Erysipelatoclostridium', 'Eubacterium', 'Faecalibacterium', 'Lachnoclostridium', 'Oscillibacter', 'Parabacteroides', 'Prevotella', 'Ruminiclostridium', 'Ruminococcus']

#column_names = ['butyrate', 'propionate', 'acetate', 'serotonin', 'dopamine', 'kynurenine', 'hydroxytryptophan', 'GABA', 'tyramine']

selected_rows  = ['BMI','butyrate', 'propionate', 'acetate', 'serotonin', 'dopamine', 'kynurenine', 'hydroxytryptophan', 'GABA', 'tyramine']
column_names  = ['BMI','butyrate', 'propionate', 'acetate', 'serotonin', 'dopamine', 'kynurenine', 'hydroxytryptophan', 'GABA', 'tyramine']
#selected_rows = ['Alistipes', 'Anaerostipes', 'Bacteroides', 'Barnesiella', 'Bifidobacterium', 'Blautia', 'Collinsella', 'Dialister', 'Erysipelatoclostridium', 'Eubacterium', 'Faecalibacterium', 'Lachnoclostridium', 'Oscillibacter', 'Parabacteroides', 'Prevotella', 'Ruminiclostridium', 'Ruminococcus']
#column_names = ['Alistipes', 'Anaerostipes', 'Bacteroides', 'Barnesiella', 'Bifidobacterium', 'Blautia', 'Collinsella', 'Dialister', 'Erysipelatoclostridium', 'Eubacterium', 'Faecalibacterium', 'Lachnoclostridium', 'Oscillibacter', 'Parabacteroides', 'Prevotella', 'Ruminiclostridium', 'Ruminococcus']

#column_names = [ BMI ,  butyrate ,  propionate ,  acetate ,  serotonin ,  dopamine ,  kynurenine ,  hydroxytryptophan ,  GABA ,  tyramine ]

#sns.heatmap(data=M, annot=True, cmap='coolwarm', square=True, xticklabels=selected_rows, yticklabels=column_names)
df_correlation = pd.DataFrame(M,index=column_names, columns= selected_rows)
df_p_value = pd.DataFrame(p_values, index=column_names, columns=selected_rows)
        # Create a figure with two subplots
fig, (ax1, ax2,ax3) = plt.subplots(3, 1, figsize=(16, 14))
        # Plot the correlation matrix heatmap
sns.heatmap(data=M, annot=True, cmap='coolwarm', xticklabels=selected_rows, yticklabels=column_names,ax=ax1,fmt='.2f', annot_kws={'size':12})
ax1.set_title('Pearson Correlation Coefficients (Control)', fontsize= 25, pad= 20, color='red')

#ax1.set_xlabel('Genus', fontsize= 15, labelpad=15)
ax1.set_xlabel('Metabolomes',fontsize=15, labelpad=15)

ax1.set_ylabel('Metabolomes', fontsize = 15, labelpad=10)
#ax1.set_ylabel('Genus',fontsize=15,labelpad=10)

ax1.set_yticklabels(column_names,fontsize=12, rotation=0) # 0 for Genus to genus only
ax1.set_xticklabels(selected_rows,fontsize=12,rotation=70)
        # Plot the p-values heatmap
sns.heatmap(data=p_values, annot=True, cmap='coolwarm', xticklabels=selected_rows,yticklabels=column_names, ax=ax2, fmt='.2f', annot_kws={'size':12})
ax2.set_title('P-values', fontsize= 25, pad=20, color='red')
#ax2.set_xlabel('Genus', fontsize= 15, labelpad=10)
ax2.set_xlabel('Metabolomes', fontsize=15, labelpad=10)

ax2.set_ylabel('Metabolomes', fontsize=15, labelpad=10)
#ax2.set_ylabel('Genus',fontsize=15,labelpad=10)
ax2.set_yticklabels(column_names, fontsize=12,rotation=0) # 0 for Genus to genus only
ax2.set_xticklabels(selected_rows,fontsize=12,rotation=70)


#plot the adjusted p-values heatmaps
sns.heatmap(data=adjusted_p_value,annot=True, cmap='coolwarm',xticklabels=selected_rows,yticklabels=column_names,ax=ax3,fmt='.3f',annot_kws={'size':12})
ax3.set_title('Adjusted-P-values',fontsize=25,pad=20,color='red')
ax3.set_xlabel('Metabolomes',fontsize=15,labelpad=10)
ax3.set_ylabel('Metabolomes',fontsize=15, labelpad=10)
ax3.set_xticklabels(selected_rows,fontsize=12,rotation=35)
ax3.set_yticklabels(column_names,fontsize=12,rotation=0)


        # Adjust the spacing between subplots
plt.tight_layout()
        # Show the plot
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/p_values_self_correlation_metabolomes_control_adjusted_p_value.pdf")



######################################################################################################################
############################## Genus to Genus #####################################################################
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

#metadata_file # = "/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Re_and_ReTransposed_cleaned_controls_Metadata.txt"
#metadata_file = "/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Transposed_cleaned_patient_T1_Metadata.txt"
metadata_file= "/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Transposed_to_the_file_of_label_as_column_name_selected_mat_genus_high_prevelance_control.txt"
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
#prevdata_file=  "/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Transposed_cleaned_patient_T1_Metadata.txt"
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
adjusted_p_value= np.zeros((rows, cols))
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

# Adjusted p-values
flatten_p_values= p_values.flatten()
adjusted_p_value_ = multipletests(flatten_p_values, method='fdr_bh', maxiter=-1)[1]
adjusted_p_value=adjusted_p_value_.reshape((rows,cols))

# Create the heatmap of the correlation matrix
#plt.figure(figsize=(13, 10))

#column_names = ['butyrate', 'propionate', 'acetate', 'serotonin', 'dopamine', 'kynurenine', 'hydroxytryptophan', 'GABA', 'tyramine']

#selected_rows = ['Alistipes', 'Anaerostipes', 'Bacteroides', 'Barnesiella', 'Bifidobacterium', 'Blautia', 'Collinsella', 'Dialister', 'Erysipelatoclostridium', 'Eubacterium', 'Faecalibacterium', 'Lachnoclostridium', 'Oscillibacter', 'Parabacteroides', 'Prevotella', 'Ruminiclostridium', 'Ruminococcus']

#column_names = ['butyrate', 'propionate', 'acetate', 'serotonin', 'dopamine', 'kynurenine', 'hydroxytryptophan', 'GABA', 'tyramine']

#selected_rows  = ['BMI','butyrate', 'propionate', 'acetate', 'serotonin', 'dopamine', 'kynurenine', 'hydroxytryptophan', 'GABA', 'tyramine']
#column_names  = ['BMI','butyrate', 'propionate', 'acetate', 'serotonin', 'dopamine', 'kynurenine', 'hydroxytryptophan', 'GABA', 'tyramine']
selected_rows = ['Alistipes', 'Anaerostipes', 'Bacteroides', 'Barnesiella', 'Bifidobacterium', 'Blautia', 'Collinsella', 'Dialister', 'Erysipelatoclostridium', 'Eubacterium', 'Faecalibacterium', 'Lachnoclostridium', 'Oscillibacter', 'Parabacteroides', 'Prevotella', 'Ruminiclostridium', 'Ruminococcus']
column_names = ['Alistipes', 'Anaerostipes', 'Bacteroides', 'Barnesiella', 'Bifidobacterium', 'Blautia', 'Collinsella', 'Dialister', 'Erysipelatoclostridium', 'Eubacterium', 'Faecalibacterium', 'Lachnoclostridium', 'Oscillibacter', 'Parabacteroides', 'Prevotella', 'Ruminiclostridium', 'Ruminococcus']

#column_names = [ BMI ,  butyrate ,  propionate ,  acetate ,  serotonin ,  dopamine ,  kynurenine ,  hydroxytryptophan ,  GABA ,  tyramine ]

#sns.heatmap(data=M, annot=True, cmap='coolwarm', square=True, xticklabels=selected_rows, yticklabels=column_names)
df_correlation = pd.DataFrame(M,index=column_names, columns= selected_rows)
df_p_value = pd.DataFrame(p_values, index=column_names, columns=selected_rows)
        # Create a figure with two subplots
fig, (ax1, ax2,ax3) = plt.subplots(3, 1, figsize=(16, 14))
        # Plot the correlation matrix heatmap
sns.heatmap(data=M, annot=True, cmap='coolwarm', xticklabels=selected_rows, yticklabels=column_names,ax=ax1,fmt='.2f', annot_kws={'size':12})
ax1.set_title('Pearson Correlation Coefficients (Control)', fontsize= 25, pad= 20, color='red')

ax1.set_xlabel('Genus', fontsize= 15, labelpad=15)
#ax1.set_xlabel('Metabolomes',fontsize=15, labelpad=15)

#ax1.set_ylabel('Metabolomes', fontsize = 15, labelpad=10)
ax1.set_ylabel('Genus',fontsize=15,labelpad=10)

ax1.set_yticklabels(column_names,fontsize=12, rotation=0) # 0 for Genus to genus only
ax1.set_xticklabels(selected_rows,fontsize=12,rotation=70)
        # Plot the p-values heatmap
sns.heatmap(data=p_values, annot=True, cmap='coolwarm', xticklabels=selected_rows,yticklabels=column_names, ax=ax2, fmt='.2f', annot_kws={'size':12})
ax2.set_title('P-values', fontsize= 25, pad=20, color='red')
ax2.set_xlabel('Genus', fontsize= 15, labelpad=10)
#ax2.set_xlabel('Metabolomes', fontsize=15, labelpad=10)

#ax2.set_ylabel('Metabolomes', fontsize=15, labelpad=10)
ax2.set_ylabel('Genus',fontsize=15,labelpad=10)
ax2.set_yticklabels(column_names, fontsize=12,rotation=0) # 0 for Genus to genus only
ax2.set_xticklabels(selected_rows,fontsize=12,rotation=70)


#plot the adjusted p-values heatmaps
sns.heatmap(data=adjusted_p_value,annot=True, cmap='coolwarm',xticklabels=selected_rows,yticklabels=column_names,ax=ax3,fmt='.3f',annot_kws={'size':12})
ax3.set_title('Adjusted-P-values',fontsize=25,pad=20,color='red')
ax3.set_xlabel('Genus',fontsize=15,labelpad=10)
ax3.set_ylabel('Genus',fontsize=15, labelpad=10)
ax3.set_xticklabels(selected_rows,fontsize=12,rotation=35)
ax3.set_yticklabels(column_names,fontsize=12,rotation=0)

        # Adjust the spacing between subplots
plt.tight_layout()
        # Show the plot
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/p_values_self_correlation_Genus_control_adjusted_p_value.pdf")
######################################################################################################################
######################################################################################################################
##################################        OLD OLD                  ###################################################
######################################################################################################################
######################################################################################################################


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
from scipy.stats import spearmanr

#metadata_file= "/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Transposed_cleaned_controls_Metadata.txt"
#metadata_file # = "/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Re_and_ReTransposed_cleaned_controls_Metadata.txt"
metadata_file= "/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Transposed_to_the_file_of_label_as_column_name_selected_mat_genus_high_prevelance_control.txt"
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
#prevdata_file=  "/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Re_and_ReTransposed_cleaned_controls_Metadata.txt"
# "/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Transposed_to_the_file_of_label_as_column_name_selected_mat_genus_high_prevelance_control.txt"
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

#selected_rows = ['Alistipes', 'Anaerostipes', 'Bacteroides', 'Barnesiella', 'Bifidobacterium', 'Blautia', 'Collinsella', 'Dialister', 'Erysipelatoclostridium', 'Eubacterium', 'Faecalibacterium', 'Lachnoclostridium', 'Oscillibacter', 'Parabacteroides', 'Prevotella', 'Ruminiclostridium', 'Ruminococcus']

#column_names = ['butyrate', 'propionate', 'acetate', 'serotonin', 'dopamine', 'kynurenine', 'hydroxytryptophan', 'GABA', 'tyramine']

#selected_rows # = ['butyrate', 'propionate', 'acetate', 'serotonin', 'dopamine', 'kynurenine', 'hydroxytryptophan', 'GABA', 'tyramine']
selected_rows = ['Alistipes', 'Anaerostipes', 'Bacteroides', 'Barnesiella', 'Bifidobacterium', 'Blautia', 'Collinsella', 'Dialister', 'Erysipelatoclostridium', 'Eubacterium', 'Faecalibacterium', 'Lachnoclostridium', 'Oscillibacter', 'Parabacteroides', 'Prevotella', 'Ruminiclostridium', 'Ruminococcus']
column_names = ['Alistipes', 'Anaerostipes', 'Bacteroides', 'Barnesiella', 'Bifidobacterium', 'Blautia', 'Collinsella', 'Dialister', 'Erysipelatoclostridium', 'Eubacterium', 'Faecalibacterium', 'Lachnoclostridium', 'Oscillibacter', 'Parabacteroides', 'Prevotella', 'Ruminiclostridium', 'Ruminococcus']

#column_names = [ BMI ,  butyrate ,  propionate ,  acetate ,  serotonin ,  dopamine ,  kynurenine ,  hydroxytryptophan ,  GABA ,  tyramine ]

#sns.heatmap(data=M, annot=True, cmap='coolwarm', square=True, xticklabels=selected_rows, yticklabels=column_names)
df_correlation = pd.DataFrame(M,index=column_names, columns= selected_rows)
df_p_value = pd.DataFrame(p_values, index=column_names, columns=selected_rows)
        # Create a figure with two subplots
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(16, 14))
        # Plot the correlation matrix heatmap
sns.heatmap(data=M, annot=True, cmap='coolwarm', xticklabels=selected_rows, yticklabels=column_names,ax=ax1,fmt='.2f', annot_kws={'size':12})
ax1.set_title('Pearson Correlation Coefficients (Controls)', fontsize= 25, pad= 20, color='red')
ax1.set_xlabel('Genus', fontsize= 15, labelpad=15)


#ax1.set_xlabel('Metabolomes',fontsize=15, labelpad=15)

#ax1.set_ylabel('Metabolomes', fontsize = 15, labelpad=10)
ax1.set_ylabel('Genus',fontsize=15,labelpad=10)

ax1.set_yticklabels(column_names,fontsize=12, rotation=0) # 0 for Genus to genus only
ax1.set_xticklabels(selected_rows,fontsize=12,rotation=35)
        # Plot the p-values heatmap
sns.heatmap(data=p_values, annot=True, cmap='coolwarm', xticklabels=selected_rows,yticklabels=column_names, ax=ax2, fmt='.2f', annot_kws={'size':12})
ax2.set_title('P-values', fontsize= 25, pad=20, color='red')
ax2.set_xlabel('Genus', fontsize= 15, labelpad=10)
#ax2.set_xlabel('Metabolomes', fontsize=15, labelpad=10)

#ax2.set_ylabel('Metabolomes', fontsize=15, labelpad=10)
ax2.set_ylabel('Genus',fontsize=15,labelpad=10)
ax2.set_yticklabels(column_names, fontsize=12,rotation=0) # 0 for Genus to genus only
ax2.set_xticklabels(selected_rows,fontsize=12,rotation=35)


#plot the adjusted p-values heatmaps
sns.heatmap(data=adjusted_p_value,annot=True, cmap='coolwarm',xticklabels=selected_rows,yticklabels=column_names,ax=ax3,fmt='.3f',annot_kws={'size':12})
ax3.set_title('Adjusted-P-values',fontsize=25,pad=20,color='red')
ax3.set_xlabel('Genus',fontsize=15,labelpad=10)
ax3.set_ylabel('Genus',fontsize=15, labelpad=10)
ax3.set_xticklabels(selected_rows,fontsize=12,rotation=35)
ax3.set_yticklabels(column_names,fontsize=12,rotation=0)

        # Adjust the spacing between subplots
plt.tight_layout()
        # Show the plot
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/p_values_self_correlation_Genus_control.pdf")