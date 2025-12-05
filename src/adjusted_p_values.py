
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
from scipy.stats import spearmanr
from scipy.stats import skew
from statsmodels.stats.multitest import multipletests
metadata_file = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/once_more_Transposed_cleaned_controls_Metadata.txt'
metadata_line =[]
sum_metadata_line =[]
sum_prev_data_line=[]
with open(metadata_file, 'r') as file:
    mlines = file.readlines()
for mline in mlines[1:]:
    mline_data = mline.strip().split('\t') # Assuming whitespace-separated values
    #print(mline_data)
    #print ("lenght of metadata  = ", len(mline_data))
    sum_metadata_line.append(list(map(float, mline_data)))
    metadata_line.append(mline_data)
print ("######################")
print ("######################")
print ("######################")
prevdata_file= "/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Transposed_to_the_file_of_label_as_column_name_selected_mat_genus_high_prevelance_control.txt"
prevdata_line =[]
with open(prevdata_file, 'r') as file:
    prevlines = file.readlines()
for prevline in prevlines[1:]: # it actually depends on the indexing of the txt file
    prevline_data = prevline.strip().split('\t')  # Assuming whitespace-separated values
    prevdata_line.append(prevline_data)
    sum_prev_data_line.append(list(map(float, prevline_data)))
#print(sum_metadata_line)
print("#######")
#print(sum_metadata_line[0])
#plt.hist(sum_metadata_line[0],bins=10,histtype='step')
#plt.show()

column_names = ['BMI', 'butyrate', 'propionate', 'acetate', 'serotonin', 'dopamine', 'kynurenine', 'hydroxytryptophan', 'GABA', 'tyramine']
for i in range(len(sum_metadata_line)):
    if skew(sum_metadata_line[i]) < -1 or skew(sum_metadata_line[i]) > 1:
        print("the distributions are highly skewed", skew(sum_metadata_line[i]), "  and labels ", column_names[i])
    if (skew(sum_metadata_line[i]) >= -1 and skew(sum_metadata_line[i]) <= -0.5) or (skew(sum_metadata_line[i]) >= 0.5 and skew(sum_metadata_line[i]) <1):
        print("the distributions are moderately skewed  ####### " , skew(sum_metadata_line[i]), "  and labels ", column_names[i])
    if (skew(sum_metadata_line[i]) >= -0.5 and skew(sum_metadata_line[i]) <  0.5):
        print("the distributions are symmetric @@@@@@@@ " ,skew(sum_metadata_line[i]), "  and labels ", column_names[i])

print("##################################")

selected_rows = ['Alistipes', 'Anaerostipes', 'Bacteroides', 'Barnesiella', 'Bifidobacterium', 'Blautia', 'Collinsella', 'Dialister', 'Erysipelatoclostridium', 'Eubacterium', 'Faecalibacterium', 'Lachnoclostridium', 'Oscillibacter', 'Parabacteroides', 'Prevotella', 'Ruminiclostridium', 'Ruminococcus']
for i in range(len(sum_prev_data_line)):
    if skew(sum_prev_data_line[i]) < -1 or skew(sum_prev_data_line[i]) > 1:
        print("the distributions are highly skewed", skew(sum_prev_data_line[i]), "  and labels ", selected_rows[i])
    if (skew(sum_prev_data_line[i]) >= -1 and skew(sum_prev_data_line[i]) <= -0.5) or (skew(sum_prev_data_line[i]) >= 0.5 and skew(sum_prev_data_line[i]) <1):
        print("the distributions are moderately skewed  ####### ", skew(sum_prev_data_line[i]), "  and labels ", selected_rows[i])
    if (skew(sum_prev_data_line[i]) >= -0.5 and skew(sum_prev_data_line[i]) <  0.5):
        print("the distributions are symmetric @@@@@@@@ ", skew(sum_prev_data_line[i]), "  and labels ", selected_rows[i])

##################################################################
##################################################################
##################################################################

cols = len(prevdata_line) # X # 16
rows = len(metadata_line) # Y # 9
# Initialize the correlation matrix
M = np.zeros((rows, cols))
p_values = np.zeros((rows, cols)) # p value
adjusted_p_value= np.zeros((rows, cols))
# Calculate the Pearson correlation coefficient between X and Y and fill the correlation matrix
for i in range(rows):
    for j in range(cols):
        while len(metadata_line[i])< len(prevdata_line[j]):
            metadata_line[i].append(0)
        while len(prevdata_line[j]) < len(metadata_line[i]):
            prevdata_line[j].append(0)
        #print (metadata_line)
        #print( " ###### \n")
        #print(prevdata_line)
        correlation_coefficient, p_value= stats.pearsonr([float(x) for x in metadata_line[i]],[float(y) for y in prevdata_line[j]])
        M[i, j] = correlation_coefficient
        p_values[i, j] = p_value

# Adjusted p-values
flatten_p_values= p_values.flatten()
adjusted_p_value_ = multipletests(flatten_p_values, method='fdr_bh', maxiter=-1)[1]
adjusted_p_value=adjusted_p_value_.reshape((rows,cols))

'''
print(len(adjusted_p_value))
for i in range(len(adjusted_p_value)):
    plt.hist(adjusted_p_value[i], bins=100, histtype='step',color='red',range=[0,1])
plt.show()
if not np.allclose(adjusted_p_value,p_values):
    print("FISHY is going on")
'''

column_names = ['BMI', 'butyrate', 'propionate', 'acetate', 'serotonin', 'dopamine', 'kynurenine', 'hydroxytryptophan', 'GABA', 'tyramine']
#selected_rows = ['Erysipelatoclostridium', 'Barnesiella', 'Collinsella', 'Dialister', 'Anaerostipes', 'Ruminiclostridium', 'Akkermansia', 'Ruminococcus', 'Lachnoclostridium', 'Oscillibacter','Parabacteroides','Eubacterium','Alistipes','Bifidobacterium','Blautia','Prevotella','Faecalibacterium','Bacteroides']
selected_rows = ['Alistipes', 'Anaerostipes', 'Bacteroides', 'Barnesiella', 'Bifidobacterium', 'Blautia', 'Collinsella', 'Dialister', 'Erysipelatoclostridium', 'Eubacterium', 'Faecalibacterium', 'Lachnoclostridium', 'Oscillibacter', 'Parabacteroides', 'Prevotella', 'Ruminiclostridium', 'Ruminococcus']

df_correlation = pd.DataFrame(M,index=column_names, columns= selected_rows)
df_p_value = pd.DataFrame(p_values, index=column_names, columns=selected_rows)

#Create a figure with two subplots
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(16, 14))
#Plot the correlation matrix heatmap
sns.heatmap(data=M, annot=True, cmap='coolwarm', xticklabels=selected_rows, yticklabels=column_names,ax=ax1,fmt='.3f', annot_kws={'size':12})
ax1.set_title('Pearson Correlation Coefficients (Controls)', fontsize= 25, pad= 20, color='red')
ax1.set_xlabel('Genus', fontsize= 15, labelpad=15)
ax1.set_ylabel('Metabolomes', fontsize = 15, labelpad=10)
ax1.set_yticklabels(column_names,fontsize=12, rotation=20)
ax1.set_xticklabels(selected_rows,fontsize=12,rotation=70)
#Plot the p-values heatmap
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

#Adjust the spacing between subplots
plt.tight_layout()
#Show the plot
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/p_values_correlation_control_adjusted_p_value.pdf")






