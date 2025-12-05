import math

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ranksums, wilcoxon, mannwhitneyu, shapiro, ttest_ind
import os
from matplotlib.patches import FancyArrowPatch
from statsmodels.stats.multitest import multipletests
################################################## Metadata ##################################################

control = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
#print(control.iloc[:,1])
patient_T1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')
patient_T2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T2_Metadata.txt',sep='\s+')


control


#control = pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/sample_df_ENET_CV_control.csv", sep='\s+')
#patient_T1= pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/sample_df_ENET_CV_patient_T1.csv", sep='\s+')
#patient_T2= pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/sample_df_ENET_CV_patient_T2.csv", sep='\s+')



control = pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/metabolite_ENET_CV_control.csv", sep='\s+')
patient_T2 = pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/metabolite_ENET_CV_patient_T2.csv", sep='\s+')
patient_T1= pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/metabolite_ENET_CV_patient_T1.txt", sep='\s+')


control = pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/control_value_microbiome ENET_CV_control.csv", sep='\s+')
patient_T1 = pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/patient_T1_value_microbiome_ENET_CV_patient_T1.csv", sep='\s+')
patient_T2 = pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/patient_T2_value_microbiome_ENET_CV_patient_T2.csv", sep='\s+')


'''
##############################################################################################################
###################################    Metagenomics    #################################################
########################################################################################################################
control = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')
#print(control.loc[:,"Bacteroides"])
#print(control.iloc[:,1])
#print(control.iloc[:0])
patient_T1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T1.txt',sep='\s+')
patient_T2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T2.txt',sep='\s+')
##############################################################################################################
'''


############ Metagenomic for log scaled data

control = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/log10_scaled_relative_abundance_control.txt', sep='\s+')
patient_T1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/log10_scaled_relative_abundance_patient_T1.txt', sep = '\s+')
patient_T2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/log10_scaled_relative_abundance_patient_T2.txt', sep='\s+')

import seaborn as sns
# Function to check normality using Shapiro-Wilk test
def is_normal(data):
    _, p_value = shapiro(data)
    return p_value > 0.05

'''
# Loop through each column in the DataFrame
for column in control.columns:
    # Extract the column data
    column_data = control[column]
    # Perform the Shapiro-Wilk test
    stat, p = shapiro(column_data)
    # Set a significance level (e.g., 0.05)
    significance_level = 0.05
    # Check the p-value against the significance level
    if p < significance_level:
        print(f"The '{column}' ###")
    else:
        print(f"The '{column}' column may follow a normal distribution.")
        # Plot a histogram for the non-normally distributed column
# Loop through each column in the DataFrame
for column in patient_T1.columns:
    # Extract the column data
    column_data = control[column]
    # Perform the Shapiro-Wilk test
    stat, p = shapiro(column_data)
    # Set a significance level (e.g., 0.05)
    significance_level = 0.05
    # Check the p-value against the significance level
    if p < significance_level:
        print(f"The '{column}' ###")
    else:
        print(f"The '{column}' column may follow a normal distribution.")
# Loop through each column in the DataFrame
for column in patient_T2.columns:
    # Extract the column data
    column_data = control[column]
    # Perform the Shapiro-Wilk test
    stat, p = shapiro(column_data)
    # Set a significance level (e.g., 0.05)
    significance_level = 0.05
    # Check the p-value against the significance level
    if p < significance_level:
        print(f"The '{column}' ###")
    else:
        print(f"The '{column}' column may follow a normal distribution.")
'''
# Create an empty DataFrame to store results
results = pd.DataFrame(columns=['Comparison', 'p-value'])

output_directory = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/simulated_Boxplots'
# Loop through each column
for column in control.columns[0:]:
    data_group1 = control[column]
    data_group2 = patient_T1[column]
    data_group3 = patient_T2[column]
    # Create a DataFrame for the data
    data = pd.DataFrame({'Control': data_group1, 'Patient at $T_1$': data_group2, 'Patient at $T_2$': data_group3})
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
                #print( 'in else', "i = ", i , "j = ", j )
    # Adjusted p-values
    #flatten_p_values = log10_p_values_wihtout_adjusting.flatten()
    #adjusted_p_value_ = multipletests(log10_p_values_without_adjusting, method='bonferroni', maxiter=-1)[1]
    #adjusted_p_value = adjusted_p_value_.reshape((rows, cols))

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
            #label = f'p = {p_value:.1e} ({test_type})' if p_value < 1e-4 else f'p = {p_value:.4f} ({test_type})'
            color = 'red'
        else:
            #label = f'p = {p_value:.1e} ({test_type})' if p_value < 1e-4 else f'p = {p_value:.4f} ({test_type})'
            label = f'p = {p_value:.1e} ({test_type})'
            color = 'blue'
        # Plot and label the p-value
        plt.plot([x1, x1, x2, x2], [y, y + 2, y + 2, y], lw=1.5, c=col)
        plt.text((x1 + x2) * .5, y + 2, label, ha='center', va='bottom', color=color, fontsize=14)
        results.loc[f'{column} - {data.columns[x1]} vs {data.columns[x2]}'] = [f'{column}',log10_p_values_without_adjusting[i]]

    '''
    # Perform statistical annotation
    #h =2
    col = 'k'
    # for metabolomics
    #for i, (x1, x2, y_offset) in enumerate([(0, 1, 2), (1, 2, 5), (2, 0, 8)]):
    for i, (x1, x2, y_offset) in enumerate([(0,1,2), (2,0,8), (1,2,5)]):
    #for i, (x1, x2, y_offset) in enumerate([(0, 1, 2), (2, 0, 8)]):
        y = max(data_group1) + y_offset
        print ("i = ",i, "p_value ", log10_p_values_without_adjusting[i])
        plt.plot([x1, x1, x2, x2], [y, y + 2, y + 2, y], lw=1.5, c=col)
        plt.text((x1 + x2) * .5, y + 2, f'p = {log10_p_values_without_adjusting[i]:.7f}', ha='center', va='bottom', color=col)
        results.loc[f'{column} - {data.columns[x1]} vs {data.columns[x2]}'] = [f'{column}', log10_p_values_without_adjusting[i]]
        #plt.text((x1 + x2) * .5, y + 2, f'p = {adjusted_p_value_[i]:.7f}', ha='center', va='bottom', color=col)
        #results.loc[f'{column} - {data.columns[x1]} vs {data.columns[x2]}'] = [f'{column}', adjusted_p_value_[i]]
    '''

    '''
    # for metagenomics
    for i, (x1, x2) in enumerate([(0, 1), (1, 2), (2, 0)]):
        max_offset = max(max(data_group1), max(data_group2), max(data_group3)) * 0.1  # Adjust this factor as needed
        y_offset = max_offset * (i + 8) # this helps to adjust the height of bars and text
        arrow = FancyArrowPatch((x1,y_offset+0.1, y_offset+0.1), (x2,y_offset +0.1),arrowstyle='<->',color=col,mutation_scale=10)
        ax.add_patch(arrow)
        plt.plot([x1, x1, x2, x2], [y_offset, y_offset + 0.2, y_offset + 0.2, y_offset], lw=1.5, c=col)
        plt.text((x1 + x2) * .5, y_offset + 0.2, f'p = {log10_p_values[i]:.7f}', ha='center', va='bottom', color=col)
        results.loc[f'{column} - {data.columns[x1]} vs {data.columns[x2]}'] = [f'{column}', log10_p_values[i]]
    '''
    plt.subplots_adjust(top=0.85, bottom=0.8, left=0.93, right=0.95)
    # Add labels
    plt.xticks(range(len(data.columns)), data.columns, fontsize=20)
    #plt.title('Data spread comparison for ' + column, fontsize=19)
    #plt.ylabel('log10(rel.ab) for ' + column, fontsize=20, labelpad=2)
    plt.ylabel(column, fontsize=20, labelpad=2)
    plt.tight_layout()
    plt.show()
    # Save the plot with a corresponding label
    #plot_filename = os.path.join(output_directory, f'log10_plot_{column}.png')
    #plot_filename = os.path.join(output_directory, f'plot_{column}.pdf')
    plot_filename = os.path.join(output_directory, f'plot_{column}.png')
    plt.savefig(plot_filename)


# Display the results DataFrame
print(results)


##########







############################   Butyrate ############################

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ranksums


control = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
#print(control.iloc[:,1])

patient_T1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')
patient_T2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T2_Metadata.txt',sep='\s+')


'''
data_group1 = control.iloc[:,0]
data_group2= patient_T1.iloc[:,0]
data_group3= patient_T2.iloc[:,0]
'''

data_group1= control.iloc[:,1]
data_group2=patient_T1.iloc[:,1]
data_group3=patient_T2.iloc[:,1]

'''
# Prepare data for three groups (replace with your data)
data_group1 = [15, 18, 20, 21, 22, 23, 25, 26, 28]
data_group2 = [10, 14, 16, 17, 19, 20, 24, 27, 29]
data_group3 = [8, 12, 13, 15, 18, 22, 24, 26, 30]
'''


# Create a DataFrame for the data
data = pd.DataFrame({'Control': data_group1, 'Patient at T1': data_group2, 'Patient at T2': data_group3})

# Create a box plot using Seaborn
plt.figure(figsize=(10, 8))
#ax = sns.boxplot(data=data)
ax= sns.stripplot(data=data)
# Perform the Wilcoxon rank-sum tests for all pairwise combinations
groups = [data_group1, data_group2, data_group3]
p_values = []

for i in range(len(groups)):
    for j in range(i + 1, len(groups)):
        statistic, p_value = ranksums(groups[i], groups[j])
        p_values.append(p_value)

# Perform statistical annotation
x1, x2, x3 = 0, 1, 2  # Indices of columns 'Group 1', 'Group 2', and 'Group 3'
y, h, col = max(data_group1) + 2, 2, 'k'

# Annotation between Group 1 and Group 2
plt.plot([x1, x1, x2, x2], [y+2, y+h+2, y+h+2, y+2], lw=1.5, c=col)
plt.text((x1+x2)*.5, y+h+2, f'p = {p_values[0]:.7f}', ha='center', va='bottom', color=col)

# Annotation between Group 2 and Group 3
plt.plot([x2, x2, x3, x3], [y+5, y+h+5, y+h+5, y+5], lw=1.5, c=col)
plt.text((x2+x3)*.5, y+h+5, f'p = {p_values[1]:.7f}', ha='center', va='bottom', color=col)

# Annotation between Group 3 and Group 1
plt.plot([x3, x3, x1, x1], [y+8, y+h+8, y+h+8, y+8], lw=1.5, c=col)
plt.text((x3+x1)*.5, y+h+8, f'p = {p_values[2]:.7f}', ha='center', va='bottom', color=col)

plt.subplots_adjust(top=0.85, bottom=0.8, left=0.8, right=0.85)
# Add labels
plt.xticks(range(len(data.columns)), data.columns)
plt.title('Data spread comparison', fontsize =19)
plt.ylabel('Butyrate', fontsize=13, labelpad=10)

plt.tight_layout()
plt.show()

plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/boxplot_butyrate_control_patient_T1_patient_T2.pdf")

############################  BMI  ############################


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ranksums

control = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
#print(control.iloc[:,1])
patient_T1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')
patient_T2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T2_Metadata.txt',sep='\s+')

data_group1 = control.iloc[:,0]
data_group2= patient_T1.iloc[:,0]
data_group3= patient_T2.iloc[:,0]

'''
data_group1= control.iloc[:,1]
data_group2=patient_T1.iloc[:,1]
data_group3=patient_T2.iloc[:,1]

'''
'''
# Prepare data for three groups (replace with your data)
data_group1 = [15, 18, 20, 21, 22, 23, 25, 26, 28]
data_group2 = [10, 14, 16, 17, 19, 20, 24, 27, 29]
data_group3 = [8, 12, 13, 15, 18, 22, 24, 26, 30]
'''


# Create a DataFrame for the data
data = pd.DataFrame({'Control': data_group1, 'Patient at T1': data_group2, 'Patient at T2': data_group3})

# Create a box plot using Seaborn
plt.figure(figsize=(10, 8))
#ax = sns.boxplot(data=data)
ax= sns.stripplot(data=data)
# Perform the Wilcoxon rank-sum tests for all pairwise combinations
groups = [data_group1, data_group2, data_group3]
p_values = []

for i in range(len(groups)):
    for j in range(i + 1, len(groups)):
        statistic, p_value = ranksums(groups[i], groups[j])
        p_values.append(p_value)

# Perform statistical annotation
x1, x2, x3 = 0, 1, 2  # Indices of columns 'Group 1', 'Group 2', and 'Group 3'
y, h, col = max(data_group1) + 2, 2, 'k'

# Annotation between Group 1 and Group 2
plt.plot([x1, x1, x2, x2], [y+2, y+h+2, y+h+2, y+2], lw=1.5, c=col)
plt.text((x1+x2)*.5, y+h+2, f'p = {p_values[0]:.7f}', ha='center', va='bottom', color=col)

# Annotation between Group 2 and Group 3
plt.plot([x2, x2, x3, x3], [y+5, y+h+5, y+h+5, y+5], lw=1.5, c=col)
plt.text((x2+x3)*.5, y+h+5, f'p = {p_values[1]:.7f}', ha='center', va='bottom', color=col)

# Annotation between Group 3 and Group 1
plt.plot([x3, x3, x1, x1], [y+8, y+h+8, y+h+8, y+8], lw=1.5, c=col)
plt.text((x3+x1)*.5, y+h+8, f'p = {p_values[2]:.7f}', ha='center', va='bottom', color=col)

plt.subplots_adjust(top=0.85, bottom=0.8, left=0.8, right=0.85)
# Add labels
plt.xticks(range(len(data.columns)), data.columns)
plt.title('Data spread comparison', fontsize =19)
plt.ylabel('BMI', fontsize=13, labelpad=10)

plt.tight_layout()
plt.show()

plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/boxplot_BMI_control_patient_T1_patient_T2.pdf")


############################  do not understand  Bacteriodities  ############################



import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ranksums


control = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')
#print(control.loc[:,"Bacteroides"])
#print(control.iloc[:,1])
print(control.iloc[:0])
patient_T1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T1.txt',sep='\s+')
patient_T2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T2.txt',sep='\s+')


'''
data_group1=control.loc[:,"Bacteroides"]
data_group2=patient_T1.loc[:,"Bacteroides"]
data_group3=patient_T2.loc[:,"Bacteroides"]

'''


data_group1=control.loc[:,"Bifidobacterium"]
data_group2=patient_T1.loc[:,"Bifidobacterium"]
data_group3=patient_T2.loc[:,"Bifidobacterium"]



'''
data_group1 = control.iloc[:,0]
data_group2= patient_T1.iloc[:,0]
data_group3= patient_T2.iloc[:,0]
'''
'''
data_group1= control.iloc[:,1]
data_group2=patient_T1.iloc[:,1]
data_group3=patient_T2.iloc[:,1]
'''

'''
# Prepare data for three groups (replace with your data)
data_group1 = [15, 18, 20, 21, 22, 23, 25, 26, 28]
data_group2 = [10, 14, 16, 17, 19, 20, 24, 27, 29]
data_group3 = [8, 12, 13, 15, 18, 22, 24, 26, 30]
'''


# Create a DataFrame for the data
data = pd.DataFrame({'Control': data_group1, 'Patient at T1': data_group2, 'Patient at T2': data_group3})

# Create a box plot using Seaborn
plt.figure(figsize=(10, 8))
ax = sns.boxplot(data=data)

# Perform the Wilcoxon rank-sum tests for all pairwise combinations
groups = [data_group1, data_group2, data_group3]
p_values = []

for i in range(len(groups)):
    for j in range(i + 1, len(groups)):
        statistic, p_value = ranksums(groups[i], groups[j])
        p_values.append(p_value)

# Perform statistical annotation
x1, x2, x3 = 0, 1, 2  # Indices of columns 'Group 1', 'Group 2', and 'Group 3'
y, h, col = max(data_group1) + 2, 2, 'k'

# Annotation between Group 1 and Group 2
plt.plot([x1, x1, x2, x2], [y+2, y+h+2, y+h+2, y+2], lw=1.5, c=col)
plt.text((x1+x2)*.5, y+h+2, f'p = {p_values[0]:.7f}', ha='center', va='bottom', color=col)

# Annotation between Group 2 and Group 3
plt.plot([x2, x2, x3, x3], [y+5, y+h+5, y+h+5, y+5], lw=1.5, c=col)
plt.text((x2+x3)*.5, y+h+5, f'p = {p_values[1]:.7f}', ha='center', va='bottom', color=col)

# Annotation between Group 3 and Group 1
plt.plot([x3, x3, x1, x1], [y+8, y+h+8, y+h+8, y+8], lw=1.5, c=col)
plt.text((x3+x1)*.5, y+h+8, f'p = {p_values[2]:.7f}', ha='center', va='bottom', color=col)

plt.subplots_adjust(top=0.85, bottom=0.8, left=0.8, right=0.85)
# Add labels
plt.xticks(range(len(data.columns)), data.columns)
plt.title('Data spread comparison', fontsize =19)
plt.ylabel('Bifidobacterium', fontsize=13, labelpad=10)

plt.tight_layout()
plt.show()

plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/boxplot_Bifidobacterium_control_patient_T1_patient_T2.pdf")
