
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Define the prevalence shift calculation function
def prevalence_shift(x_pos, x_neg, cutoff=1e-06):
    pr_pos = np.mean(x_pos >= cutoff)
    pr_neg = np.mean(x_neg >= cutoff)
    pr_shift = np.array([pr_pos - pr_neg]) #, pr_neg, pr_pos])
    return pr_shift

'''
# Example data
data_group1 = pd.DataFrame({
    'Akk': [2, 20.15, 24.71],
    'Bacteroidi': [1.418, 3.232, 7],
    'provetalla': [1.561, 3.222, 8],
    'bla': [8, 2, 0.165],
    'blahblaah': [1.577, 1.941, 7],
    'blablabla': [2.578, 5.507, 4]
})

feature_data_1 = pd.DataFrame({
    'BMI': [22.83, 20.15, 24.71],
    'butyrate': [1.418, 3.232, 0.767],
    'propionate': [1, 3.222, 1.188],
    'hydroxytryptophan': [0.028, 0.082, 0.165],
    'GABA': [1.577, 1.941, 1.127],
    'tyramine': [2.578, 5.507, 2.401]
})

data_group2 = pd.DataFrame({
    'Akk': [28, 20.15, 24.71],
    'Bacteroidi': [8, 3.232, 7],
    'provetalla': [1, 22, 8],
    'bla': [8, 2, 0.165],
    'blahblaah': [1.577, 1.941, 7],
    'blablabla': [78, 50, 4]
})

feature_data_2 = pd.DataFrame({
    'BMI': [22.83, 20.15, 24.71],
    'butyrate': [18, 3.232, 0.767],
    'propionate': [10, 3.222, 1.188],
    'hydroxytryptophan': [28, 0.082, 0.165],
    'GABA': [17, 1.941, 1.127],
    'tyramine': [578, 507, 401]
})


'''


data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')

data_group2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T1.txt',sep='\s+')

feature_data_1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')

feature_data_2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')

# Concatenate data_group2 with feature_data_2
#data_group2_with_features = pd.concat([data_group2, feature_data_2], axis=1)
x_neg = pd.concat([data_group2, feature_data_2], axis=1)
x_pos = pd.concat([data_group1, feature_data_1], axis=1)

# Concatenate data_group1 with feature_data_1
#data_group1_with_features = pd.concat([data_group1, feature_data_1], axis=1)
#print (data_group1_with_features)

# Calculate prevalence shift for each column
pr_shift = pd.DataFrame()

for column in x_neg.columns:
    #print(column)
    #x_pos = [column]
    #x_neg = feature_data_2[column]
    shift = prevalence_shift(x_pos, x_neg)
    #print(shift)  # Print prevalence shift for each column
    pr_shift[column] = [shift]  # Store prevalence shift value in pr_shift DataFrame

# Create a figure and axis
fig, ax = plt.subplots(figsize=(10, 6))

# Plot the positive and negative parts of the stack
variables = pr_shift.columns
num_variables = len(variables)

colors = ['blue', 'red', 'green', 'purple', 'orange', 'pink']  # Change or add more colors if needed

for i, variable in enumerate(variables):
    print(pr_shift[variable], "variabels are ")
    ax.barh(i, np.maximum(0, pr_shift[variable]), color='grey', label=f'Increase in {variable}')
    #ax.barh(i, np.minimum(0, pr_shift[variable]), color='grey', label=f'Decrease in {variable}')

# Set the x-axis limits and ticks
max_abs_shift = np.max(np.abs(pr_shift.values))
#ax.set_xlim(-max_abs_shift, max_abs_shift)
ax.set_xlim(-0.0001,0.0001)
ax.axvline(x=0, color='black', linewidth=1)

# Set the y-axis ticks and labels
ax.set_yticks(np.arange(num_variables))
ax.set_yticklabels(variables)
ax.invert_yaxis()

# Set labels and legend
ax.set_xlabel('Prevalence Shift')

# Show the plot
#plt.tight_layout()
plt.show()



#########################################################
#########################################################
#########################################################


'''
# Example data
data_group1 = pd.DataFrame({
    'Akk': [2, 20.15, 24.71],
    'Bacteroidi': [1.418, 3.232, 7],
    'provetalla': [1.561, 3.222, 8],
    'bla': [8, 2, 0.165],
    'blahblaah': [1.577, 1.941, 7],
    'blablabla': [2.578, 5.507, 4]
})

feature_data_1 = pd.DataFrame({
    'BMI': [22.83, 20.15, 24.71],
    'butyrate': [1.418, 3.232, 0.767],
    'propionate': [1, 3.222, 1.188],
    'hydroxytryptophan': [0.028, 0.082, 0.165],
    'GABA': [1.577, 1.941, 1.127],
    'tyramine': [2.578, 5.507, 2.401]
})



data_group2 = pd.DataFrame({
    'Akk': [2, 20.15, 24.71],
    'Bacteroidi': [1.418, 3.232, 7],
    'provetalla': [1.561, 3.222, 8],
    'bla': [8, 2, 0.165],
    'blahblaah': [1.577, 1.941, 7],
    'blablabla': [2.578, 5.507, 4]
})

feature_data_2 = pd.DataFrame({
    'BMI': [22.83, 20.15, 24.71],
    'butyrate': [1.418, 3.232, 0.767],
    'propionate': [1, 3.222, 1.188],
    'hydroxytryptophan': [0.028, 0.082, 0.165],
    'GABA': [1.577, 1.941, 1.127],
    'tyramine': [2.578, 5.507, 2.401]
})


'''
data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')
#print(control.loc[:,"Bacteroides"])
#print(control.iloc[:,1])
#print(control.iloc[:0])
data_group2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T1.txt',sep='\s+')


