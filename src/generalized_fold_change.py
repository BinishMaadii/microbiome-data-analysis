import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def generalized_fold_change(x, y, base=10, steps=0.05, pseudo=1e-06):
    # Calculate the logarithmic mean difference for predefined quantiles
    q_range = np.arange(steps, 1, steps)
    fold_changes = []
    for q in q_range:
        x_quantile = np.quantile(x, q)
        y_quantile = np.quantile(y, q)
        fc = np.log10(y_quantile + pseudo) - np.log10(x_quantile + pseudo)
        fold_changes.append(fc)

    # Calculate the mean of fold changes
    mean_fc = np.mean(fold_changes)

    return mean_fc

'''
# Example data
data_group1 = pd.DataFrame({
    'BMI': [2, 20.15, 24.71],
    'butyrate': [1.418, 3.232, 7],
    'propionate': [1.561, 3.222, 8],
    'hydroxytryptophan': [8, 2, 0.165],
    'GABA': [1.577, 1.941, 7],
    'tyramine': [2.578, 5.507, 4]
})

data_group2 = pd.DataFrame({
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

# Calculate generalized fold change for each column
gfc = pd.DataFrame()
for column in data_group1.columns:
    x = data_group1[column]
    y = data_group2[column]
    fc = generalized_fold_change(x, y)
    print(fc)  # Print fold change for each column
    gfc[column] = [fc]  # Store fold change value in gfc DataFrame
# Create a figure and axis
fig, ax = plt.subplots(figsize=(10, 6))
# Plot the positive and negative parts of the stack
variables = gfc.columns
num_variables = len(variables)
colors = ['blue', 'red', 'green', 'purple', 'orange', 'pink']  # Change or add more colors if needed

for i, variable in enumerate(variables):
    ax.barh(i, np.maximum(0, gfc[variable]), color='grey', label=f'Increase in {variable}')
    ax.barh(i, np.minimum(0, gfc[variable]), color='grey', label=f'Decrease in {variable}')

# Set the x-axis limits and ticks
max_abs_gfc = np.max(np.abs(gfc.values))
ax.set_xlim(-max_abs_gfc, max_abs_gfc)
ax.axvline(x=0, color='black', linewidth=1)
# Set the y-axis ticks and labels
ax.set_yticks(np.arange(num_variables))
ax.set_yticklabels(variables)
ax.invert_yaxis()
# Set labels and legend
ax.set_xlabel('Generalized Fold Change')
# Show the plot
plt.tight_layout()
plt.show()






##############


import numpy as np
import pandas as pd

def generalized_fold_change(x, y, base=10, steps=0.05, pseudo=1e-05):
    # Calculate the logarithmic mean difference for predefined quantiles
    q_range = np.arange(steps, 1, steps)
    fold_changes = []

    for q in q_range:
        x_quantile = np.quantile(x, q)
        y_quantile = np.quantile(y, q)

        fc = np.log(y_quantile + pseudo) - np.log(x_quantile + pseudo)
        fold_changes.append(fc)

    # Calculate the mean of fold changes
    mean_fc = np.mean(fold_changes)

    return mean_fc


data_group1 = pd.DataFrame({
    'BMI': [2, 20.15, 24.71],
    'butyrate': [1.418, 3.232, 7],
    'propionate': [1.561, 3.222, 8],
    'hydroxytryptophan': [8, 2, 0.165],
    'GABA': [1.577, 1.941, 7],
    'tyramine': [2.578, 5.507, 4]
})

data_group2 = pd.DataFrame({
    'BMI': [22.83, 20.15, 24.71],
    'butyrate': [1.418, 3.232, 0.767],
    'propionate': [1, 3.222, 1.188],
    'hydroxytryptophan': [0.028, 0.082, 0.165],
    'GABA': [1.577, 1.941, 1.127],
    'tyramine': [2.578, 5.507, 2.401]
})

# Calculate generalized fold change for each column
for column in data_group1.columns:
    x = data_group1[column]
    y = data_group2[column]

    gfc = generalized_fold_change(x, y)
    print(f"Generalized Fold Change for '{column}': {gfc}")


#################
#######################
#######################


import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')
#print(control.loc[:,"Bacteroides"])
#print(control.iloc[:,1])
#print(control.iloc[:0])
data_group2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T1.txt',sep='\s+')

'''
# Sample data for two groups (each with 6 variables/columns)
data_group1 = pd.DataFrame({
    'BMI': [2, 20.15, 24.71],
    'butyrate': [1.418, 3.232, 7],
    'propionate': [1.561, 3.222, 8],
    'hydroxytryptophan': [8, 2, 0.165],
    'GABA': [1.577, 1.941, 7],
    'tyramine': [2.578, 5.507, 4]
})

data_group2 = pd.DataFrame({
    'BMI': [22.83, 20.15, 24.71],
    'butyrate': [1.418, 3.232, 0.767],
    'propionate': [1, 3.222, 1.188],
    'hydroxytryptophan': [0.028, 0.082, 0.165],
    'GABA': [1.577, 1.941, 1.127],
    'tyramine': [2.578, 5.507, 2.401]
})
'''

# Calculate the generalized fold change for each variable
gfc_with_NAN = (data_group2 - data_group1) / data_group1
gfc= gfc_with_NAN.dropna()
print(gfc)

# Create a figure and axis
fig, ax = plt.subplots(figsize=(10, 6))

# Plot the positive and negative parts of the stack
variables = gfc.columns
num_variables = len(variables)
colors = ['blue', 'red', 'green', 'purple', 'orange', 'pink']  # Change or add more colors if needed

for i, variable in enumerate(variables):
    ax.barh(i, np.maximum(0, gfc[variable]), color='grey', label=f'Increase in {variable}')
    ax.barh(i, np.minimum(0, gfc[variable]), color='grey', label=f'Decrease in {variable}')

# Set the x-axis limits and ticks
max_abs_gfc = np.max(np.abs(gfc.values))
ax.set_xlim(-max_abs_gfc, max_abs_gfc)
ax.axvline(x=0, color='black', linewidth=1)

# Set the y-axis ticks and labels
ax.set_yticks(np.arange(num_variables))
ax.set_yticklabels(variables)
ax.invert_yaxis()

# Set labels and legend
ax.set_xlabel('Generalized Fold Change')
#ax.legend()

# Show the plot
plt.tight_layout()
plt.show()
