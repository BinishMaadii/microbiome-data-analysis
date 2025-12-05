import numpy as np
import matplotlib.ticker as ticker
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


'''
# Results of the long jump finals at four Olympic games
athens = pd.DataFrame({
    'Men': [8.59, 8.47, 8.32, 8.31, 8.25, 8.24, 8.23, 8.21],
    'Women': [7.07, 7.05, 7.05, 6.96, 6.85, 6.83, 6.80, 6.73]
})
beijing = pd.DataFrame({
    'Men': [8.34, 8.24, 8.20, 8.19, 8.19, 8.16, 8.07, 8.00],
    'Women': [7.04, 7.03, 6.91, 6.79, 6.76, 6.70, 6.64, 6.58]
})
london = pd.DataFrame({
    'Men': [8.31, 8.16, 8.12, 8.11, 8.10, 8.07, 8.01, 7.93],
    'Women': [7.12, 7.07, 6.89, 6.88, 6.77, 6.76, 6.72, 6.67]
})

datasets = [athens, beijing, london]





# Sample data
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

data_group3 = pd.DataFrame({
    'BMI': [22.83, 20.15, 24.71],
    'butyrate': [1.418, 3.232, 0.767],
    'propionate': [1, 3.222, 1.188],
    'hydroxytryptophan': [0.028, 0.082, 0.165],
    'GABA': [1.577, 1.941, 1.127],
    'tyramine': [2.578, 5.507, 2.401]
})
'''

data = pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/log10_abundance_summary_all_groups_1_percent_abundant.txt",delimiter = '\t')



#print(data.iloc[:,0])
row_name = data.iloc[:,0]
#rint(len(row_name))
#data_pd = data.iloc[:,1:]
#data_pd = np.quantile((data.iloc[:,1]),[0,0.25,0.5,0.75,1])
#print(data_pd)
control = ((data.iloc[:,1]))
patient_T1 = ((data.iloc[:,2]))
patient_T2 = ((data.iloc[:,3]))
print (control)

datasets = [control,patient_T1,patient_T2]
colours = ['blue', 'red', 'yellow']
# Set x-positions for boxes
x_pos_range = np.arange(len(datasets)) / (len(datasets) - 1)
x_pos = (x_pos_range * 0.5) + 0.9 # 0.75
'''
for i, data in enumerate(datasets):
    bp = plt.boxplot(
        np.array(data), sym='', whis=[0, 100], widths=0.6 / len(datasets),
        labels=list(datasets[0]), vert = False, patch_artist=True,
        positions=[x_pos[i] + j * 1 for j in range(len(data.T))]
    )
'''

# Plot
for i, data in enumerate(datasets):
    bp = plt.boxplot(
        np.array(data), sym='', whis=[0, 100], widths=0.6 / len(datasets),
        labels=list(row_name), vert = False, patch_artist=True,
        positions=[x_pos[i] + j * 1 for j in range(len(data.T))]
    )
    # Fill the boxes with colours (requires patch_artist=True)
    k = i % len(colours)
    for box in bp['boxes']:
        box.set(facecolor=colours[k])
    for element in ['boxes', 'fliers', 'means', 'medians']:
        plt.setp(bp[element], color=colours[k])
    for element in ['whiskers', 'caps']:
        plt.setp(bp[element], color=colours[k])
        plt.setp(bp[element], color=colours[k])
# Titles
plt.title('Long Jump Finals at the Last Four Olympic Games')
plt.ylabel('Distance [m]')
# Axis ticks and labels
plt.yticks(np.arange(len(list(datasets[0]))) + 1)
plt.gca().yaxis.set_minor_locator(ticker.FixedLocator(
    np.array(range(len(list(datasets[0])) + 1)) + 0.5)
)
plt.gca().tick_params(axis='y', which='minor', length=4)
plt.gca().tick_params(axis='y', which='major', length=0)
# Change the limits of the x-axis
plt.ylim([0.5, len(list(datasets[0])) + 5.5])

plt.show()




import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

#control = pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt", delimiter = '\t')
control = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
control.head(2)
type(control)
sns.set(style='whitegrid')
plt.figure(figsize=(10,10))
sns.boxplot(data=control,width=0.5,palette='bright', orient='h')
plt.xticks(rotation=45, ha='right',rotation_mode='anchor', fontsize=10)
plt.ylabel("Spread", fontsize=15,labelpad=15)
plt.xlabel("Metabolomic", fontsize = 15, labelpad=15)
plt.title("Control group", fontsize=25)
plt.tight_layout()
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/boxplot_of_metabolimc_control.pdf")



import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Sample data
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

data_group3 = pd.DataFrame({
    'BMI': [22.83, 20.15, 24.71],
    'butyrate': [1.418, 3.232, 0.767],
    'propionate': [1, 3.222, 1.188],
    'hydroxytryptophan': [0.028, 0.082, 0.165],
    'GABA': [1.577, 1.941, 1.127],
    'tyramine': [2.578, 5.507, 2.401]
})

# Add a new column to indicate the dataset
data_group1['Dataset'] = 'Group 1'
data_group2['Dataset'] = 'Group 2'
data_group3['Dataset'] = 'Group 3'

# Concatenate all dataframes
combined_data = pd.concat([data_group1, data_group2, data_group3])

sns.set(style='whitegrid')
plt.figure(figsize=(10, 10))
sns.boxplot(data=combined_data, y='Dataset', x='BMI', width=0.5, palette='bright', orient='h')
plt.xlabel("Dataset", fontsize=15, labelpad=15)
plt.ylabel("BMI", fontsize=15, labelpad=15)
plt.title("Boxplots of BMI across Datasets", fontsize=25)
plt.tight_layout()
plt.show()
################## done ? #######


import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Sample data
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

data_group3 = pd.DataFrame({
    'BMI': [22.83, 20.15, 24.71],
    'butyrate': [1.418, 3.232, 0.767],
    'propionate': [1, 3.222, 1.188],
    'hydroxytryptophan': [0.028, 0.082, 0.165],
    'GABA': [1.577, 1.941, 1.127],
    'tyramine': [2.578, 5.507, 2.401]
})

#feature = data_group1[0:0]
#print (feature)
# Combine all dataframes into a single dataframe
data_frames = [data_group1, data_group2, data_group3]
combined_data = pd.concat(data_frames, keys=['Group 1', 'Group 2', 'Group 3'], names=['Dataset'])

# Get a list of all features (excluding 'BMI')
#features = [col for col in combined_data.columns if col != 'BMI']
features = [col for col in combined_data.columns]
# Set seaborn style and figure size
sns.set(style='whitegrid')
plt.figure(figsize=(10, 10))
#fig, axes = plt.subplots(figsize=(10,10))
# Iterate through each feature and create grouped boxplots
for idx, feature in enumerate(features):
    plt.subplot(len(features), 1, idx + 1)
    sns.boxplot(data=combined_data.reset_index(), x=feature, y='Dataset', width=0.3, palette='bright', orient='h',ax=plt.gca())
    plt.xlabel(" ", fontsize=15, labelpad=15)
    plt.ylabel(feature, fontsize=15, labelpad=15)
    #plt.title(f"Boxplots of {feature} across Datasets", fontsize=15)
    # Adjust layout and show the plots
    #plt.tight_layout()
    plt.show()

#############

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Sample data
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

data_group3 = pd.DataFrame({
    'BMI': [22.83, 20.15, 24.71],
    'butyrate': [1.418, 3.232, 0.767],
    'propionate': [1, 3.222, 1.188],
    'hydroxytryptophan': [0.028, 0.082, 0.165],
    'GABA': [1.577, 1.941, 1.127],
    'tyramine': [2.578, 5.507, 2.401]
})

# Combine all dataframes into a single dataframe
data_frames = [data_group1, data_group2, data_group3]
combined_data = pd.concat(data_frames, keys=['Group 1', 'Group 2', 'Group 3'], names=['Dataset'])

# Get a list of all features (excluding 'BMI')
features = [col for col in combined_data.columns]

# Set seaborn style and figure size
sns.set(style='whitegrid')
plt.figure(figsize=(10, 10))


# Loop through each feature and create a boxplot
for feature in features:
    sns.boxplot(data=combined_data.reset_index(), x=feature, y='Dataset', width=0.5, palette='bright', orient='h')
    plt.xlabel("Values", fontsize=15, labelpad=15)
    plt.ylabel("Dataset", fontsize=15, labelpad=15)
    plt.title(f"Grouped Boxplot of {feature} across Datasets", fontsize=15)
    plt.tight_layout()
    plt.show()


# Create the grouped boxplot
sns.boxplot(data=combined_data.reset_index(), x='Dataset', y=features, width=0.5, palette='bright', orient='h')

# Set X and Y labels
plt.xlabel("Values", fontsize=15, labelpad=15)
plt.ylabel("Dataset", fontsize=15, labelpad=15)

# Set title
plt.title("Grouped Boxplots of Features across Datasets", fontsize=15)

# Adjust layout and show the plot
plt.tight_layout()
plt.show()
