import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Read the data from the file
#data = pd.read_csv("file.txt")

data = pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/log10_abundance_summary_all_groups_1_percent_abundant.txt",delimiter = '\t')


# Extract row names and data for each group
row_name = data.iloc[:, 0]
control = data.iloc[:, 1]
patient_T1 = data.iloc[:, 2]
patient_T2 = data.iloc[:, 3]

# Define quantile ranges for each group
quantile_ranges = [
    (0, 0.9),  # [0%-90%]
    (0.1, 0.8),  # [10%-80%]
    (0.3, 0.7),  # [30%-70%]
    (0.6, 0.8)   # [60%-80%]
]

# Calculate quantile values for each range and group
control_quantiles = [np.quantile(control, q_range) for q_range in quantile_ranges]
patient_T1_quantiles = [np.quantile(patient_T1, q_range) for q_range in quantile_ranges]
patient_T2_quantiles = [np.quantile(patient_T2, q_range) for q_range in quantile_ranges]

# Set the figure size
plt.rcParams["figure.figsize"] = [10, 13]
plt.rcParams["figure.autolayout"] = True

# Array for horizontal bar's position
ind = np.array(range(len(row_name)))

# Bar's width
width = 0.35

fig, ax = plt.subplots()

# Plot stacked bar plots
bottom = np.zeros(len(row_name))
for i in range(len(quantile_ranges)):
    ax.barh(ind - width/2, control_quantiles[i], width, left=bottom, color=f'yellow', label=f'Control {quantile_ranges[i]}')
    ax.barh(ind + width/2, patient_T1_quantiles[i], width, left=bottom, color=f'blue', label=f'Patient_T1 {quantile_ranges[i]}')
    ax.barh(ind + 3*width/2, patient_T2_quantiles[i], width, left=bottom, color=f'red', label=f'Patient_T2 {quantile_ranges[i]}')
    bottom += control_quantiles[i]

# Set Y-axis ticks and ticklabels
ax.set(yticks=ind, yticklabels=row_name, ylim=[2*width - 1, len(ind)])

# Legend at the upper left corner
ax.legend(loc='upper left', bbox_to_anchor=(1, 1))

# Display the plot
plt.show()








import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

'''
# Sample data (replace this with your actual data)
data = pd.DataFrame({
    'Row': ['Row1', 'Row2', 'Row3', 'Row4', 'Row5'],
    'Control': [22.83, 20.15, 24.71, 21.32, 21.59],
    'Patient_T1': [1.418, 3.232, 0.767, 2.789, 3.268],
    'Patient_T2': [1.561, 3.222, 1.188, 2.125, 3.072]
})
'''

data = pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/log10_abundance_summary_all_groups_1_percent_abundant.txt",delimiter = '\t')

# Extract row names and data for each group
row_name = data.iloc[:, 0]
control = data.iloc[:, 1]
patient_T1 = data.iloc[:, 2]
patient_T2 = data.iloc[:, 3]

'''
# Extract row names and data for each group
row_name = data['Row']
control = data['Control']
patient_T1 = data['Patient_T1']
patient_T2 = data['Patient_T2']

'''

# Define quantile ranges for each group
quantile_ranges = [
    (0, 0.9),  # [0%-90%]
    (0.1, 0.8),  # [10%-80%]
    (0.3, 0.7),  # [30%-70%]
    (0.6, 0.8)   # [60%-80%]
]

# Calculate quantile values for each range and group
control_quantiles = [np.quantile(control, q_range) for q_range in quantile_ranges]
patient_T1_quantiles = [np.quantile(patient_T1, q_range) for q_range in quantile_ranges]
patient_T2_quantiles = [np.quantile(patient_T2, q_range) for q_range in quantile_ranges]

# Set the figure size
plt.rcParams["figure.figsize"] = [10, 13]
plt.rcParams["figure.autolayout"] = True

# Array for horizontal bar's position
ind = np.array(range(len(row_name)))

# Bar's width
width = 0.35

fig, ax = plt.subplots()

# Calculate the cumulative sum of quantile values for each range and group
control_cumsum = np.cumsum(control_quantiles)
patient_T1_cumsum = np.cumsum(patient_T1_quantiles)
patient_T2_cumsum = np.cumsum(patient_T2_quantiles)

# Plot stacked bar plots
for i in range(len(quantile_ranges)):
    ax.barh(ind, control_quantiles[i], width, left=control_cumsum[i] - control_quantiles[i], color=f'yellow', label=f'Control {quantile_ranges[i]}')
    ax.barh(ind, patient_T1_quantiles[i], width, left=patient_T1_cumsum[i] - patient_T1_quantiles[i], color=f'blue', label=f'Patient_T1 {quantile_ranges[i]}')
    ax.barh(ind, patient_T2_quantiles[i], width, left=patient_T2_cumsum[i] - patient_T2_quantiles[i], color=f'red', label=f'Patient_T2 {quantile_ranges[i]}')

# Set Y-axis ticks and ticklabels
ax.set(yticks=ind, yticklabels=row_name, ylim=[2 * width - 1, len(ind)])

# Legend at the upper left corner
ax.legend(loc='upper left', bbox_to_anchor=(1, 1))

# Display the plot
plt.show()

#############################################
#############################################


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

'''
# Sample data (replace this with your actual data)
data = pd.DataFrame({
    'Row': ['Row1', 'Row2', 'Row3', 'Row4', 'Row5'],
    'Control': [22.83, 20.15, 24.71, 21.32, 21.59],
    'Patient_T1': [1.418, 3.232, 0.767, 2.789, 3.268],
    'Patient_T2': [1.561, 3.222, 1.188, 2.125, 3.072]
})
'''
data = pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/log10_abundance_summary_all_groups_1_percent_abundant.txt",delimiter = '\t')

'''
# Extract row names and data for each group
row_name = data['Row']
control = data['Control']
patient_T1 = data['Patient_T1']
patient_T2 = data['Patient_T2']
'''

# Extract row names and data for each group
row_name = data.iloc[:, 0]
control = data.iloc[:, 1]
patient_T1 = data.iloc[:, 2]
patient_T2 = data.iloc[:, 3]


# Define quantile ranges for each group
quantile_ranges = [
    (0, 0.9),  # [0%-90%]
    (0.1, 0.8),  # [10%-80%]
    (0.3, 0.7),  # [30%-70%]
    (0.6, 0.8)   # [60%-80%]
]

# Calculate quantile values for each range and group
control_quantiles = [np.quantile(control, q_range) for q_range in quantile_ranges]
patient_T1_quantiles = [np.quantile(patient_T1, q_range) for q_range in quantile_ranges]
patient_T2_quantiles = [np.quantile(patient_T2, q_range) for q_range in quantile_ranges]

# Set the figure size
plt.rcParams["figure.figsize"] = [10, 13]
plt.rcParams["figure.autolayout"] = True

# Array for horizontal bar's position
ind = np.array(range(len(row_name)))

# Bar's width
width = 0.35

fig, ax = plt.subplots()

# Calculate the cumulative sum of quantile values for each range and group
control_cumsum = np.cumsum(control_quantiles)
patient_T1_cumsum = np.cumsum(patient_T1_quantiles)
patient_T2_cumsum = np.cumsum(patient_T2_quantiles)

# Plot stacked bar plots
for i in range(len(quantile_ranges)):
    ax.barh(ind, control_quantiles[i], width, left=control_cumsum[i] - control_quantiles[i], color=f'yellow', label=f'Control {quantile_ranges[i]}')
    ax.barh(ind, patient_T1_quantiles[i], width, left=patient_T1_cumsum[i] - patient_T1_quantiles[i], color=f'blue', label=f'Patient_T1 {quantile_ranges[i]}')
    ax.barh(ind, patient_T2_quantiles[i], width, left=patient_T2_cumsum[i] - patient_T2_quantiles[i], color=f'red', label=f'Patient_T2 {quantile_ranges[i]}')

# Set Y-axis ticks and ticklabels
ax.set(yticks=ind, yticklabels=row_name, ylim=[2 * width - 1, len(ind)])

# Legend at the upper left corner
ax.legend(loc='upper left', bbox_to_anchor=(1, 1))

# Display the plot
plt.show()



#################



import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Read the data from the file

data = pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/log10_abundance_summary_all_groups_1_percent_abundant.txt",delimiter = '\t')


data.head()

# Extract row names and data for each group
row_name = data.iloc[:, 0]
control = data.iloc[:, 1]
patient_T1 = data.iloc[:, 2]
patient_T2 = data.iloc[:, 3]

# Define quantile ranges for each group
quantile_ranges = [
    (0, 0.9),  # [0%-90%]
    (0.1, 0.8),  # [10%-80%]
    (0.3, 0.7),  # [30%-70%]
    (0.6, 0.8)   # [60%-80%]
]



# Calculate quantile values for each range and group
control_quantiles = [np.quantile(control, q_range) for q_range in quantile_ranges]
patient_T1_quantiles = [np.quantile(patient_T1, q_range) for q_range in quantile_ranges]
patient_T2_quantiles = [np.quantile(patient_T2, q_range) for q_range in quantile_ranges]

# Set the figure size
plt.rcParams["figure.figsize"] = [10, 13]
plt.rcParams["figure.autolayout"] = True

# Array for horizontal bar's position
ind = np.array(range(len(row_name)))

# Bar's width
width = 0.35

fig, ax = plt.subplots()

# Plot stacked bar plots
bottom = np.zeros(len(row_name))
for i in range(len(quantile_ranges)):
    ax.barh(ind, control_quantiles[i] - bottom, width, left=bottom, color=f'yellow', label=f'Control {quantile_ranges[i]}')
    ax.barh(ind, patient_T1_quantiles[i] - bottom, width, left=bottom, color=f'blue', label=f'Patient_T1 {quantile_ranges[i]}')
    ax.barh(ind, patient_T2_quantiles[i] - bottom, width, left=bottom, color=f'red', label=f'Patient_T2 {quantile_ranges[i]}')
    bottom += control_quantiles[i] - bottom

# Set Y-axis ticks and ticklabels
ax.set(yticks=ind, yticklabels=row_name, ylim=[2*width - 1, len(ind)])

# Legend at the upper left corner
ax.legend(loc='upper left', bbox_to_anchor=(1, 1))

# Display the plot
plt.show()





####################




import math
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import pandas as pd


def get_relative_abundance(table_file):
    with open(table_file, 'r') as file:
        lines = file.readlines()
    row_labels = []
    sum_values = []
    data = []
    relative_frequency = []
    high_abundant_labels = []
    for line in lines[1:]:
        parts = line.strip().split('\t')
        data.append([int(x) for x in parts[1:]])
    for i, sublist in enumerate(data):
        sublist_sum = sum(sublist)
        if sublist_sum != 0:
            sum_values.append(np.sum(sublist_sum))
    total_bacteria = sum(sum_values)
    for m, subdata in enumerate(sum_values):
        if ((subdata / total_bacteria) * 100) >=1:
            if math.fabs(math.log10((subdata / total_bacteria)) ) <= 6:
                relative_frequency.append(math.log10((subdata/total_bacteria))) # ((subdata / total_bacteria) * 100)
            #print(math.log10(subdata/total_bacteria))
                high_abundant_labels.append(m)
    sorted_data = sorted(zip(relative_frequency, high_abundant_labels), reverse=False)
    sorted_relative_frequency, sorted_high_abundant_labels = zip(*sorted_data)
    for x, label in enumerate(sorted_high_abundant_labels):
        for line_index, line in enumerate(lines[1:]):
            if line_index == sorted_high_abundant_labels[x]:
                parts = line.strip().split('\t')
                row_labels.append(parts[0])
    return row_labels, sorted_relative_frequency

# row_labels, sorted_relative_frequency = get_relative_abundance(table_file)
##########   NOTE #######################
# NOTE:
# ###########################
# ##########################
# below all of three files are a little bit changed from their original form as I removed the quotation mark from the title of the dictionary.
table_file = '/Users/binishbatool/PycharmProjects/Mirobiome_profiles/paper_Prochazkova/backup/control_mat_genus.txt'
row_labels_controls, sorted_relative_frequency_controls = get_relative_abundance(table_file)
print("controlsss= ######",sorted_relative_frequency_controls, "\n")

table_file = '/Users/binishbatool/PycharmProjects/Mirobiome_profiles/paper_Prochazkova/backup/patient_T1_mat_genus.txt'
row_labels_T1, sorted_relative_frequency_T1 = get_relative_abundance(table_file)
print('T1 @@@@@@@@@@@@ ',sorted_relative_frequency_T1, "\n")

table_file = '/Users/binishbatool/PycharmProjects/Mirobiome_profiles/paper_Prochazkova/backup/patient_T2_mat_genus.txt'
row_labels_T2, sorted_relative_frequency_T2 = get_relative_abundance(table_file)

print('T2 ##############%%%%5',sorted_relative_frequency_T2,'\n')

# Create a dictionary to store frequencies based on labels
frequency_dict = {}
for label, freq in zip(row_labels_controls, sorted_relative_frequency_controls):
    frequency_dict[label] = [freq]
# Update the dictionary with frequencies from the second table
for label, freq in zip(row_labels_T1, sorted_relative_frequency_T1):
    if label in frequency_dict:
        frequency_dict[label].append(freq)
    else:
        frequency_dict[label] = [0, freq]
# Update the dictionary with frequencies from the third table
for label, freq in zip(row_labels_T2, sorted_relative_frequency_T2):
    if label in frequency_dict:
        frequency_dict[label].append(freq)
    else:
        frequency_dict[label] = [0, 0, freq]

# Create the combined table
table_data = []
headers = {'Genus': ['Controls', 'Patient_T1', 'Patient_T2']}
frequency_dict = {**headers, **frequency_dict}
print(frequency_dict)

# Determine the maximum length among the arrays
max_length = max(len(v) for v in frequency_dict.values())

# Fill arrays with different lengths using NaN
frequency_dict = {k: v + [0] * (max_length - len(v)) for k, v in frequency_dict.items()}

# Create a DataFrame from the example data
df = pd.DataFrame(frequency_dict)
print(df)

df.set_index('Genus', inplace=True)  # Set 'Category' column as the index

# Transpose the dataframe to have rows as columns
df = df.T
print(df)
df.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/log10_scale_abundance_summary_all_groups_1_percent_abundant.txt', sep='\t', index=True)

# Define custom colors for each column
colors = ['red', 'green', 'orange', 'blue']  # Add more colors if needed
# colors = sns.color_palette("tab20", 20)
# Increase the canvas size
# plt.figure(figsize=(13, 9))  # Adjust the width and height as needed

# Plot the stacked bar chart with custom colors
df.plot(kind='bar', stacked=True, color=colors, figsize=(16, 9))  # here figsize is inches (x-axis, y-axis)

# Increase the canvas size
# plt.figure(figsize=(13, 9))  # Adjust the width and height as needed

# Customize the plot
plt.xlabel('Genus', fontsize=20)
# plt.ylabel('Y-axis Label')
# plt.title('Stacked Bar Plot')


plt.xticks(rotation=60, fontsize=9)
#plt.ylabel('Relative (%) Abundance', fontsize=20)
plt.ylabel('Log10 scale of Relative abundance')
plt.subplots_adjust(bottom=0.2)
#plt.title('Relative (%) Abundance of Genus', fontsize=30)
plt.title('Relative Abundance of Genus',fontsize=30)

# Add legends based on column names
plt.legend(labels=df.columns, prop={'size': 13})
# plt.legend(handles, row_labels, loc='upper left', ncol=3, prop = {'size' : 13})
# Show the plot
plt.show()
plt.savefig('/Users/binishbatool/PycharmProjects/Mirobiome_profiles/paper_Prochazkova/backup/stack_bar_plot_log10_one_percent_relative_abundace.pdf')



######## plotting of stacks of log10 relative abundance ################


import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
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

'''
control = np.quantile((data.iloc[:,1]),[0,0.25,0.5,0.75,1])
patient_T1 = np.quantile((data.iloc[:,2]),[0,0.25,0.5,0.75,1])
patient_T2 = np.quantile((data.iloc[:,3]),[0,0.25,0.5,0.75,1])

'''

# Set the figure size
plt.rcParams["figure.figsize"] = [7, 8]
plt.rcParams["figure.autolayout"] = True
#print (np.array(range(len(control))))
# Array for horizontal bar's position
ind = np.array(range(len(row_name)))
print(ind)
#ind = np.array([0, 1, 2, 3, 4, 5])
# Bar's width
width = 0.2
fig, ax = plt.subplots()
# Horizontal bar plot
ax.barh(ind- width, control, width ,color='orange', label='Control')
ax.barh(ind, patient_T1, width, color='blue', label='Patient_T1')
ax.barh(ind + width, patient_T2, width, color='red', label='Patient_T2')
# Set Y-axis ticks and ticklabels
ax.set(yticks=ind, yticklabels=row_name, ylim=[2*width - 1, len(ind)], xlim=(-3.2,1), xlabel = 'Abundance (log 10-scale)')
# Legend at the upper right corner
ax.legend(loc='upper left')
# Display the plot
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Abundance_log10_Scale_contol_patient_T1_patient_T2.pdf")



#################


import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Sample data
data = pd.DataFrame({
    'Category': ['A', 'B', 'C', 'D', 'E'],
    'Control': [0.5, 0.8, 1.2, 1.5, 1.8],
    'Patient_T1': [0.3, 1.0, 1.3, 1.6, 2.0],
    'Patient_T2': [0.4, 0.9, 1.4, 1.7, 2.2]
})

# Set the figure size
plt.rcParams["figure.figsize"] = [7, 8]
plt.rcParams["figure.autolayout"] = True

# Extract data and categories
categories = data['Category']
control = data['Control']
patient_T1 = data['Patient_T1']
patient_T2 = data['Patient_T2']

# Create positions for the bars
positions = np.arange(len(categories))
width = 0.2  # Width of the bars

# Create the grouped box plot
fig, ax = plt.subplots()
ax.boxplot([control, patient_T1, patient_T2], positions=positions, widths=width,
           notch=True, vert=False, labels=categories)

# Set X-axis label and title
ax.set_xlabel('Abundance (log 10-scale)')
ax.set_title('Abundance Comparison')

# Display the plot
plt.show()


import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Sample data
data = pd.DataFrame({
    'Category': ['A', 'B', 'C'],
    'Control': [0.5, 0.8, 1.2],
    'Patient_T1': [0.3, 1.0, 1.3],
    'Patient_T2': [0.4, 0.9, 1.4]
})

# Set the figure size
plt.rcParams["figure.figsize"] = [7, 8]
plt.rcParams["figure.autolayout"] = True

# Extract data and categories
categories = data['Category']
control = data['Control']
patient_T1 = data['Patient_T1']
patient_T2 = data['Patient_T2']

# Create positions for the boxes
positions = np.arange(len(categories))
width = 0.2  # Width of the boxes

# Create the grouped box plot
fig, ax = plt.subplots()
ax.boxplot([control, patient_T1, patient_T2], positions=positions, widths=width,
           vert=True, labels=categories, patch_artist=True)

# Set Y-axis label and title
ax.set_ylabel('Abundance (log 10-scale)')
ax.set_title('Abundance Comparison')

# Display the plot
plt.show()


###########

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Sample data
datad = pd.DataFrame({
    'Category': ['A', 'B', 'C', 'D', 'E'],
    'Control': [0.5, 0.8, 1.2, 1.5, 1.8],
    'Patient_T1': [0.3, 1.0, 1.3, 1.6, 2.0],
    'Patient_T2': [0.4, 0.9, 1.4, 1.7, 2.2]
})


# Sample data
data = pd.DataFrame({
    'Category': ['A', 'B', 'C'],
    'Control': [0.5, 0.8, 1.2],
    'Patient_T1': [0.3, 1.0, 1.3],
    'Patient_T2': [0.4, 0.9, 1.4]
})

data = pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/log10_abundance_summary_all_groups_1_percent_abundant.txt",delimiter = '\t')

#print(data.iloc[:,0])
#row_name_as_y_ticks = data.iloc[:,0]
categories = data.iloc[:,0]
#rint(len(row_name))
#data_pd = data.iloc[:,1:]
#data_pd = np.quantile((data.iloc[:,1]),[0,0.25,0.5,0.75,1])
#print(data_pd)
control = ((data.iloc[:,1]))
patient_T1 = ((data.iloc[:,2]))
patient_T2 = ((data.iloc[:,3]))

# Set the figure size
plt.rcParams["figure.figsize"] = [7, 8]
plt.rcParams["figure.autolayout"] = True

# Extract data and categories
#categories = data['Category']
#control = data['Control']
#patient_T1 = data['Patient_T1']
#patient_T2 = data['Patient_T2']

# Create positions for the boxes
positions = np.arange(len(categories))
width = 0.2  # Width of the boxes

# Create the grouped box plot
fig, ax = plt.subplots()
ax.boxplot([control, patient_T1, patient_T2], positions=positions, widths=width,
           vert=False, labels=categories, patch_artist=True)

# Set X-axis label and title
ax.set_xlabel('Abundance (log 10-scale)')
ax.set_title('Abundance Comparison')

# Display the plot
plt.show()

#############


import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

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

data_groups = [data_group1, data_group2, data_group3]
group_names = ['Group 1', 'Group 2', 'Group 3']

# Set the figure size
plt.rcParams["figure.figsize"] = [10, 6]
plt.rcParams["figure.autolayout"] = True

# Create a list of feature names
features = data_group1.columns

# Iterate through each feature and create grouped box plots
for feature in features:
    fig, ax = plt.subplots()
    data = [group[feature] for group in data_groups]

    # Create positions for the boxes
    positions = np.arange(len(data))
    width = 0.2  # Width of the boxes

    # Create the grouped box plot
    ax.boxplot(data, positions=positions, widths=width,
               vert=False, labels=group_names, patch_artist=True)

    # Set X-axis label and title
    ax.set_xlabel('Feature Value')
    ax.set_title(f'Grouped Box Plot for {feature}')

    # Display the plot
    plt.show()


for i, feat in enumerate(features):
    fig, ax = plt.subplots()
    data = [group[feature] for group in data_groups]

    # Create positions for the boxes
    positions = np.arange(len(data))
    width = 0.2  # Width of the boxes

    # Create the grouped box plot
    ax.boxplot(np.array(data), positions=positions, widths=width,
               vert=False, labels=group_names, patch_artist=True)

    # Set X-axis label and title
    ax.set_xlabel('Feature Value')
    ax.set_title(f'Grouped Box Plot for {feature}')

    # Display the plot
    plt.show()




####################### FAZOL ###############



import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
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

data_groups = [data_group1, data_group2, data_group3]
group_names = ['Group 1', 'Group 2', 'Group 3']

# Set the figure size
plt.rcParams["figure.figsize"] = [10, 6]
plt.rcParams["figure.autolayout"] = True

# Create a list of feature names
features = data_group1.columns

# Create positions for the boxes
positions = np.arange(len(data_groups))
width = 0.2  # Width of the boxes

# Create a subplots grid for each feature
fig, axes = plt.subplots(nrows=len(features), ncols=1, figsize=(10, 6 * len(features)))

# Iterate through each feature and create grouped box plots
for idx, feature in enumerate(features):
    data = [group[feature] for group in data_groups]
    ax = axes[idx]

    # Create the grouped box plot
    ax.boxplot(data, positions=positions, widths=width,
               vert=False, labels=group_names, patch_artist=True)

    # Set Y-axis label and title for each subplot
    ax.set_ylabel(feature)
    ax.set_title(f'Grouped Box Plot for {feature}')

# Display the plot
plt.tight_layout()
plt.show()



################## Works vertiacally ###########
import numpy as np
import matplotlib.ticker as ticker
import pandas as pd
import matplotlib.pyplot as plt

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
rio = pd.DataFrame({
    'Men': [8.38, 8.37, 8.29, 8.25, 8.17, 8.10, 8.06, 8.05],
    'Women': [7.17, 7.15, 7.08, 6.95, 6.81, 6.79, 6.74, 6.69]
})

'''
data = pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/log10_abundance_summary_all_groups_1_percent_abundant.txt",delimiter = '\t')

#print(data.iloc[:,0])
#row_name_as_y_ticks = data.iloc[:,0]
categories = data.iloc[:,0]
#rint(len(row_name))
#data_pd = data.iloc[:,1:]
#data_pd = np.quantile((data.iloc[:,1]),[0,0.25,0.5,0.75,1])
#print(data_pd)
control = ((data.iloc[:,1]))
patient_T1 = ((data.iloc[:,2]))
patient_T2 = ((data.iloc[:,3]))

datasets = [control,patient_T1,patient_T2]
'''


colours = ['blue', 'red', 'yellow']

datasets = [athens, beijing, london, rio]
#datasets = [control,patient_T1,patient_T2]
# Set x-positions for boxes
x_pos_range = np.arange(len(datasets)) / (len(datasets) - 1)
x_pos = (x_pos_range * 0.5) + 0.75
# Plot
for i, data in enumerate(datasets):
    bp = plt.boxplot(
        np.array(data), sym='', whis=[0, 100], widths=0.6 / len(datasets),
        labels=list(datasets[0]),
        positions=[x_pos[i] + j * 1 for j in range(len(data.T))], vert=False, patch_artist=True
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
plt.gca().tick_params(axis='x', which='minor', length=4)
plt.gca().tick_params(axis='x', which='major', length=0)
# Change the limits of the x-axis
plt.ylim([0.5, len(list(datasets[0])) + 0.5])

plt.show()


##################### It does not work ###########



import numpy as np
import matplotlib.ticker as ticker
import pandas as pd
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
rio = pd.DataFrame({
    'Men': [8.38, 8.37, 8.29, 8.25, 8.17, 8.10, 8.06, 8.05],
    'Women': [7.17, 7.15, 7.08, 6.95, 6.81, 6.79, 6.74, 6.69]
})
'''

data = pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/log10_abundance_summary_all_groups_1_percent_abundant.txt",delimiter = '\t')

#print(data.iloc[:,0])
#row_name_as_y_ticks = data.iloc[:,0]
categories = data.iloc[:,0]
#rint(len(row_name))
#data_pd = data.iloc[:,1:]
#data_pd = np.quantile((data.iloc[:,1]),[0,0.25,0.5,0.75,1])
#print(data_pd)
control = ((data.iloc[:,1]))
patient_T1 = ((data.iloc[:,2]))
patient_T2 = ((data.iloc[:,3]))

datasets = [control,patient_T1,patient_T2]

colours = ['blue', 'red', 'yellow']

#datasets = [athens, beijing, london, rio]
#datasets = [control,patient_T1,patient_T2]
# Set x-positions for boxes
x_pos_range = np.arange(len(datasets)) / (len(datasets) - 1)
x_pos = (x_pos_range * 0.5) + 0.75
# Plot
for i, data in enumerate(datasets):
    bp = plt.boxplot(
        np.array(data), sym='', whis=[0, 100], widths=0.6 / len(datasets),
        labels=categories,
        positions=[x_pos[i] + j * 1 for j in range(len(data.T))], vert=False, patch_artist=True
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
plt.gca().tick_params(axis='x', which='minor', length=4)
plt.gca().tick_params(axis='x', which='major', length=0)
# Change the limits of the x-axis
plt.ylim([0.5, len(list(datasets[0])) + 0.5])

plt.show()


############### it creates as subplots ##############


import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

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

data_groups = [data_group1, data_group2, data_group3]
group_names = ['Group 1', 'Group 2', 'Group 3']

# Set the figure size
plt.rcParams["figure.figsize"] = [10, 6]
plt.rcParams["figure.autolayout"] = True

# Create a list of feature names
features = data_group1.columns

# Create positions for the boxes
positions = np.arange(len(group_names))
width = 0.2  # Width of the boxes

# Create a subplots grid for each feature
fig, axes = plt.subplots(nrows=len(features), ncols=1, figsize=(10, 6 * len(features)))

# Iterate through each feature and create grouped box plots
for idx, feature in enumerate(features):
    data = [group[feature] for group in data_groups]
    ax = axes[idx]

    # Create the grouped box plot
    bp = ax.boxplot(data, positions=positions, widths=width,
                    vert=False, labels=group_names, patch_artist=True)

    # Customize box colors for each group
    colors = ['lightblue', 'lightgreen', 'lightpink']
    for box, color in zip(bp['boxes'], colors):
        box.set(facecolor=color)

    # Set Y-axis label and title for each subplot
    ax.set_ylabel(feature)
    ax.set_title(f'Grouped Box Plot for {feature}')

# Display the plot
plt.tight_layout()
plt.show()



###################################






import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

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

data_groups = [data_group1, data_group2, data_group3]
group_names = ['Group 1', 'Group 2', 'Group 3']

# Set the figure size
plt.rcParams["figure.figsize"] = [10, 6]
plt.rcParams["figure.autolayout"] = True

# Create a list of feature names
features = data_group1.columns

x_pos_range = np.arange(len(datasets)) / (len(datasets) - 1)
x_pos = (x_pos_range * 0.5) + 0.75

# Create positions for the boxes
#positions = np.arange(len(group_names))
width = 0.1  # Width of the boxes

# Create a subplots grid for each feature
#fig, axes = plt.subplots(nrows=len(features), ncols=1, figsize=(10, 6 * len(features)))

# Iterate through each feature and create grouped box plots
for idx, feature in enumerate(features):
    data = [group[feature] for group in data_groups]
    ax = axes[idx]

    # Create the grouped box plot
    bp = ax.boxplot(data, positions=[x_pos[i] + j * 1 for j in range(len(feature.T))], vert=False, patch_artist=True, widths=width,
                     labels=group_names)

    # Customize box colors for each group
    colors = ['lightblue', 'lightgreen', 'lightpink']
    for box, color in zip(bp['boxes'], colors):
        box.set(facecolor=color)

    # Set Y-axis label and title for each subplot
    ax.set_ylabel(feature)
    ax.set_title(f'Grouped Box Plot for {feature}')

# Display the plot
plt.tight_layout()
plt.show()



datasets = [athens, beijing, london, rio]
#datasets = [control,patient_T1,patient_T2]
# Set x-positions for boxes
x_pos_range = np.arange(len(datasets)) / (len(datasets) - 1)
x_pos = (x_pos_range * 0.5) + 0.75
# Plot
for i, data in enumerate(datasets):
    bp = plt.boxplot(
        np.array(data), sym='', whis=[0, 100], widths=0.6 / len(datasets),
        labels=list(datasets[0]),
        positions=[x_pos[i] + j * 1 for j in range(len(data.T))], vert=False, patch_artist=True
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
plt.gca().tick_params(axis='x', which='minor', length=4)
plt.gca().tick_params(axis='x', which='major', length=0)
# Change the limits of the x-axis
plt.ylim([0.5, len(list(datasets[0])) + 0.5])

plt.show()



import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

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

data_groups = [data_group1, data_group2, data_group3]
group_names = ['Group 1', 'Group 2', 'Group 3']

# Set the figure size
plt.rcParams["figure.figsize"] = [12, 8]
plt.rcParams["figure.autolayout"] = True

# Create a list of feature names
features = data_group1.columns

# Create positions for the groups
positions = np.arange(len(group_names)) * 3

# Initialize the maximum x-axis limit
x_limit = 0

# Create the main plot
fig, ax = plt.subplots()

# Iterate through each feature and add grouped box plots
for idx, feature in enumerate(features):
    data = [group[feature] for group in data_groups]

    # Calculate maximum value in the data for x-axis limit optimization
    max_data_value = max([item for sublist in data for item in sublist])
    x_limit = max(x_limit, max_data_value)

    # Create the grouped box plot
    bp = ax.boxplot(data, positions=positions + idx, widths=0.6,
                    vert=False, labels=group_names, patch_artist=True)

    # Customize box colors for each group
    colors = ['lightblue', 'lightgreen', 'lightpink']
    for box, color in zip(bp['boxes'], colors):
        box.set(facecolor=color)

# Set X-axis limit
plt.xlim(-1, len(features) * len(group_names))

# Set Y-axis label and title for the plot
ax.set_ylabel('Values')
ax.set_title('Grouped Box Plots for Different Features')

# Set X-axis tick positions and labels
x_ticks = [pos + len(features) / 2 for pos in positions]
ax.set_xticks(x_ticks)
ax.set_xticklabels(features)

# Display the plot
plt.tight_layout()
plt.show()



import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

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

data_groups = [data_group1, data_group2, data_group3]
group_names = ['Group 1', 'Group 2', 'Group 3']

# Set the figure size
plt.rcParams["figure.figsize"] = [12, 8]
plt.rcParams["figure.autolayout"] = True

# Create a list of feature names
features = data_group1.columns

# Create positions for the features
positions = np.arange(len(features))

# Initialize the maximum y-axis limit
y_limit = len(features)

# Create the main plot
fig, ax = plt.subplots()

x_pos_range = np.arange(len(data_groups)) / (len(data_groups) - 1)
x_pos = (x_pos_range * 0.5) + 0.75
'''
# Plot
for i, data in enumerate(datasets):
    bp = plt.boxplot(
        np.array(data), sym='', whis=[0, 100], widths=0.6 / len(data_groups),
        labels=list(datasets[0]),
        positions=[x_pos[i] + j * 1 for j in range(len(data.T))], vert=False, patch_artist=True
    )
'''

total_width = 0.8  # Total width for each feature
group_width = total_width / len(data_groups)  # Width for each group within a feature


# Iterate through each feature and add grouped box plots
for idx, feature in enumerate(features):
    data = [group[feature] for group in data_groups]
    positionss= [pos + idx * group_width for pos in positions]
    print (positionss)
    # Calculate maximum value in the data for y-axis limit optimization
    #max_data_value = max([item for sublist in data for item in sublist])
    #y_limit = max(y_limit, max_data_value)

    # Create the grouped box plot
    bp = ax.boxplot(np.array(data), positions=[pos + idx * group_width for pos in positions], widths=group_width,
                    vert=False, labels=group_names, patch_artist=True)

    # Customize box colors for each group
    colors = ['lightblue', 'lightgreen', 'lightpink']
    for box, color in zip(bp['boxes'], colors):
        box.set(facecolor=color)

# Set Y-axis limit
plt.ylim(-1, len(features) * len(data_groups))

# Set X-axis label and title for the plot
ax.set_xlabel('Values')
ax.set_title('Grouped Box Plots for Different Features')

# Set Y-axis tick positions and labels
y_ticks = [pos + len(features) / 2 for pos in positions]
ax.set_yticks(y_ticks)
ax.set_yticklabels(features)

# Display the plot
plt.tight_layout()
plt.show()





import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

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

data_groups = [data_group1, data_group2, data_group3]
group_names = ['Group 1', 'Group 2', 'Group 3']

# Set the figure size
plt.rcParams["figure.figsize"] = [12, 8]
plt.rcParams["figure.autolayout"] = True

# Create a list of feature names
features = data_group1.columns

# Create positions for the groups
positions = np.arange(len(features))

# Create the main plot
fig, ax = plt.subplots()


# Set x-positions for boxes
x_pos_range = np.arange(len(data_groups)) / (len(data_groups) - 1)
x_pos = (x_pos_range * 0.5) + 0.75


# Iterate through each feature and add grouped box plots
for idx, feature in enumerate(features):
    data = [group[feature] for group in data_groups]
    #posi = positions + idx * len(features)
    posi = [x_pos[idx] + j * 1 for j in range(len(features))]
    print (len(posi))
    # Create the grouped box plot
    bp = ax.boxplot(data, positions=positions + idx * len(features), widths=0.6,
                    vert=True, labels=group_names, patch_artist=True)

    # Customize box colors for each group
    colors = ['lightblue', 'lightgreen', 'lightpink']
    for box, color in zip(bp['boxes'], colors):
        box.set(facecolor=color)

# Set Y-axis limit
plt.xlim(-1, len(features) * len(data_groups))

# Set X-axis label and title for the plot
ax.set_ylabel('Values')
ax.set_title('Grouped Box Plots for Different Features')

# Set X-axis tick positions and labels
x_ticks = [pos + len(features) / 2 for pos in positions]
ax.set_xticks(x_ticks)
ax.set_xticklabels(features)

# Display the plot
plt.tight_layout()
plt.show()





import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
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

# Set the figure size
plt.rcParams["figure.figsize"] = [7, 8]
plt.rcParams["figure.autolayout"] = True
#print (np.array(range(len(control))))
# Array for horizontal bar's position
ind = np.array(range(len(row_name)))
print(ind)
#ind = np.array([0, 1, 2, 3, 4, 5])
# Bar's width
width = 0.3
fig, ax = plt.subplots()
# Horizontal bar plot
ax.boxplot(ind- width, control, width, vert=False)
ax.boxplot(ind, patient_T1, width, vert=False)
ax.boxplot(ind + width, patient_T2, width, vert=False)
# Set Y-axis ticks and ticklabels
ax.set(yticks=ind, yticklabels=row_name, ylim=[2*width - 1, len(ind)], xlim=(-3.2,1), xlabel = 'Abundance (log 10-scale)')
# Legend at the upper right corner
ax.legend(loc='upper left')
# Display the plot
plt.show()