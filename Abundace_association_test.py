
import pandas as pd
import numpy as np
# Read the data from the file
data = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/patient_T1_file_to_covert_into_log10_Scale_with_row_names.txt', sep='\s+', header=None)
len(data)
# Add the label as column headers
labels = ["subject"] * len(data.columns)
data.columns = labels + data.columns.astype(str)
# Write the updated data to a new file
data.to_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/random_column_names_patient_T1_file_to_covert_into_log10_Scale_with_row_names.txt", sep="\t", index=False)

data = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/random_column_names_patient_T1_file_to_covert_into_log10_Scale_with_row_names.txt', sep='\s+', index_col=0)
# Calculate the total count for each person
total_counts = data.sum(axis=1)
# Calculate the relative abundance for each genus in each person
relative_abundance = data.div(total_counts, axis=0)
epsilon = 1e-10
log_of_relative_abundance = np.log10(relative_abundance + epsilon).T
#log_of_relative_abundance = (np.log10(relative_abundance)).T
# Print the resulting relative abundance DataFrame
print(relative_abundance, "\n")
print(log_of_relative_abundance)
relative_abundance_per_sub = relative_abundance.T
relative_abundance_per_sub.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_patient_T1.txt',sep="\t", index=False)

log_of_relative_abundance.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/log10_scaled_relative_abundance_patient_T1.txt',sep="\t", index=False)


import pandas as pd
import numpy as np
# Read the data from the file
data = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/control_file_to_covert_into_log10_Scale_with_row_names.txt', sep='\s+', header= None)
len(data)
# Add the label as column headers
labels = ["subject"] * len(data.columns)
data.columns = labels + data.columns.astype(str)
# Write the updated data to a new file
data.to_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/random_column_names_control_file_to_covert_into_log10_Scale_with_row_names.txt", sep="\t", index=False)

data = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/random_column_names_control_file_to_covert_into_log10_Scale_with_row_names.txt', sep='\s+', index_col=0)
#data_df = pd.DataFrame(data)
#print (data.head())
total_counts = data.sum(axis=1)
# Calculate the relative abundance for each genus in each person
relative_abundance = data.div(total_counts, axis=0)
relative_abundance_per_sub = relative_abundance.T
epsilon = 1e-10
log_of_relative_abundance = np.log10(relative_abundance + epsilon).T
#log_of_relative_abundance = (np.log10(relative_abundance)).T
# Print the resulting relative abundance DataFrame
#print(relative_abundance, "\n")
#print (log_of_relative_abundance)
relative_abundance_per_sub.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_control.txt',sep="\t", index=False)
log_of_relative_abundance.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/log10_scaled_relative_abundance_control.txt',sep="\t", index=False)



import pandas as pd
import numpy as np
import re
# Read the data from the file
data = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/patient_T2_file_to_covert_into_log10_Scale_with_row_names.txt', header=None, sep='\s+')
# Add the label as column headers
len(data)
labels = ["subject"] * len(data.columns)
data.columns = labels + data.columns.astype(str)
# Write the updated data to a new file
data.to_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/random_column_names_patient_T2_file_to_covert_into_log10_Scale_with_row_names.txt", sep="\t", index=False)

data = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/random_column_names_patient_T2_file_to_covert_into_log10_Scale_with_row_names.txt', sep='\s+', index_col=0)
# Calculate the total count for each person
total_counts = data.sum(axis=1)
# Calculate the relative abundance for each genus in each person
relative_abundance = data.div(total_counts, axis=0)
relative_abundance_per_sub = relative_abundance.T
epsilon = 1e-10
log_of_relative_abundance = np.log10(relative_abundance + epsilon).T
#log_of_relative_abundance = (np.log10(relative_abundance)).T
# Print the resulting relative abundance DataFrame
#print(relative_abundance, "\n")
#print (log_of_relative_abundance.type())
#type(log_of_relative_abundance)
# Filter out columns that do not contain 'subject'
#filtered_columns = [col for col in log_of_relative_abundance.columns if 'subject*' not in col]
#filtered_data = log_of_relative_abundance[log_of_relative_abundance.columns[~log_of_relative_abundance.columns.str.contains(r'subject\d+')]]
# Select only the filtered columns
#filtered_data = log_of_relative_abundance[filtered_columns]

# Print the resulting DataFrame
#print(filtered_data)
relative_abundance_per_sub.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_patient_T2.txt',sep="\t", index=False)

log_of_relative_abundance.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/log10_scaled_relative_abundance_patient_T2.txt',sep="\t", index=False)


############### should not used for box plot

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
    values_nonzero= []
    data = []
    relative_frequency = []
    high_abundant_labels = []
    count = 1
    for line in lines[1:]:
        parts = line.strip().split('\t')
        data.append([int(x) for x in parts[1:]])
    #high_abundant_labels.append(lines[0])
    #print ("line for the labels are ", lines[0], "partsss", partss)
    for i, sublist in enumerate(data):
        print (sublist)
        sublist_sum = sum(sublist)
        #print ("sublist_sum",sublist_sum)
        if sublist_sum != 0:
            sum_values.append(np.sum(sublist_sum))
            values_nonzero.append(sublist_sum)
            #print("sum_value ########", sum_values)
    total_bacteria = sum(sum_values)
    for m, subdata in enumerate(values_nonzero):
    #for m, subdata in enumerate(sum_values):
        divide_fun = (subdata/total_bacteria)
        #print ("v@@@@@@@@@@@@  m", m , "subdata", subdata, "total bacteria", total_bacteria,  "divide" , (subdata/total_bacteria)*100, "divide without hundard", (subdata/total_bacteria) )
        if (divide_fun) >0:
            valusss = divide_fun
            #print ("valuessssss", valusss, "it log transformation ", math.log10(valusss), "m ==== ", m)
            #if math.fabs(math.log10(valusss)) <= 6:
            #relative_frequency.append(math.log10((subdata/total_bacteria))) # ((subdata / total_bacteria) * 100)
            relative_frequency.append(math.log10(valusss))
            high_abundant_labels.append(m)
    #print(len(relative_frequency), "labels ", len(high_abundant_labels))
    sorted_data = sorted(zip(relative_frequency, high_abundant_labels), reverse=False)
    sorted_relative_frequency, sorted_high_abundant_labels = zip(*sorted_data)

    if lines:
        parts = lines[0].strip().split('\t')
        for i, ind in enumerate(parts):
            #print("parts  = ", parts, " parts zero ", parts[i])
            row_labels.append(parts[i])
    return row_labels, sorted_relative_frequency
'''
    for x, label in enumerate(sorted_high_abundant_labels):
        for line_index, line in enumerate(lines[0:]):
            if line_index == sorted_high_abundant_labels[x]:
                if count == 1:
                    #parts = line.strip().split('\t')
                    
                    parts = lines[0].strip().split('\t')
                    print ( "parts  = ",parts, " parts zero ", parts[0])
                    row_labels.append(parts)
                    count = count + 1
'''


# row_labels, sorted_relative_frequency = get_relative_abundance(table_file)
##########   NOTE #######################
# NOTE:
# ###########################
# ##########################

#table_file = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T1.txt'
table_file = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/patient_T1_file_to_covert_into_log10_Scale_with_row_names.txt'
row_labels_T1, sorted_relative_frequency_T1 = get_relative_abundance(table_file)
print('T1 @@@@@@@@@@@@ ',sorted_relative_frequency_T1, "\n", len(sorted_relative_frequency_T1), " labesl" , len(row_labels_T1), row_labels_T1)





# below all of three files are a little bit changed from their original form as I removed the quotation mark from the title of the dictionary.
#table_file = '/Users/binishbatool/PycharmProjects/Mirobiome_profiles/paper_Prochazkova/backup/control_mat_genus.txt'
controls = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',delimiter = '\s+')
print (controls)
file_to_read_controls = controls.T
#print(file_to_read_controls)

file_to_read_controls.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/testing_control_log_scale_file_percent_abundant.txt', sep='\t', index=True)

#patient_t1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T1.txt',delimiter ='\s+')
#patient_t2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T2.txt',delimiter ='\s+')
#table_file= '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt'
file_of_controls= pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/testing_control_log_scale_file_percent_abundant.txt',delimiter = '\s+')
sorted_relative_frequency_controls = get_relative_abundance(file_of_controls)

row_labels_controls, sorted_relative_frequency_controls = get_relative_abundance(table_file)
print("controlsss= ######",sorted_relative_frequency_controls, "length of controls", len(sorted_relative_frequency_controls) ,"\n")

print("controlsss= ######",sorted_relative_frequency_controls, "length of controls", len(sorted_relative_frequency_controls) ,"\n", "labels are in control", row_labels_controls)

#table_file = '/Users/binishbatool/PycharmProjects/Mirobiome_profiles/paper_Prochazkova/backup/patient_T1_mat_genus.txt'
table_file = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T1.txt'
row_labels_T1, sorted_relative_frequency_T1 = get_relative_abundance(table_file)
print('T1 @@@@@@@@@@@@ ',sorted_relative_frequency_T1, "\n", len(sorted_relative_frequency_T1), " labesl" , len(row_labels_T1), row_labels_T1)

#table_file = '/Users/binishbatool/PycharmProjects/Mirobiome_profiles/paper_Prochazkova/backup/patient_T2_mat_genus.txt'
table_file = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T2.txt'
row_labels_T2, sorted_relative_frequency_T2 = get_relative_abundance(table_file)

print('T2 ##############%%%%5',sorted_relative_frequency_T2,'\n', " labels" , row_labels_T2, "labels frequency " ,len(sorted_relative_frequency_T2), "len labels", len(row_labels_T2))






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

print (frequency_dict)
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
#df = df.T
print(df)
df.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/complete_cohor_log10_scale_abundance_summary_all_groups_1_percent_abundant.txt', sep='\t', index=True)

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
#plt.savefig('/Users/binishbatool/PycharmProjects/Mirobiome_profiles/paper_Prochazkova/backup/stack_bar_plot_log10_one_percent_relative_abundace.pdf')

