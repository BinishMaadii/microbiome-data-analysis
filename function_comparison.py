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
        if ((subdata / total_bacteria) * 100) >= 1:
            relative_frequency.append((subdata / total_bacteria) * 100)
            high_abundant_labels.append(m)
    sorted_data = sorted(zip(relative_frequency, high_abundant_labels), reverse=False)
    sorted_relative_frequency, sorted_high_abundant_labels = zip(*sorted_data)
    for x, label in enumerate(sorted_high_abundant_labels):
        for line_index, line in enumerate(lines[1:]):
            if line_index == sorted_high_abundant_labels[x]:
                parts = line.strip().split('\t')
                row_labels.append(parts[0])
    return row_labels, sorted_relative_frequency

#table_file = '/Users/binishbatool/PycharmProjects/Mirobiome_profiles/paper_Prochazkova/controls/mat_genus.txt'
#row_labels, sorted_relative_frequency = get_relative_abundance(table_file)
                ##########   NOTE #######################
 # NOTE:
# ###########################
# ##########################
# below all of three files are a little bit changed from their original form as I removed the quotation mark from the title of the dictionary.

table_file = '/Users/binishbatool/PycharmProjects/Mirobiome_profiles/paper_Prochazkova/backup/control_mat_genus.txt'
row_labels_controls, sorted_relative_frequency_controls = get_relative_abundance(table_file)

print(sorted_relative_frequency_controls)

table_file = '/Users/binishbatool/PycharmProjects/Mirobiome_profiles/paper_Prochazkova/backup/patient_T1_mat_genus.txt'
row_labels_T1, sorted_relative_frequency_T1 = get_relative_abundance(table_file)

table_file = '/Users/binishbatool/PycharmProjects/Mirobiome_profiles/paper_Prochazkova/backup/patient_T2_mat_genus.txt'
row_labels_T2, sorted_relative_frequency_T2 = get_relative_abundance(table_file)


print (type(sorted_relative_frequency_controls))
'''
########## to save all these percentage count tables to local disk ######## this did not work

from tabulate import tabulate
# Generate the table
#combined_table = tabulate(table_data, headers=headers, tablefmt='grid')

combined_table = tabulate(sorted_relative_frequency_controls, headers=row_labels_controls,tablefmt="plain")
print (combined_table)
txt_file = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_percentage_prevelance_controls.csv'
with open(txt_file, 'w') as file:
    file.write(combined_table)
'''
#print (row_labels_T1)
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

'''
import json
with open('/Users/binishbatool/PycharmProjects/Mirobiome_profiles/paper_Prochazkova/dictionary_frequency_convert.txt', 'w') as convert_file:
	convert_file.write(json.dumps(frequency_dict))
	
# reading the data from the file
with open('dictionary.txt') as f:
    data = f.read()
  
print("Data type before reconstruction : ", type(data))
      
# reconstructing the data as a dictionary
js = json.loads(data)
  
print("Data type after reconstruction : ", type(js))
print(js)
	
	
	
'''

df.set_index('Genus', inplace=True)  # Set 'Category' column as the index

# Transpose the dataframe to have rows as columns
df = df.T
print(df)

df.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/prevelance_summary.csv', sep='\t', index=True)

# Define custom colors for each column
colors = ['red', 'green', 'orange', 'blue']  # Add more colors if needed
#colors = sns.color_palette("tab20", 20)

# Increase the canvas size
#plt.figure(figsize=(13, 9))  # Adjust the width and height as needed

# Plot the stacked bar chart with custom colors
df.plot(kind='bar', stacked=True, color=colors, figsize=(16,9)) # here figsize is inches (x-axis, y-axis)

# Increase the canvas size
#plt.figure(figsize=(13, 9))  # Adjust the width and height as needed

# Customize the plot
plt.xlabel('Genus',fontsize=20)
#plt.ylabel('Y-axis Label')
#plt.title('Stacked Bar Plot')


plt.xticks(rotation=60, fontsize=9)
plt.ylabel('Relative (%) Abundance',fontsize=20)
plt.subplots_adjust(bottom=0.2)
plt.title('Relative (%) Abundance of Genus',fontsize=30)


# Add legends based on column names
plt.legend(labels=df.columns, prop = {'size':13})
#plt.legend(handles, row_labels, loc='upper left', ncol=3, prop = {'size' : 13})
# Show the plot
plt.show()
plt.savefig('/Users/binishbatool/PycharmProjects/Mirobiome_profiles/paper_Prochazkova/backup/stack_plot_Prochazkova_Paper_2021.pdf')


''' this part functional properly however, I have removed as it was converting my dictionary to serialized'''
'''
for label, freqs in frequency_dict.items():
    table_data.append([label] + freqs)

from tabulate import tabulate
# Generate the table
#combined_table = tabulate(table_data, headers=headers, tablefmt='grid')

combined_table = tabulate(table_data, headers=headers,tablefmt="plain")

print (combined_table)
txt_file = '/Users/binishbatool/PycharmProjects/Mirobiome_profiles/paper_Prochazkova/combined_table.csv'
with open(txt_file, 'w') as file:
    file.write(combined_table)
'''




'''
colors = sns.color_palette("tab20", 20)
plt.figure(figsize=(13, 9))

N = 3
ind = np.arange(N)
width = 0.25

bars_control = plt.bar(row_labels_controls, sorted_relative_frequency_controls, width, color=colors)

print (sorted_relative_frequency_controls)
bars_patient_T1 = plt.bar(row_labels_T1, sorted_relative_frequency_T1, width, color=colors)

#plt.xticks(rotation=60, fontsize=5)

plt.xticks(row_labels_controls+width,[row_labels_controls, row_labels_T1,rotation=60, fontsize=5)

plt.ylabel('Relative (%) Abundance')
plt.subplots_adjust(bottom=0.2)
plt.title('Relative (%) Abundance of Genus')

handles = [plt.Rectangle((0, 0), 1.5, 2, color=color) for color in colors]
labels = row_labels_controls

plt.legend( (row_labels_controls, row_labels_T1), (row_labels_controls, row_labels_T1) )

#plt.legend(handles, row_labels, loc='upper left', ncol=3, prop={'size': 13})
plt.savefig('/Users/binishbatool/PycharmProjects/Mirobiome_profiles/paper_Prochazkova/with_function_comparision_relative_abundance_genus_above_1_percent.pdf')
plt.show()
'''