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

#################################################

table_file = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/selected_mat_genus_high_prevelance_control.txt'
row_labels_controls, sorted_relative_frequency_controls = get_relative_abundance(table_file)

#print(sorted_relative_frequency_controls)

table_file = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/selected_mat_genus_high_prevelance_patient_T1.txt'
row_labels_T1, sorted_relative_frequency_T1 = get_relative_abundance(table_file)
#print (sorted_relative_frequency_T1)

table_file = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/selected_mat_genus_high_prevelance_patient_T2.txt'
row_labels_T2, sorted_relative_frequency_T2 = get_relative_abundance(table_file)
print(sorted_relative_frequency_T2)

fig=plt.figure(figsize=(12,12))
ax=fig.add_subplot(111,projection='3d')
heat_map=plt.get_cmap("hsv")
scatter = ax.scatter(sorted_relative_frequency_T1, sorted_relative_frequency_T2, sorted_relative_frequency_controls, marker='*', cmap='hsv')
for t0, t in zip(sorted_relative_frequency_T1, sorted_relative_frequency_T2):
    ax.plot([0, 0], [t0, t], [t, t], color='blue', linestyle='dotted', alpha=0.5)

ax.set_title('Tri-Surface plot')
# Add labels and title
ax.set_xlabel('Subjects at T0')
ax.set_ylabel('Subjects at T1')
ax.set_zlabel('Health Contol')
#fig.colorbar(trisurf,ax=ax,shrink=0.5,aspect=5)
plt.show()
