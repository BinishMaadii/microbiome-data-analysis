
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Read the table from file
table_file = '/Users/binishbatool/Desktop/mat_phylum.txt'
with open(table_file, 'r') as file:
    lines = file.readlines()
# Extract the row labels and data
row_labels = []
sum_values=[]
data = []
max_size = 500
non_zero_label_index = []
for line in lines[1: ]: # here
    parts = line.strip().split('\t')
    #row_labels.append(parts[0])
    data.append([int(x) for x in parts[1:]]) # here
#    print (data)
for i, sublist in enumerate(data):
    # Calculate the sum of components in the sublist
    sublist_sum = sum(sublist)
    # Check if the sum is not zero
    if sublist_sum > 10000: # this the place where I can control the prevelance of the microbiota
       ## print(f"The sum of {sublist} is not zero.")
       ## print ("sublist sum ", sublist_sum)
        #sum_values = np.sum(sublist_sum, axis=1)
        sum_values.append(np.sum(sublist_sum))
        #sum_values = np.sum(data, axis = 1)
        non_zero_label_index.append(i)
total_phylum_found = i

print ("maximum times the i is iterated", i)

    ##else:
    ##    print(f"The sum of {sublist} is zero. Index: {i}")
##print("lenght is ", len(non_zero_label_index))
##print (non_zero_label_index)
##print("sum lenght is ", len(sum_values))

for line_index, line in enumerate(lines[1: ]): # here
    ##print ("line index is ", line_index)
   ## print(non_zero_label_index)
   ## print (" lines isss ", line)
    if line_index in non_zero_label_index:
    ##    print("Something is found at line index", line_index)
        parts = line.strip().split('\t')
        row_labels.append(parts[0])
#    if  line_index  <= non_zero_label_index[line_index]:
#        print ("something is found", line_index)
#    else:
#        parts = line.strip().split('\t')
#        row_labels.append(parts[0])
##print("row label lenght is ", len(row_labels))
    #parts = line.strip().split('\t')
    #row_labels.append(parts[0])
#if sum_values != 0:
#    non_sum_values= sum_values
print(sum_values)

    #row_labels.append(parts[0])
#colors = ['red', 'blue', 'green', 'orange']
colors = sns.color_palette("Set2")

# Increase the canvas size
plt.figure(figsize=(13, 9))  # Adjust the width and height as needed
plt.bar(row_labels, sum_values, color=colors)
plt.xlabel('Row')
plt.xticks(rotation='vertical', fontsize=5)
plt.ylabel('Frequencies')
plt.subplots_adjust(bottom=0.2)
plt.title('Taxonomic Abundance')
plt.savefig('total_abundance_phylum.pdf')
plt.show()

# Convert abundances to proportions
proportions = np.array(sum_values) / sum(sum_values)
print (proportions)
# Calculate Shannon diversity index
shannon_index = -np.sum(proportions * np.log2(proportions))

print("Shannon diversity index:", shannon_index)
