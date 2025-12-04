

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Read the table from file
table_file = '/Users/binishbatool/PycharmProjects/Mirobiome_profiles/paper_Prochazkova/patient_T2/mat_genus.txt'
with open(table_file, 'r') as file:
    lines = file.readlines()
# Extract the row labels and data
row_labels = []
sum_values=[]
data = []
relative_frequency =[]
relative_frequency_1=[]


max_size = 500
non_zero_label_index = []

high_abundant_labels = []
for line in lines[1:]: # here
    parts = line.strip().split('\t')
    data.append([int(x) for x in parts[1:]]) # here
#    print (data)
for i, sublist in enumerate(data):
    # Calculate the sum of components in the sublist
    sublist_sum = sum(sublist)
    #print ("iterator  ", i , "sublist is = ", sublist, "sublist_sum", sublist_sum)
    #sum_values.append(np.sum(sublist_sum))
    #print(" iterator " , i, "sum of columns = ", sum_values, "sum(sublist_sum)", (sum(sublist_sum))
    # Check if the sum is not zero
    if sublist_sum != 0: # this the place where I can control the prevelance of the microbiota
        sum_values.append(np.sum(sublist_sum))
        #print ("sum of columns = ", sum_values)
      #  relative_frequency_value = ((sublist_sum) * 100) # total individuals in one species relative to total number of individuals in all species within one habitat
      #  print ( "iterator  ", i , "relative_frequency_value = ", relative_frequency_value, "sublist_sum", sublist_sum)
        #relative_frequency_1.append((4/np.sum(sublist_sum))*100)
        non_zero_label_index.append(i)
total_phylum_found = i
total_bacteria = sum(sum_values)

#print ("maximum times the i is iterated", i)
#print ("sum of all species = ", sum(sum_values))
#for line_index, line in enumerate(lines[1: ]): # here
#    if line_index in non_zero_label_index:
#        parts = line.strip().split('\t')
#        row_labels.append(parts[0])

#print(sum_values)
#print ("lenght", len(sum_values))

for m, subdata in enumerate(sum_values):
    # Calculate the sum of components in the sublist
    #print (subdata)
    if ((subdata/total_bacteria) *100) >= 1:
        relative_frequency.append((subdata / total_bacteria) * 100)
        high_abundant_labels.append(m)
    #print (relative_frequency)
print ("iterator has ran for ", m)

sorted_data = sorted(zip(relative_frequency, high_abundant_labels), reverse=False) # reverse true descending order
sorted_relative_frequency, sorted_high_abundant_labels = zip(*sorted_data)

#print ("sorted frequency =", sorted_relative_frequency, " sorted labels according", sorted_high_abundant_labels)


#print (sorted_high_abundant_labels)


'''
# this can be used to draw the results without any sorting 
for line_index, line in enumerate(lines[1: ]): # here
    if line_index in high_abundant_labels:
        parts = line.strip().split('\t')
        row_labels.append(parts[0])
'''
iterator = 0
for x, label in enumerate(sorted_high_abundant_labels):
    for line_index, line in enumerate(lines[1: ]):# here
        if line_index == sorted_high_abundant_labels[x]:
        #print ("line index is = ", line_index, "matched abundant label is ", sorted_high_abundant_labels[x])
    #count =1
            print("index of label matrix has found", x, "line index is ", line_index)
            #iterator = iterator +1
            parts = line.strip().split('\t')
            row_labels.append(parts[0])
    #if 1 == count:



#print ("the total relative frequency is = ", len(relative_frequency), "row labels are ", len(row_labels), "the total relative sorted frequency is = ", len(sorted_relative_frequency),)

print ("new sorted frequency =", sorted_relative_frequency, " new sorted labels according", sorted_high_abundant_labels, "sorted row labels are  = ", row_labels)





#ax.plot([1, 2, 3])
#ax.plot([5, 6, 7])
#plt.legend(row_labels)

# colors = sns.color_palette("Set3")

colors = sns.color_palette("tab20", 20)
# Get the rainbow color palette with n colors
#n = 100  # Number of colors
#colors = plt.cm.rainbow(np.linspace(0, 1, n)) # I mean they are just blue colors

# Get the cividis color palette with n colors
#n = 100  # Number of colors
#colors = plt.cm.cividis(np.linspace(0, 1, n))
# Get the viridis color palette with n colors
#n = 100  # Number of colors
#colors = plt.cm.viridis(np.linspace(0, 1, n))

# Increase the canvas size
# Increase the canvas size
plt.figure(figsize=(13, 9))  # Adjust the width and height as needed

#bars = plt.bar(row_labels, relative_frequency, color=colors)
bars = plt.bar(row_labels, sorted_relative_frequency, color=colors)
#plt.xlabel('Row')
#plt.xticks(rotation='vertical', fontsize=5)
plt.xticks(rotation=60, fontsize=5)
plt.ylabel('Relative (%) Abundance')
plt.subplots_adjust(bottom=0.2)
plt.title('Relative (%) Abundance of Genus')

# Create custom legend handles and labels
handles = [plt.Rectangle((0, 0), 1.5, 2, color=color) for color in colors]

labels = row_labels

#plt.legend(handles, labels)
plt.legend(handles, row_labels, loc='upper left', ncol=3, prop = {'size' : 13})
# ax.legend(title= 'Legend', title_fontsize = 15,  prop = {'size' : 13}, bbox_to_anchor= (1.02, 1));

plt.savefig('/Users/binishbatool/PycharmProjects/Mirobiome_profiles/paper_Prochazkova/patient_T2/relative_abundance_genus_above_1_percent.pdf')
plt.show()


'''
abundances = [10, 20, 5, 15, 30]

# Convert abundances to proportions
proportions = np.array(abundances) / sum(abundances)

# Calculate Shannon diversity index
shannon_index = -np.sum(proportions * np.log2(proportions))

print("Shannon diversity index:", shannon_index)
'''