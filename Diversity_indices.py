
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
        #if ((subdata / total_bacteria) * 100) >= 1:
        relative_frequency.append((subdata / total_bacteria))
        high_abundant_labels.append(m)
    sorted_data = sorted(zip(relative_frequency, high_abundant_labels), reverse=False)
    sorted_relative_frequency, sorted_high_abundant_labels = zip(*sorted_data)
    for x, label in enumerate(sorted_high_abundant_labels):
        for line_index, line in enumerate(lines[1:]):
            if line_index == sorted_high_abundant_labels[x]:
                parts = line.strip().split('\t')
                row_labels.append(parts[0])
    return row_labels, sorted_relative_frequency

        ##########   NOTE #######################
# ###########################
# ##########################
# below all of three files are a little bit changed from their original form as I removed the quotation mark from the title of the dictionary.

table_file = '/Users/binishbatool/PycharmProjects/Mirobiome_profiles/paper_Prochazkova/backup/control_mat_genus.txt'
row_labels_controls, sorted_relative_frequency_controls = get_relative_abundance(table_file)

#print(sorted_relative_frequency_controls)

table_file = '/Users/binishbatool/PycharmProjects/Mirobiome_profiles/paper_Prochazkova/backup/patient_T1_mat_genus.txt'
row_labels_T1, sorted_relative_frequency_T1 = get_relative_abundance(table_file)
#print (sorted_relative_frequency_T1)

table_file = '/Users/binishbatool/PycharmProjects/Mirobiome_profiles/paper_Prochazkova/backup/patient_T2_mat_genus.txt'
row_labels_T2, sorted_relative_frequency_T2 = get_relative_abundance(table_file)
#print(sorted_relative_frequency_T2)

def shannon_diversity(relative_abundances):
    # Convert relative abundances to probabilities (summing to 1)
    total_abundance = sum(relative_abundances)
    probabilities = [abundance / total_abundance for abundance in relative_abundances]
    # Calculate the Shannon diversity index
    shannon_index = -sum(p * math.log(p) for p in probabilities if p > 0)

    return shannon_index

def shannon_index_with_error(data, num_bootstraps=10000):
    # Calculate the Shannon index for the original data
    original_index = shannon_diversity(data)

    # Initialize an array to store the Shannon indices from bootstrapped samples
    bootstrapped_indices = np.zeros(num_bootstraps)

    # Perform bootstrapping
    for i in range(num_bootstraps):
        # Generate a bootstrapped sample by random sampling with replacement
        bootstrapped_sample = np.random.choice(data, size=len(data), replace=True)

        # Calculate the Shannon index for the bootstrapped sample
        bootstrapped_indices[i] = shannon_diversity(bootstrapped_sample)

    # Calculate the standard deviation of the bootstrapped indices as the error estimate
    error = np.std(bootstrapped_indices)

    return original_index, error

# Calculate the Shannon index and the error
shannon_index_control, error_on_SI_control = shannon_index_with_error(sorted_relative_frequency_controls)
shannon_index_patient_T1, error_on_SI_patient_T1 = shannon_index_with_error(sorted_relative_frequency_T1)
shannon_index_patient_T2, error_on_SI_patient_T2 = shannon_index_with_error (sorted_relative_frequency_T2)


print("Shannon Index:", shannon_index_control)
print("Error on Shannon Index:", error_on_SI_control)


print("Shannon Index on Patient_T1", shannon_index_patient_T1)
print("Shannon_index  error on patient T1", error_on_SI_patient_T1)

print("Shannon index on PatientT2", shannon_index_patient_T2)
print("Shannon index on patient T2", error_on_SI_patient_T2)

#######################################################################################################

############################      Chao Index  ##########################################################

########################################################################################################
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
        #if ((subdata / total_bacteria) * 100) >= 1:
        relative_frequency.append((subdata / total_bacteria))
        high_abundant_labels.append(m)
    sorted_data = sorted(zip(relative_frequency, high_abundant_labels), reverse=False)
    sorted_relative_frequency, sorted_high_abundant_labels = zip(*sorted_data)
    for x, label in enumerate(sorted_high_abundant_labels):
        for line_index, line in enumerate(lines[1:]):
            if line_index == sorted_high_abundant_labels[x]:
                parts = line.strip().split('\t')
                row_labels.append(parts[0])
    return row_labels, sorted_relative_frequency

 #############    Function calling          #######################
# below all of three files are a little bit changed from their original form as I removed the quotation mark from the title of the dictionary.

table_file = '/Users/binishbatool/PycharmProjects/Mirobiome_profiles/paper_Prochazkova/backup/control_mat_genus.txt'
row_labels_controls, sorted_relative_frequency_controls = get_relative_abundance(table_file)

#print(sorted_relative_frequency_controls)

table_file = '/Users/binishbatool/PycharmProjects/Mirobiome_profiles/paper_Prochazkova/backup/patient_T1_mat_genus.txt'
row_labels_T1, sorted_relative_frequency_T1 = get_relative_abundance(table_file)
#print (sorted_relative_frequency_T1)

table_file = '/Users/binishbatool/PycharmProjects/Mirobiome_profiles/paper_Prochazkova/backup/patient_T2_mat_genus.txt'
row_labels_T2, sorted_relative_frequency_T2 = get_relative_abundance(table_file)
#print(sorted_relative_frequency_T2)

'''
def chao1_index(abundance_data):
    unique_species = np.count_nonzero(abundance_data)
    singletons = np.count_nonzero(np.array(abundance_data) == 1)
    chao1_index = len(abundance_data) + (singletons ** 2) / (2 * (unique_species + 1))
    return chao1_index
'''


def chao1_index(data):
    unique_species = np.count_nonzero(data)
    singletons = np.count_nonzero(data == 1)
    doubletons = np.count_nonzero(data == 2)
    chao1_index = len(data) + (singletons * (singletons - 1)) / (2 * (doubletons + 1))
    return chao1_index


def chao1_index_with_error(data, num_bootstraps=100000):
    # Calculate the Chao1 index for the original data
    original_index = chao1_index(data)
    # Initialize an array to store the Chao1 indices from bootstrapped samples
    bootstrapped_indices = np.zeros(num_bootstraps)
    # Perform bootstrapping
    for i in range(num_bootstraps):
        # Generate a bootstrapped sample by random sampling with replacement
        bootstrapped_sample = np.random.choice(data, size=len(data), replace=True)
        # Calculate the Chao1 index for the bootstrapped sample
        bootstrapped_indices[i] = chao1_index(bootstrapped_sample)
    # Calculate the standard deviation of the bootstrapped indices as the error estimate
    error = np.std(bootstrapped_indices)
    return original_index, error



choa_index_control, chao_index_control_error = chao1_index_with_error(sorted_relative_frequency_controls)
chao_index_patient_T1, chao_index_patient_T1_error = chao1_index_with_error(sorted_relative_frequency_T1)
chao_index_patient_T2, chao_index_patient_T2_error =chao1_index_with_error (sorted_relative_frequency_T2)

print ("Chao index of control", chao1_index(sorted_relative_frequency_controls))
print ("Chao index of patient T1", chao1_index(sorted_relative_frequency_T1))
print("chao index of patient T2", chao1_index(sorted_relative_frequency_T2))

print ("Chao index error for control ", chao_index_control_error)
print("chao index error for patient T1", chao_index_patient_T1_error)
print("chao index error for patient T2", chao_index_patient_T2_error)


#########################################################################################################
######################################################################################

############################    Simpson's  Index  ##########################################################

########################################################################################################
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
        #if ((subdata / total_bacteria) * 100) >= 1:
        relative_frequency.append((subdata / total_bacteria))
        high_abundant_labels.append(m)
    sorted_data = sorted(zip(relative_frequency, high_abundant_labels), reverse=False)
    sorted_relative_frequency, sorted_high_abundant_labels = zip(*sorted_data)
    for x, label in enumerate(sorted_high_abundant_labels):
        for line_index, line in enumerate(lines[1:]):
            if line_index == sorted_high_abundant_labels[x]:
                parts = line.strip().split('\t')
                row_labels.append(parts[0])
    return row_labels, sorted_relative_frequency

 #############    Function calling          #######################
# below all of three files are a little bit changed from their original form as I removed the quotation mark from the title of the dictionary.

table_file = '/Users/binishbatool/PycharmProjects/Mirobiome_profiles/paper_Prochazkova/backup/control_mat_genus.txt'
row_labels_controls, sorted_relative_frequency_controls = get_relative_abundance(table_file)

#print(sorted_relative_frequency_controls)

table_file = '/Users/binishbatool/PycharmProjects/Mirobiome_profiles/paper_Prochazkova/backup/patient_T1_mat_genus.txt'
row_labels_T1, sorted_relative_frequency_T1 = get_relative_abundance(table_file)
#print (sorted_relative_frequency_T1)

table_file = '/Users/binishbatool/PycharmProjects/Mirobiome_profiles/paper_Prochazkova/backup/patient_T2_mat_genus.txt'
row_labels_T2, sorted_relative_frequency_T2 = get_relative_abundance(table_file)
#print(sorted_relative_frequency_T2)


def simpson_index(abundance_data):
    total_abundance = sum(abundance_data)
    proportions = np.array(abundance_data) / total_abundance
    simpson_index = np.sum(proportions ** 2)
    return simpson_index

print ("Simpson index of control", simpson_index(sorted_relative_frequency_controls))
print ("Simpson index of patient T1", simpson_index(sorted_relative_frequency_T1))
print("Simpson index of patient T2", simpson_index(sorted_relative_frequency_T2))


######################################################################################
######################################################################################
######################################################################################



#############################                   #########################################################
#############################   Rough WORK       #########################################################
#############################                    ##########################################################



######################################################################################
######################################################################################
######################################################################################





#  relative abundances of controls
#relative_abundances = [0.2, 0.3, 0.15, 0.1, 0.05, 0.2]

# Calculate the Shannon diversity index  controls
shannon_index_controls = shannon_diversity(sorted_relative_frequency_controls )

print("Shannon Diversity Index for controls:", shannon_index_controls)
######################################################################################
####################  In order to calculate the P-values  for Shannon Index #########
######################################################################################
import numpy as np
from scipy import stats

# Sample data for two samples
sample1_data = [2, 5, 8, 4, 9]
sample2_data = [3, 6, 7, 2, 8]

# Calculate the sample means and standard deviations for each sample
sample1_mean = np.mean(sample1_data)
sample1_std = np.std(sample1_data, ddof=1)  # ddof=1 for unbiased estimation
sample1_size = len(sample1_data)

sample2_mean = np.mean(sample2_data)
sample2_std = np.std(sample2_data, ddof=1)
sample2_size = len(sample2_data)

# Perform a two-sample t-test using calculated mean and standard deviation
t_stat, p_value = stats.ttest_ind_from_stats(mean1=sample1_mean, std1=sample1_std, nobs1=sample1_size,
                                            mean2=sample2_mean, std2=sample2_std, nobs2=sample2_size)

# Output the results
print("T-statistic:", t_stat)
print("P-value:", p_value)



############### In order to calculate error on Shannon Index as bootstrapping ###########
import numpy as np
from scipy.stats import entropy

def shannon_index(data):
    # Calculate relative abundance
    total_count = np.sum(data)
    relative_abundance = data / total_count

    # Calculate Shannon index
    shannon_index = -np.sum(relative_abundance * np.log2(relative_abundance))

    return shannon_index

def shannon_index_with_error(data, num_bootstraps=1000):
    # Calculate the Shannon index for the original data
    original_index = shannon_index(data)

    # Initialize an array to store the Shannon indices from bootstrapped samples
    bootstrapped_indices = np.zeros(num_bootstraps)

    # Perform bootstrapping
    for i in range(num_bootstraps):
        # Generate a bootstrapped sample by random sampling with replacement
        bootstrapped_sample = np.random.choice(data, size=len(data), replace=True)

        # Calculate the Shannon index for the bootstrapped sample
        bootstrapped_indices[i] = shannon_index(bootstrapped_sample)

    # Calculate the standard deviation of the bootstrapped indices as the error estimate
    error = np.std(bootstrapped_indices)

    return original_index, error

# Example data (replace this with your actual data)
data = [10, 20, 30, 40, 50]

# Calculate the Shannon index and the error
shannon_index, error = shannon_index_with_error(data)

print("Shannon Index:", shannon_index)
print("Error on Shannon Index:", error)

###################################################
###################################################

######### Chao and Simpson index #####


import numpy as np

# Sample data (replace this with your actual data)
abundance_data = [10, 5, 8, 4, 9, 6, 7, 3, 1, 3]

def simpson_index(abundance_data):
    total_abundance = sum(abundance_data)
    proportions = np.array(abundance_data) / total_abundance
    simpson_index = np.sum(proportions ** 2)
    return simpson_index

def chao1_index(abundance_data):
    unique_species = np.count_nonzero(abundance_data)
    singletons = np.count_nonzero(np.array(abundance_data) == 1)
    chao1_index = len(abundance_data) + (singletons ** 2) / (2 * (unique_species + 1))
    return chao1_index

# Calculate the Simpson and Chao indices
simpson = simpson_index(abundance_data)
chao1 = chao1_index(abundance_data)

print("Simpson Diversity Index:", simpson)
print("Chao1 Diversity Index:", chao1)


###### p -values for simpson
import numpy as np
from scipy import stats

def simpson_index(abundance_data):
    total_abundance = sum(abundance_data)
    proportions = np.array(abundance_data) / total_abundance
    simpson_index = np.sum(proportions ** 2)
    return simpson_index

# Sample data for two groups (replace these with your actual data)
group1_abundance_data = [10, 5, 28, 34, 9, 6, 7, 10, 21, 39]
group2_abundance_data = [60, 70, 10, 51, 18, 4, 9, 60, 67, 3]

# Calculate Simpson diversity indices for each group
group1_simpson = simpson_index(group1_abundance_data)
group2_simpson = simpson_index(group2_abundance_data)

# Perform a t-test for the Simpson diversity index
t_stat, p_value = stats.ttest_ind([group1_simpson], [group2_simpson])

print("T-statistic:", t_stat)
print("P-value:", p_value)

### for CHAO
from scipy import stats
import numpy as np

# Sample data (replace this with your actual data)
group1_abundance_data = [10, 5, 8, 4, 9]
group2_abundance_data = [6, 7, 3, 1, 3]

def chao1_index(abundance_data):
    unique_species = np.count_nonzero(abundance_data)
    singletons = np.count_nonzero(np.array(abundance_data) == 1)
    chao1_index = len(abundance_data) + (singletons ** 2) / (2 * (unique_species + 1))
    return chao1_index

# Calculate Chao1 diversity indices for each group
group1_chao1 = chao1_index(group1_abundance_data)
group2_chao1 = chao1_index(group2_abundance_data)

# Perform a t-test for the Chao1 diversity index
t_stat, p_value = stats.ttest_ind([group1_chao1], [group2_chao1])

print("T-statistic:", t_stat)
print("P-value:", p_value)





from scipy import stats

# Shannon diversity indices for two samples
sample1_shannon = 2.5
sample2_shannon = 3.2

# Sample sizes (number of observations) for each sample
sample1_size = 50
sample2_size = 60

# Assuming you have calculated the Shannon diversity index for each sample and have the sample sizes

# Perform a two-sample t-test to compare the diversity indices
t_stat, p_value = stats.ttest_ind_from_stats(mean1=sample1_shannon, std1=None, nobs1=sample1_size,
                                            mean2=sample2_shannon, std2=None, nobs2=sample2_size)

# Output the results
print("T-statistic:", t_stat)
print("P-value:", p_value)
####################################################################################################
####################################################################################################





import numpy as np
from scipy.stats import entropy
from skbio.diversity import alpha_diversity
import matplotlib.pyplot as plt

# Example random data
data = np.random.randint(0, 5, size=(10, 5))  # Random abundance matrix with 10 samples and 5 species

# Calculate diversity measures
shannon_index = entropy(data.T)
observed_otus = alpha_diversity('observed_otus', data.T)

#print (shannon_index)
########
#print (observed_otus)

fig=plt.figure(figsize=(10,7))
plt.boxplot(shannon_index)
plt.show()

# Plot the diversity measures
labels = ['Shannon Index', 'Observed OTUs']
values = [shannon_index, observed_otus]

fig, ax = plt.subplots()
ax.bar(labels, values)
ax.set_ylabel('Diversity Measure')
ax.set_title('Diversity Measures')
plt.xticks(rotation=45)
plt.show()




import numpy as np
from scipy.stats import entropy
from skbio.diversity import alpha_diversity
import matplotlib.pyplot as plt

# Example random data
data = np.random.randint(0, 5, size=(10, 5))  # Random abundance matrix with 10 samples and 5 species

# Calculate diversity measures
shannon_index = entropy(data.T)
observed_otus = alpha_diversity('observed_otus', data.T)

# Plot the diversity measures
labels = ['Shannon Index', 'Observed OTUs']
values = [shannon_index, observed_otus]
values = np.array(values)
ax.bar(labels, values)


fig, ax = plt.subplots()
ax.bar(labels, values)
ax.set_ylabel('Diversity Measure')
ax.set_title('Diversity Measures')
plt.xticks(rotation=45)

plt.show()


import numpy as np
from scipy.stats import entropy
from skbio.diversity import alpha_diversity
#from skbio.diversity import chao1
#from skbio.stats import chao1
import matplotlib.pyplot as plt


# Example random data
data = np.random.randint(0, 5, size=(10, 5))  # Random abundance matrix with 10 samples and 5 species

# Calculate diversity measures
shannon_index = entropy(data.T)
print (shannon_index)
#chao1_index = chao1(data.T)
#alpha_diversity = alpha_diversity('observed', data.T)

# Plot the diversity measures
#labels = ['Shannon Index', 'Chao1 Index', 'Alpha Diversity']
#values = [shannon_index, chao1_index, alpha_diversity]

#labels= ['Shannon_Index', 'ALpha_Diversity']
values=[shannon_index,alpha_diversity]
fig, ax = plt.subplots()
ax.bar(labels, values)
ax.set_ylabel('Diversity Measure')
ax.set_title('Diversity Measures')
plt.xticks(rotation=45)

plt.show()