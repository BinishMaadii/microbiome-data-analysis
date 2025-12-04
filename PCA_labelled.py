## NOTE: This is Python 3 code.
import pandas as pd
import numpy as np
import random as rd
from sklearn.decomposition import PCA
from sklearn import preprocessing
import matplotlib.pyplot as plt  # NOTE: This was tested with matplotlib v. 2.1.0

'''
#########################
#
# Data Generation Code
#
#########################
## In this example, the data is in a data frame called data.
## Columns are individual samples (i.e. cells)
## Rows are measurements taken for all the samples (i.e. genes)
## Just for the sake of the example, we'll use made up data...
genes = ['gene' + str(i) for i in range(1, 101)]

wt = ['wt' + str(i) for i in range(1, 6)]
ko = ['ko' + str(i) for i in range(1, 6)]

data = pd.DataFrame(columns=[*wt, *ko], index=genes)

for gene in data.index:
    data.loc[gene, 'wt1':'wt5'] = np.random.poisson(lam=rd.randrange(10, 1000), size=5)
    data.loc[gene, 'ko1':'ko5'] = np.random.poisson(lam=rd.randrange(10, 1000), size=5)

print(data)
'''
import numpy as np
import random as rd
from sklearn.decomposition import PCA
from sklearn import preprocessing
import matplotlib.pyplot as plt  # NOTE: This was tested with matplotlib v. 2.1.0

import pandas as pd
#openfile = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/full_metagenomic_metabolimic_per_subject_data_control.txt'
openfile = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/full_file.txt'
with open(openfile,'r') as file:
    data= pd.read_csv(openfile,sep='\t',header=0)

# Initialize an empty list to store scaled data
scaled_data_list = []

# Iterate through each row in the DataFrame
for row in data.iterrows():
    row_data = row[1]  # Extract the row data

    # Extract the space-separated string and convert it into a list of floats
    numeric_values = [float(value) for value in row_data[0].split()]

    # Convert the list into a numpy array and reshape it if necessary
    numeric_array = np.array(numeric_values).reshape(1, -1)

    # Scale the numeric array
    scaled_numeric_array = preprocessing.scale(numeric_array)

    # Combine the scaled numeric data with the remaining integer values
    scaled_row = np.concatenate((scaled_numeric_array, np.array(row_data[1:])))

    # Append the scaled row to the list
    scaled_data_list.append(scaled_row)

# Convert the list of scaled rows into a numpy array
scaled_data_with_integers = np.array(scaled_data_list)

print(scaled_data_with_integers)


# Extract the space-separated string and convert it into a list of floats
numeric_values = [float(value) for value in data[0].split()]

# Convert the list into a numpy array and reshape it if necessary
numeric_array = np.array(numeric_values).reshape(1, -1)

# Scale the numeric array
scaled_data = preprocessing.scale(numeric_array)

# Combine the scaled numeric data with the remaining integer values
scaled_data_with_integers = np.concatenate((scaled_data, np.array(data[1:])), axis=1)

print(scaled_data_with_integers)

#print(data_str)



'''
import numpy as np
import pandas as pd
#tab_sep = np.zeros()
metadata_file = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/full_metagenomic_metabolimic_per_subject_data_control.txt'
with open(metadata_file, 'r') as file:
    mlines = file.readlines()

#print(mlines)
#rows = len(mlines)
#print(mlines)
#columns = max(len(sublist) for sublist in mlines[0])
#print (rows, "  =" , columns)
for mline in mlines[0:]:
    mline_data = mline.strip().split('\t') # Assuming whitespace-separated values
    #tab_sep = ['\t'.join(item.split())for item in mline_data]
    tab_sep = [value for item in mline_data for value in item.split() if value.replace('.','',1).isdigit]
    print(tab_sep)
    data_frame = pd.DataFrame(tab_sep)
print(tab_sep)
print(data_frame)

data= np.array(tab_sep)
print(data)
#print(data.head())
print(data.shape)
print(type(data))
print(data.ndim)
'''
#########################
#
# Perform PCA on the data
#
#########################
# First center and scale the data
scaled_data = preprocessing.scale(data.T)

pca = PCA()  # create a PCA object
pca.fit(scaled_data)  # do the math
pca_data = pca.transform(scaled_data)  # get PCA coordinates for scaled_data


print(type(pca_data))

#########################
#
# Draw a scree plot and a PCA plot
#
#########################

# The following code constructs the Scree plot
per_var = np.round(pca.explained_variance_ratio_ * 100, decimals=1)
labels = ['PC' + str(x) for x in range(1, len(per_var) + 1)]
#'''
plt.bar(x=range(1, len(per_var) + 1), height=per_var, tick_label=labels)
plt.ylabel('Percentage of Explained Variance')
plt.xlabel('Principal Component')
plt.title('Scree Plot')
plt.show()
#'''

# the following code makes a fancy looking plot using PC1 and PC2
pca_df = pd.DataFrame(pca_data, index=[*wt, *ko], columns=labels)

plt.scatter(pca_df.PC1, pca_df.PC2)
plt.title('My PCA Graph')
plt.xlabel('PC1 - {0}%'.format(per_var[0]))
plt.ylabel('PC2 - {0}%'.format(per_var[1]))

for sample in pca_df.index:
    plt.annotate(sample, (pca_df.PC1.loc[sample], pca_df.PC2.loc[sample]))

plt.show()