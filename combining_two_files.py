import pandas as pd
import numpy as np
import random as rd
from sklearn.decomposition import PCA
from sklearn import preprocessing
import matplotlib.pyplot as plt  # NOTE: This was tested with matplotlib v. 2.1.0

openfile = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/full_metagenomic_metabolimic_per_subject_data_control.txt'
with open(openfile,'r') as file:
    data= pd.read_csv(openfile,sep='\t',header=0)
# Initialize an empty list to store scaled data
scaled_data_list = []
unscaled_data_list = []
# Iterate through each row in the DataFrame
for row in data.iterrows():
    row_data = row[1]  # Extract the row data
    print("row[0]", row[1])
    #print("row_data", row_data, "dimension of row_Data", row_data.ndim, "row_data[0]", len(row_data))
    # Extract the space-separated string and convert it into a list of floats
    numeric_values = [float(value) for value in row_data[0].split()]
    #print("numeric_values", numeric_values)
    #print(row_data[0])
    # Scale the numeric array
    scaled_numeric_array = preprocessing.scale(numeric_values)
    #print(scaled_numeric_array, "scaled_numeric_array")
    # Combine the scaled numeric data with the remaining integer values
    scaled_row = np.concatenate((scaled_numeric_array, np.array(row_data[1:])))
    unscaled_row=np.concatenate((numeric_values, np.array(row_data[1:])))
    #print("scaled_row", scaled_row, "unscaled row", unscaled_row)
    # Append the scaled row to the list
    #scaled_data_list.append(scaled_row)
    unscaled_data_list.append(unscaled_row)

# Convert the list of scaled rows into a numpy array
#scaled_data_with_integers = np.array(scaled_data_list)
unscaled_data_with_integers = np.array(unscaled_data_list)
print(unscaled_data_with_integers)



###################### controls ################################################################
################################################################################################
'''
import pandas as pd
import numpy as np
data1=pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep = '\s+')
# Read the second dataset
data2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt', sep = '\t',header=0)

data1.columns=[f"space_{col}" for col in data1.columns]
data2.columns=[f"space_{col}" for col in data2.columns]

combined = pd.concat([data1,data2],axis=1)
combined.to_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/full_file.txt", sep = '\t',index=False)
'''
################################################################################################

import pandas as pd
import numpy as np

data1=pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',delimiter='\t')
# Read the second dataset
data2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt', delimiter='\t')

data1.reset_index(drop=True,inplace=True)
data2.reset_index(drop=True,inplace=True)


# Combine the two datasets
combined_data = pd.concat([data1, data2], axis=1)

# Save the combined data to a new file
combined_data.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/full_metagenomic_metabolimic_per_subject_data_control.txt', sep='\t', index=False)


######################   Patient T1 ############################################################
################################################################################################

'''
import pandas as pd
import numpy as np
data1=pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep = "\s+")
# Read the second dataset
data2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T1.txt', sep = '\t',header=0)

data1.columns=[f"space_{col}" for col in data1.columns]
data2.columns=[f"space_{col}" for col in data2.columns]

combined = pd.concat([data1,data2],axis=1)
combined.to_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/full_file_patient_T1.txt", sep = '\t',index=False)
'''
################################################################################################


import pandas as pd
import numpy as np

data1=pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',delimiter='\t')
# Read the second dataset
data2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T1.txt', delimiter='\t')

data1.reset_index(drop=True,inplace=True)
data2.reset_index(drop=True,inplace=True)


# Combine the two datasets
combined_data = pd.concat([data1, data2], axis=1)

# Save the combined data to a new file
combined_data.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/full_metagenomic_metabolimic_per_subject_data_patient_T1.txt', sep='\t', index=False)



######################   Patient T2 ############################################################
################################################################################################
'''
import pandas as pd
import numpy as np
data1=pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T2_Metadata.txt',sep = "\s+")
# Read the second dataset
data2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T2.txt', sep = '\t',header=0)

data1.columns=[f"space_{col}" for col in data1.columns]
data2.columns=[f"space_{col}" for col in data2.columns]

combined = pd.concat([data1,data2],axis=1)
combined.to_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/full_file_patient_T2.txt", sep = '\t',index=False)
'''

import pandas as pd
import numpy as np

data1=pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T2_Metadata.txt',delimiter='\t')
# Read the second dataset
data2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T2.txt', delimiter='\t')

data1.reset_index(drop=True,inplace=True)
data2.reset_index(drop=True,inplace=True)

# Combine the two datasets
combined_data = pd.concat([data1, data2], axis=1)

# Save the combined data to a new file
combined_data.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/full_metagenomic_metabolimic_per_subject_data_patient_T2.txt', sep='\t', index=False)

