import numpy as np
from scipy.stats import entropy
from skbio.diversity import alpha_diversity
from skbio.stats import chao1
import matplotlib.pyplot as plt

# Example random data
data = np.random.randint(0, 5, size=(10, 5))  # Random abundance matrix with 10 samples and 5 species

# Calculate diversity measures
shannon_index = entropy(data.T)
chao1_index = chao1(data.T)
alpha_diversity = alpha_diversity('observed', data.T)

# Plot the diversity measures
labels = ['Shannon Index', 'Chao1 Index', 'Alpha Diversity']
values = [shannon_index, chao1_index, alpha_diversity]

fig, ax = plt.subplots()
ax.bar(labels, values)
ax.set_ylabel('Diversity Measure')
ax.set_title('Diversity Measures')
plt.xticks(rotation=45)

plt.show()



import seaborn as sns
import pandas as pd
from matplotlib import pyplot as plt
url = "/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/prevelance_summary_control_T1_T2.csv"
df=pd.read_csv(url,delimiter='\t')
df =df.set_index('Genus')
#ax =sns.clustermap(df,annot=True,cmap='tab20', standard_scale=1, cbar_kws={'label':'Colorbar'})
ax =sns.clustermap(df,annot=True,cmap='tab20', standard_scale=1, cbar_kws={'label'} )
ax= plt.subplots(figsize=(18,18))
plt.xlabel('Groups')
plt.ylabel('Genus', fontsize= 20)
plt.title("Clustered Correlation")
# Add time on the plot
plt.text(0.95, 0.05, 'Time: 2023-07-14', transform=ax.transAxes, ha='right')
plt.show()





import seaborn as sns
import pandas as pd
from matplotlib import pyplot as plt

# Data set
url = 'https://raw.githubusercontent.com/holtzy/The-Python-Graph-Gallery/master/static/data/mtcars.csv'
df = pd.read_csv(url)
print (df)
df = df.set_index('model')

# Change color palette
sns.clustermap(df, metric="euclidean", standard_scale=1, method="ward", cmap="mako")
plt.show()
#sns.clustermap(df, metric="euclidean", standard_scale=1, method="ward", cmap="viridis")
#plt.show()
#sns.clustermap(df, metric="euclidean", standard_scale=1, method="ward", cmap="Blues")
#plt.show()



import seaborn as sns
import pandas as pd
from matplotlib import pyplot as plt


#label = 'control'
#label = 'T1'
label = 'T2'

if label == 'control':
    data= "/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/mat_genus_control.txt"
if label == 'T1':
    data = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/mat_genus_patient_T1.txt'
if label == 'T2':
    data= "/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/mat_genus_patient_T2.txt"

with open(data, 'r') as file:
    lines = file.readlines()
selected_rows = ['Erysipelatoclostridium', 'Barnesiella', 'Collinsella', 'Dialister', 'Anaerostipes', 'Ruminiclostridium', 'Akkermansia', 'Ruminococcus', 'Lachnoclostridium', 'Oscillibacter','Parabacteroides','Eubacterium','Alistipes','Bifidobacterium','Blautia','Prevotella','Faecalibacterium','Bacteroides']
selected_data = []
for line in lines:
    line_data = line.strip().split()  # Assuming whitespace-separated values
    if line_data[0] in selected_rows:
        selected_data.append(line_data)
# Create a DataFrame from the selected data
df = pd.DataFrame(selected_data)
print(df)
df.fillna(0.0, inplace=True)
if label == 'control':
    df.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/selected_mat_genus_high_prevelance_control.txt', sep='\t', index=False, header=False)
if label == 'T1':
    df.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/selected_mat_genus_high_prevelance_patient_T1.txt', sep='\t', index=False, header=False)
if label == 'T2':
    df.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/selected_mat_genus_high_prevelance_patient_T2.txt', sep='\t', index=False, header=False)

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import pandas as pd
# Read the table from file
table_file = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_controls_Metadata.txt'
#df= pd.read_csv(table_file)
try:
    df = pd.read_csv(table_file, delimiter=r'\s+')
except pd.errors.ParserError as e:
    print(f"Error occurred while parsing the file: {e}")
df.fillna(0.0, inplace=True)
print(df)
df_transpose = df.transpose()
df_transpose.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Transposed_cleaned_controls_Metadata.txt', sep='\t', index=True, header=True)
print(df_transpose)
#column_labels_controls = df.columns
#print(column_labels_controls)



 ##########################################################################################################
 ############## This part, I used to make combine two dataFrames to make the correlation plot. but I do not need it actually ################
 ################################################################################
def append_text_files(file1, file2, output_file):
    with open(file1, 'a') as f1, open(file2, 'r') as f2, open(output_file, 'w') as output:
        for line in f2:
            f1.write(line)
            output.write(line)
    print(f"Contents of {file2} appended to {file1}.")
file1 = "/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/selected_mat_genus_high_prevelance_control.txt"
file2 = "/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Transposed_cleaned_controls_Metadata.txt"
output_file = "/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/All_cleaned_controls_frequency_Metadata.txt" # however, I had to replace it for the sake of accuracy

#append_text_files(file1, file2, output_file)
######## till here the data was prepared for the full matrix ###############





################################################################################

######### Spearman correlation coefficient calculation #########


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr

prevelance_file= '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/selected_mat_genus_high_prevelance_control.txt'
metadata_file= "/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Transposed_cleaned_controls_Metadata.txt"
metadata_line =[]
with open(metadata_file, 'r') as file:
    mlines = file.readlines()
for mline in mlines:
    mline_data = mline.strip().split('\t')  # Assuming whitespace-separated values
    #if mline_data[0] in selected_rows:
    metadata_line.append(mline_data)
    #print (metadata_line[0])
    #print ("###########")
index_member = 0
#print(metadata_line)
dictionary_metadata={}
metadata_labels=[]
for sublist in metadata_line:
    key = sublist[0]
    metadata_labels.append(sublist[0])
    values = sublist[1:]
    dictionary_metadata[key] = values
#print(dictionary_metadata)
df_metadata=pd.DataFrame(dictionary_metadata)
df_metadata=df_metadata.astype(float)
#print(df_metadata)

#data_frame_metadata = dictionary_metadata
#print("######################################################")
#print(data_frame_metadata)

prev_line =[]
with open(prevelance_file, 'r') as file:
    prevlines = file.readlines()
for prevline in prevlines:
    prevline_data = prevline.strip().split('\t')  # Assuming whitespace-separated values
    #if mline_data[0] in selected_rows:
    prev_line.append(prevline_data)
    #print (metadata_line[0])
    #print ("###########")
index_member = 0
#print(metadata_line)
dictionary_prevelance={}
prev_labels =[]
for sublist in prev_line:
    key = sublist[0]
    prev_labels.append(sublist[0])
    values = sublist[1:]
    dictionary_prevelance[key] = values
#print(dictionary_prevelance)
df_prevelance=pd.DataFrame(dictionary_prevelance)
df_prevelance=df_prevelance.astype(float)
#print(prev_labels," <== prevelance labels", metadata_labels, "<=== metadata labels" )
#print(df_prevelance)
#data_frame_prevelance = dictionary_prevelance
#print("######################################################")
#print(data_frame_prevelance)



######## This part does calculate but with self-matrix####
plt.figure(figsize=(14, 10))
# Compute Spearman correlation and p-value
#correlation, p_value = spearmanr(df_metadata, df_prevelance)
correlation, p_value = spearmanr(df_metadata, df_prevelance)
sns.heatmap(correlation, annot=True, cmap='coolwarm', xticklabels=metadata_labels, yticklabels=prev_labels)
plt.title("Spearman Correlation Heatmap")
plt.show()
#############################



#######################################################################################
###########       I am not sure whether this is correctly working or not ##################
#######################################################################################
# Calculate Spearman correlation
correlation_matrix = df_metadata.corrwith(df_prevelance, method='spearman')
print(correlation_matrix)
# Create a DataFrame for the correlation coefficients
correlation_df = pd.DataFrame(correlation_matrix, columns=['Correlation'])
print(correlation_df)
# Reset the index and add a 'Variable' column for labels
correlation_df.reset_index(inplace=True)
correlation_df.rename(columns={'index': 'Variable'}, inplace=True)
# Set the size of the heatmap canvas
plt.figure(figsize=(14, 10))
# Create the heatmap
sns.heatmap(data=correlation_df.pivot('Variable', 'Variable', 'Correlation'),
            annot=True, cmap='coolwarm', square=True)
# Set the plot title
plt.title('Spearman Correlation Heatmap')
# Show the plot
plt.show()


#######################################################################################
#######################################################################################






######## not ###########
# Compute the Spearman correlation matrix
correlation_matrix = df_metadata.corr(method='spearman', min_periods=1)
# Set the labels for x-axis and y-axis
#x_labels = ['Label1', 'Label2', 'Label3']
#y_labels = ['LabelA', 'LabelB', 'LabelC']
# Set the size of the heatmap canvas
plt.figure(figsize=(14, 10))
# Create the heatmap
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm')
# Save the heatmap to a file
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/correlation_heatmap.png')
###################




######## not ###########
#print (df_metadata)
#print(df_prevelance)
#x_labels = preve['Label1', 'Label2', 'Label3']
#y_labels = ['LabelA', 'LabelB', 'LabelC']
# Create a DataFrame with the data series
#data_both = pd.DataFrame({'Metadata': df_metadata, 'prevelant genus': df_prevelance})
data_both=pd.DataFrame(df_metadata,df_prevelance) # error causing it need to be calculated in one dimension
correlation_matrix_both=data_both.corr(method='spearman')
plt.figure(figsize=(14,10))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', xticklabels=metadata_labels, yticklabels=prev_labels)
plt.title("Spearman Correlation Heatmap")
plt.show()

# Print the correlation coefficient and p-value
print(f"Spearman correlation coefficient: {correlation}")
print(f"P-value: {p_value}")
###################








################################################################################
################################################################################
################################################################################

import seaborn as sns
import pandas as pd
from io import StringIO
from matplotlib import pyplot as plt
# Data set
data_table = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/All_cleaned_controls_frequency_Metadata.txt'
#df_data = pd.read_csv(StringIO(data_table),delimiter=r'\s+')
#print (df_data)
picked_data =[]
with open(data_table, 'r') as file:
    lines = file.readlines()
    for line in lines:
        line_data = line.strip().split()  # Assuming whitespace-separated values
        picked_data.append(line_data)
print(picked_data)
# Create a DataFrame from the selected data
df_picked = pd.DataFrame(picked_data)
df_picked.fillna(0.0, inplace=True)
df_picked_transpose = df_picked.transpose()
#print(df_picked_transpose)
df_picked_transpose=df_picked_transpose.reset_index()
#print(df_picked_transpose)
#correlation = df_corr.corr()
#correlation=df_picked_transpose.corr()
# Assuming df_data is your DataFrame
correlation = df_picked_transpose.select_dtypes(include='number').corr()

# Create the heatmap of the correlation matrix
plt.figure(figsize=(8, 6))
sns.heatmap(data=correlation, annot=True, cmap='coolwarm', square=True)
plt.xlabel('Y Index')
plt.ylabel('X Index')
plt.title('Pearson Correlation Matrix')
plt.show()


#correlation = df_corr.select_dtypes(include='number', numeric_only=True).corr()
#print(df_picked_transpose.select_dtypes(include='number').isnull().sum())
#print("the correlation is = ",correlation)
plt.show()




############# This correlation is for the prevelance with different groups of subjects #############

import seaborn as sns
import pandas as pd
from matplotlib import pyplot as plt

# Data set
#url = 'https://raw.githubusercontent.com/holtzy/The-Python-Graph-Gallery/master/static/data/mtcars.csv'
url= '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/prevelance_summary_control_T1_T2.csv'
df = pd.read_csv(url, delimiter='\t')
#print (df)
df = df.set_index('Genus')
plt.figure(figsize=(15,16)) # height, width
sns.clustermap(df,annot=True, cmap='tab20',standard_scale=1,method='ward',metric='euclidean', ax=ax)
plt.title("Clustered correlation")
plt.show()

#################
