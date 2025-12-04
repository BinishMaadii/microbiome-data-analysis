import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import pandas as pd
df_transpose= []
# Read the table from file
table_file = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_controls_Metadata.txt'

df= pd.read_csv(table_file, delimiter='\t')
#df_transpose = df.transpose()

column_sum_controls = df.sum()
column_labels_controls = df.columns
print (column_sum)
print(column_labels_controls)
summary_controls_df = pd.DataFrame({'Blood_Serum_Parameters': column_labels_controls,  'Controls': column_sum_controls})
summary_controls_df.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/summary_control_metadata.csv', sep='\t', index=False)

table_file = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt'
df= pd.read_csv(table_file, delimiter='\t')
#df_transpose = df.transpose()
column_sum_patient_T1 = df.sum()
column_labels_patient_T1 = df.columns
print(column_sum_patient_T1)
summary_patient_T1_df = pd.DataFrame({'Blood_Serum_Parameters': column_labels_controls,  'Controls': column_sum_controls})
summary_patient_T1_df.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/summary_patient_T1_metadata.csv', sep='\t', index=False)

table_file = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T2_Metadata.txt'
df= pd.read_csv(table_file, delimiter='\t')
#df_transpose = df.transpose()
column_sum_patient_T2 = df.sum()
column_labels_patient_T2 = df.columns
print(column_sum_patient_T2)
summary_patient_T2_df = pd.DataFrame({'Blood_Serum_Parameters': column_labels_controls,  'Controls': column_sum_controls})
summary_patient_T2_df.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/summary_patient_T2_metadata.csv', sep='\t', index=False)


summary_df = pd.DataFrame({'Blood_Serum_Parameters': column_labels_controls,  'Controls': column_sum_controls, 'Patient_T1': column_sum_patient_T1, 'Patient_T2':column_sum_patient_T2})
summary_df.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/summary.csv', sep='\t', index=False)



####################### The above code was used to calculate summation of metadata for three groups ######################


################# This bottom part is used to make the correlation plot control group only ###############

group1 = {
    'Erysipelatoclostridium': 1.1292410955233385,
    'Barnesiella': 1.1401982816745402,
    'Collinsella': 1.3800630200934183,
    'Dialister': 1.3853246391858267,
    'Anaerostipes': 1.458499115017366,
    'Ruminiclostridium': 1.678348003486772,
    'Akkermansia': 1.73698522244444,
    'Ruminococcus': 1.7838516028139357,
    'Lachnoclostridium': 1.7956766848979056,
    'Oscillibacter': 1.9147411581745761,
    'Parabacteroides': 2.124175295450761,
    'Eubacterium': 2.323954090474896,
    'Alistipes': 2.531381218406554,
    'Bifidobacterium': 2.942709647042997,
    'Blautia': 4.1770203939271155,
    'Prevotella': 4.636517046832207,
    'Faecalibacterium': 5.7049511835659565,
    'Bacteroides': 21.714322289900025,
    'not_resolved': 26.103055047926844,
    'Clostridium': 0.0,
    'Sporobacter': 0.0
}

group2 = {
    'BMI (kg/m2)': 1475.71,
    'butyrate (PQN)': 131.117,
    'propionate (PQN)': 130.912,
    'acetate (PQN)': 1274.668,
    'serotonin (PQN)': 45.211,
    'dopamine (PQN)': 21.629,
    'kynurenine (PQN)': 4.948,
    'hydroxytryptophan (PQN)': 3.728,
    'GABA (PQN)': 163.624,
    'tyramine (PQN)': 377.7188
}

# Create the DataFrame
df = pd.DataFrame({'Group 1 Parameters': group1, 'Group 2 Parameters': group2})

# Display the DataFrame
df.fillna(0.0, inplace=True)
print(df)
correlation = df['Group 1 Parameters'].corr(df['Group 2 Parameters'])
print(f"Correlation coefficient: {correlation}")

sns.heatmap(df)
# Calculate the correlation matrix
corr_matrix = df.corr()
# Plot the correlation matrix
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm")
# Add title and labels
plt.title("Correlation Matrix")
plt.xlabel("Parameters")
plt.ylabel("Parameters")

# Display the plot
plt.show()



control_data = {
    'Erysipelatoclostridium': 1.1292410955233385,
    'Barnesiella': 1.1401982816745402,
    'Collinsella': 1.3800630200934183,
    'Dialister': 1.3853246391858267,
    'Anaerostipes': 1.458499115017366,
    'Ruminiclostridium': 1.678348003486772,
    'Akkermansia': 1.73698522244444,
    'Ruminococcus': 1.7838516028139357,
    'Lachnoclostridium': 1.7956766848979056,
    'Oscillibacter': 1.9147411581745761,
    'Parabacteroides': 2.124175295450761,
    'Eubacterium': 2.323954090474896,
    'Alistipes': 2.531381218406554,
    'Bifidobacterium': 2.942709647042997,
    'Blautia': 4.1770203939271155,
    'Prevotella': 4.636517046832207,
    'Faecalibacterium': 5.7049511835659565,
    'Bacteroides': 21.714322289900025,
    'not_resolved': 26.103055047926844,
    'Clostridium': 0.0,
    'Sporobacter': 0.0,
    'BMI (kg/m2)': 1475.71,
    'butyrate': 131.117,
    'propionate': 130.912,
    'acetate': 1274.668,
    'serotonin': 45.211,
    'dopamine': 21.629,
    'kynurenine': 4.948,
    'hydroxytryptophan': 3.728,
    'GABA': 163.624,
    'tyramine': 377.7188
}



'''

print(df_transpose, "the lenght of ", len(df_transpose))

for adding, subcell in enumerate(df_transpose):
    print("Adding is = ", adding, "subcell is ", subcell)
for x in df_transpose:
    if x < 1:
        print("df_transpose = ", df_transpose[x])
        
'''



