import pandas as pd


data_control = {
    'Feature': ['Oscillibacter', 'Alistipes', 'Bifidobacterium', 'Barnesiella', 'Collinsella',
                'Ruminiclostridium', 'Akkermansia', 'Ruminococcus', 'Faecalibacterium',
                'Blautia', 'Parabacteroides', 'Bacteroides', 'Prevotella', 'Lachnoclostridium',
                'Anaerostipes', 'Dialister', 'Eubacterium', 'Erysipelatoclostridium', 'serotonin',
                'GABA', 'dopamine', 'kynurenine', 'hydroxytryptophan', 'propionate', 'acetate',
                'tyramine', 'butyrate'],
    'Ada Boosting Importance_control': [0.097409, 0.088770, 0.079528, 0.076394, 0.071333, 0.064958, 0.054308, 0.053323,
                                0.050538, 0.044712, 0.044533, 0.043892, 0.042752, 0.042406, 0.042388, 0.041328,
                                0.032991, 0.011966, 0.006075, 0.006070, 0.001635, 0.001111, 0.000451, 0.000387,
                                0.000339, 0.000319, 0.000084]
}

importance_df_control = pd.DataFrame(data_control)

data_patient = {
    'Feature': ['acetate', 'propionate', 'butyrate', 'Alistipes', 'Ruminiclostridium', 'GABA', 'serotonin',
                'dopamine', 'hydroxytryptophan', 'kynurenine', 'tyramine', 'Parabacteroides', 'Ruminococcus',
                'Prevotella', 'Akkermansia', 'Lachnoclostridium', 'Faecalibacterium', 'Eubacterium',
                'Erysipelatoclostridium', 'Dialister', 'Collinsella', 'Blautia', 'Bifidobacterium', 'Barnesiella',
                'Bacteroides', 'Anaerostipes', 'Oscillibacter'],
    'Ada Boosting Importance_patient2': [0.381361, 0.332649, 0.206911, 0.033150, 0.016824, 0.008333, 0.007255, 0.004623,
                                0.004286, 0.003005, 0.001602, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                0.0, 0.0, 0.0, 0.0, 0.0]
}

importance_df_patient = pd.DataFrame(data_patient)


data_xgboost = {
    'Feature': ['Akkermansia', 'dopamine', 'serotonin', 'tyramine', 'GABA', 'kynurenine', 'butyrate', 'hydroxytryptophan',
                'acetate', 'propionate', 'Eubacterium', 'Dialister', 'Bifidobacterium', 'Erysipelatoclostridium',
                'Alistipes', 'Lachnoclostridium', 'Barnesiella', 'Ruminococcus', 'Bacteroides', 'Anaerostipes',
                'Parabacteroides', 'Faecalibacterium', 'Ruminiclostridium', 'Prevotella', 'Collinsella', 'Blautia',
                'Oscillibacter'],
    'XG Boosting Importance_patient1': [9.321324e-01, 1.107481e-02, 8.328735e-03, 7.734137e-03, 6.061540e-03, 5.568461e-03, 4.999765e-03,
                                4.605365e-03, 4.517703e-03, 3.014520e-03, 2.980856e-03, 1.872417e-03, 1.697421e-03,
                                1.340114e-03, 1.335431e-03, 1.254110e-03, 1.098818e-03, 1.342394e-04, 1.182964e-04,
                                8.454488e-05, 4.163145e-05, 3.781866e-06, 8.675162e-07, 0.000000e+00, 0.000000e+00,
                                0.000000e+00, 0.000000e+00]
}

importance_df_xgboost = pd.DataFrame(data_xgboost)



# Merge the three DataFrames based on the 'Feature' column
merged_df = pd.merge(importance_df_patient, importance_df_control, on='Feature', suffixes=('_patient2', '_control'))
merged_df = pd.merge(merged_df, importance_df_xgboost, on='Feature', suffixes=('_merged', '_patient1'))


# Merge the two DataFrames based on the 'Feature' column
#merged_df = pd.merge(importance_df_patient, importance_df_control, importance_df_xgboost, on='Feature', suffixes=('_patient2', '_control', 'patient1'))

# Calculate the difference between patient and control importance values
merged_df['Controls\_MDI - Patient2\_MDI'] = merged_df['Ada Boosting Importance_patient2'] - merged_df['Ada Boosting Importance_control']

# Calculate the difference between patient and control importance values
merged_df['Controls\_MDI - Patient1\_MDI'] = merged_df['XG Boosting Importance_patient1'] - merged_df['Ada Boosting Importance_control']

merged_df

# Create a LaTeX table
latex_table = merged_df[['Feature', 'Controls\_MDI - Patient1\_MDI', 'Controls\_MDI - Patient2\_MDI']].to_latex(index=False, column_format='|l|c|c|')






# Print or save the LaTeX table
print(latex_table)



'''

patient 2

importance_df_ada                    Feature  ...  Ada Boosting Importance
20                 acetate  ...                 0.381361
19              propionate  ...                 0.332649
18                butyrate  ...                 0.206911
1                Alistipes  ...                 0.033150
16       Ruminiclostridium  ...                 0.016824
25                    GABA  ...                 0.008333
21               serotonin  ...                 0.007255
22                dopamine  ...                 0.004623
24       hydroxytryptophan  ...                 0.004286
23              kynurenine  ...                 0.003005
26                tyramine  ...                 0.001602
14         Parabacteroides  ...                 0.000000
17            Ruminococcus  ...                 0.000000
15              Prevotella  ...                 0.000000
0              Akkermansia  ...                 0.000000
12       Lachnoclostridium  ...                 0.000000
11        Faecalibacterium  ...                 0.000000
10             Eubacterium  ...                 0.000000
9   Erysipelatoclostridium  ...                 0.000000
8                Dialister  ...                 0.000000
7              Collinsella  ...                 0.000000
6                  Blautia  ...                 0.000000
5          Bifidobacterium  ...                 0.000000
4              Barnesiella  ...                 0.000000
3              Bacteroides  ...                 0.000000
2             Anaerostipes  ...                 0.000000
13           Oscillibacter  ...                 0.000000



patient 1


                   Feature  ...  Ada Boosting Importance
1                Alistipes  ...                 0.087896
13           Oscillibacter  ...                 0.078969
7              Collinsella  ...                 0.078637
4              Barnesiella  ...                 0.073571
11        Faecalibacterium  ...                 0.067027
0              Akkermansia  ...                 0.063072
17            Ruminococcus  ...                 0.055849
8                Dialister  ...                 0.052183
12       Lachnoclostridium  ...                 0.050632
15              Prevotella  ...                 0.045943
14         Parabacteroides  ...                 0.045644
5          Bifidobacterium  ...                 0.044888
2             Anaerostipes  ...                 0.043082
6                  Blautia  ...                 0.042619
3              Bacteroides  ...                 0.042612
16       Ruminiclostridium  ...                 0.042282
10             Eubacterium  ...                 0.039009
9   Erysipelatoclostridium  ...                 0.030641
21               serotonin  ...                 0.005515
25                    GABA  ...                 0.005470
22                dopamine  ...                 0.001814
23              kynurenine  ...                 0.001040
24       hydroxytryptophan  ...                 0.000409
19              propionate  ...                 0.000325
26                tyramine  ...                 0.000322
20                 acetate  ...                 0.000293
18                butyrate  ...                 0.000256

'''

######################################

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Sample data (replace this with your actual data)
data = pd.DataFrame({
    'Row': ['Row1', 'Row2', 'Row3', 'Row4', 'Row5'],
    'Control': [22.83, 20.15, 24.71, 21.32, 21.59],
    'Patient_T1': [1.418, 3.232, 0.767, 2.789, 3.268],
    'Patient_T2': [1.561, 3.222, 1.188, 2.125, 3.072]
})

# Extract row names and data for each group
row_name = data['Row']
control = data['Control']
patient_T1 = data['Patient_T1']
patient_T2 = data['Patient_T2']

# Define quantiles
quantiles = [0, 0.25, 0.5, 0.75, 1]

# Calculate quantile values for each group and column
control_quantiles = [np.quantile(control, q) for q in quantiles]
patient_T1_quantiles = [np.quantile(patient_T1, q) for q in quantiles]
patient_T2_quantiles = [np.quantile(patient_T2, q) for q in quantiles]

# Set the figure size
plt.rcParams["figure.figsize"] = [10, 7]
plt.rcParams["figure.autolayout"] = True

# Bar's width
width = 0.2

fig, ax = plt.subplots()

# Plot stacked bars with different colors for each quantile within each column
colors = ['cyan', 'blue', 'green', 'orange', 'red']
for i in range(len(quantiles)):
    ax.barh(row_name, patient_T2_quantiles[i], width, color=colors[i], label=f'Patient_T2 Q{quantiles[i]*100}')
    ax.barh(row_name, patient_T1_quantiles[i], width, left=patient_T2_quantiles[i], color=colors[i], label=f'Patient_T1 Q{quantiles[i]*100}')
    ax.barh(row_name, control_quantiles[i], width, left=np.array(patient_T1_quantiles) + np.array(patient_T2_quantiles), color=colors[i], label=f'Control Q{quantiles[i]*100}')

# Set Y-axis ticks and ticklabels
ax.set(yticks=np.arange(len(row_name)), yticklabels=row_name)

# Legend at the upper right corner
ax.legend(loc='upper right')

# Display the plot
plt.show()







import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Read the data from the file
#data = pd.read_csv("file.txt")
data = pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/log10_abundance_summary_all_groups_1_percent_abundant.txt",delimiter = '\t')

# Extract row names and data for each group
row_name = data.iloc[:, 0]
control = data.iloc[:, 1]
patient_T1 = data.iloc[:, 2]
patient_T2 = data.iloc[:, 3]

# Define quantile ranges for each group
quantile_ranges = [
    (0, 0.9),  # [0%-90%]
    (0.1, 0.8),  # [10%-80%]
    (0.3, 0.7),  # [30%-70%]
    (0.6, 0.8)   # [60%-80%]
]

# Calculate quantile values for each range and group
control_quantiles = [np.quantile(control, q_range) for q_range in quantile_ranges]
patient_T1_quantiles = [np.quantile(patient_T1, q_range) for q_range in quantile_ranges]
patient_T2_quantiles = [np.quantile(patient_T2, q_range) for q_range in quantile_ranges]

# Set the figure size
plt.rcParams["figure.figsize"] = [10, 13]
plt.rcParams["figure.autolayout"] = True

# Array for horizontal bar's position
ind = np.array(range(len(row_name)))

# Bar's width
width = 0.35

fig, ax = plt.subplots()

# Plot stacked bar plots
bottom = np.zeros(len(row_name))
for i in range(len(row_name)):
    ax.barh(ind[i], control_quantiles[0][i], width, left=bottom[i], color=f'yellow', label=f'Control {quantile_ranges[0]}')
    ax.barh(ind[i], control_quantiles[1][i], width, left=bottom[i], color=f'orange', label=f'Control {quantile_ranges[1]}')
    ax.barh(ind[i], control_quantiles[2][i], width, left=bottom[i], color=f'red', label=f'Control {quantile_ranges[2]}')
    ax.barh(ind[i], control_quantiles[3][i], width, left=bottom[i], color=f'blue', label=f'Control {quantile_ranges[3]}')

    ax.barh(ind[i], patient_T1_quantiles[0][i], width, left=bottom[i], color=f'green', label=f'Patient_T1 {quantile_ranges[0]}')
    ax.barh(ind[i], patient_T1_quantiles[1][i], width, left=bottom[i], color=f'purple', label=f'Patient_T1 {quantile_ranges[1]}')
    ax.barh(ind[i], patient_T1_quantiles[2][i], width, left=bottom[i], color=f'pink', label=f'Patient_T1 {quantile_ranges[2]}')
    ax.barh(ind[i], patient_T1_quantiles[3][i], width, left=bottom[i], color=f'brown', label=f'Patient_T1 {quantile_ranges[3]}')

    ax.barh(ind[i], patient_T2_quantiles[0][i], width, left=bottom[i], color=f'cyan', label=f'Patient_T2 {quantile_ranges[0]}')
    ax.barh(ind[i], patient_T2_quantiles[1][i], width, left=bottom[i], color=f'gray', label=f'Patient_T2 {quantile_ranges[1]}')
    ax.barh(ind[i], patient_T2_quantiles[2][i], width, left=bottom[i], color=f'magenta', label=f'Patient_T2 {quantile_ranges[2]}')
    ax.barh(ind[i], patient_T2_quantiles[3][i], width, left=bottom[i], color=f'black', label=f'Patient_T2 {quantile_ranges[3]}')

    bottom[i] += control_quantiles[0][i] + control_quantiles[1][i] + control_quantiles[2][i] + control_quantiles[3][i] \
                 + patient_T1_quantiles[0][i] + patient_T1_quantiles[1][i] + patient_T1_quantiles[2][i] + patient_T1_quantiles[3][i] \
                 + patient_T2_quantiles[0][i] + patient_T2_quantiles[1][i] + patient_T2_quantiles[2][i] + patient_T2_quantiles[3][i]

# Set Y-axis ticks and ticklabels
ax.set(yticks=ind, yticklabels=row_name, ylim=[ 2 *width - 1, len(ind)])

# Legend at the upper left corner
ax.legend(loc='upper left', bbox_to_anchor=(1,1))

plt.show()




##########


