


 ############### clean code to draw  ############

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import numpy as np
#data = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/complete_cohor_log10_scale_abundance_summary_all_groups_1_percent_abundant.txt', delimiter ='\s+')
#controls = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/log10_scaled_relative_abundance_control.txt',delimiter = '\s+',index_col=0)
#print (controls)
#patient_t1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/log10_scaled_relative_abundance_patient_T1.txt',delimiter ='\s+',index_col=0)
#patient_t2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/log10_scaled_relative_abundance_patient_T2.txt',delimiter ='\s+',index_col=0)
control = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/log10_scaled_relative_abundance_control.txt',delimiter = '\s+', index_col=0)
#print (control)
controls = control.iloc[:,1:]
print (controls)
patient_t1_ = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/log10_scaled_relative_abundance_patient_T1.txt',delimiter ='\s+', index_col=0)
patient_t2_ = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/log10_scaled_relative_abundance_patient_T2.txt',delimiter ='\s+',index_col=0)
patient_t1 = patient_t1_.iloc[:,1:]
patient_t2 = patient_t2_.iloc[:,1:]

#controls = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',delimiter = '\s+')
#patient_t1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T1.txt',delimiter ='\s+')
#patient_t2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T2.txt',delimiter ='\s+')
print (controls.head(2))


'''
data.head(10)
controls= data.iloc[0:1,1:]
print (controls)
patient_t1= data.iloc[1:2,1:]
print (patient_t1)
patient_t2= data.iloc[2:3,1:]
print (patient_t2)
'''
controls =controls.copy()
patient_t1=patient_t1.copy()
patient_t2=patient_t2.copy()

controls['Group'] = 'Control'
patient_t1['Group'] = 'Patient_T1'
patient_t2['Group'] = 'Patient_T2'

combined_data = pd.concat([controls,patient_t1,patient_t2])
#combined_data = pd.concat([controls, patient_t2])
# Melt the data to long format
melted_data = pd.melt(combined_data, id_vars=['Group'], var_name='Feature')

numeric_melted_data = melted_data[melted_data['value'].apply(pd.to_numeric, errors='coerce').notna()] # let sayyyy
#filled_data = numeric_melted_data.fillna(0)  # Fill NaN values with 0

# Set seaborn style
#g= sns.set(style='whitegrid')
g= plt.figure(figsize=(12, 12))
total_categories = len(numeric_melted_data['Feature'].unique())
max_box_width = 10  # Set your desired maximum box width here

width = max_box_width / total_categories
#g = sns.catplot(data=numeric_melted_data,x='value',y='Feature',hue='Group',kind='box',height=8,aspect=3,palette = 'bright', order=['Control', 'Patient_T1', 'Patient_T2'])
#g = sns.catplot(data=numeric_melted_data,x='value',y='Feature',hue='Group', kind="box",height=8,aspect=3,palette = 'bright', width=1.7)
g = sns.catplot(data=numeric_melted_data,x='value',y='Feature',hue='Group',height=12,aspect=1,palette = "bright", kind='box', width=width)
#g = sns.catplot(data=numeric_melted_data,x='value',y='Feature',hue='Group',height=8,aspect=3,palette = 'bright')
g.set_axis_labels('Abundance (log10-Scale)', 'Genus', fontsize = 15)
g.set(xlim=(-5,0))
#plt.title("Feature profiles")
# Show the plot
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Genus_Profiles_control_patient_T1_patient_T2.pdf")
#############

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

data = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/complete_cohor_log10_scale_abundance_summary_all_groups_1_percent_abundant.txt', delimiter ='\s+')

data.head(10)
'''
# Create a DataFrame from the given data
original_data = pd.DataFrame(data)
# Extract 'Genus' column to be used as the index
original_data.set_index('Genus', inplace=True)
# Transpose the DataFrame
transposed_data = original_data.T
# Rename the index to match the desired column names
transposed_data.reset_index(inplace=True)
transposed_data.rename(columns={'index': 'Feature'}, inplace=True)
# Display the resulting DataFrame
#print(transposed_data)

# Extract the 'Feature' column
features = transposed_data['Feature']

# Extract the 'Controls', 'Patient_T1', and 'Patient_T2' columns
controls = transposed_data[['Feature', 'Controls']]
patient_t1 = transposed_data[['Feature', 'Patient_T1']]
patient_t2 = transposed_data[['Feature', 'Patient_T2']]
'''
# Print the extracted DataFrames
#print("Controls Data:")
#print(controls)

'''
controls = pd.DataFrame((data.iloc[0,:,1]))
print(controls)
patient_t1 = pd.DataFrame(data.iloc[[0,1],:])
print("patient", patient_t1)
patient_t2 = pd.DataFrame(data.iloc[[0,2],:])
print("patient T2", patient_t2)
'''
print(data)
controls = data.iloc[0:1]
print(controls)



controls= data.iloc[0:1,1:]
print (controls)
patient_t1= data.iloc[1:2,1:]
print (patient_t1)
patient_t2= data.iloc[2:3,1:]
print (patient_t2)



patient_t1 = data.iloc[[0,1],:]
print("patient", patient_t1)
patient_t2 =data.iloc[[0,2],:]
print("patient T2", patient_t2)

controls =controls.copy()
patient_t1=patient_t1.copy()
patient_t2=patient_t2.copy()

controls['Group'] = 'Control'
patient_t1['Group'] = 'Patient_T1'
patient_t2['Group'] = 'Patient_T2'

print (controls)
'''
data_group1 = pd.DataFrame({
    'BMI': [2, 20.15, 24.71],
    'butyrate': [1.418, 3.232, 7],
    'propionate': [1.561, 3.222, 8],
    'hydroxytryptophan': [8, 2, 0.165],
    'GABA': [1.577, 1.941, 7],
    'tyramine': [2.578, 5.507, 4]
})

print ("example ",data_group1)
'''
#print("\nPatient_T1 Data:")
#print(patient_t1)

#print("\nPatient_T2 Data:")

#print(patient_t2)

print(controls)





#controls['Group'] = pd.to_numeric(controls['Genus'], errors='coerce')

print ("now", controls)

combined_data = pd.concat([controls,patient_t1,patient_t2])
#combined_data = pd.DataFrame(controls)
#combined_data= controls
#combined_data = pd.concat([controls,patient_t1])
#print ('combined data = ', combined_data)

# Melt the data to long format
melted_data = pd.melt(combined_data, id_vars=['Group'], var_name='Feature')

# Convert the 'value' column to numeric
# Filter out non-numeric rows from the 'value' column

#numeric_melted_data = melted_data[melted_data['value'].apply(pd.to_numeric, errors='coerce').notna()] # let sayyyy

#print ("metled data",numeric_melted_data)
#print("meltrd data", melted_data)

#melted_data['value'] = pd.to_numeric(melted_data['value'])
#controls['value'] = pd.to_numeric(controls['value'])
#melted_data = pd.melt(controls, id_vars=['Group'], var_name='Feature')


numeric_melted_data = melted_data[melted_data['value'].apply(pd.to_numeric, errors='coerce').notna()] # let sayyyy
# Set seaborn style
sns.set(style='whitegrid')
#plt.figure(figsize=(12, 14))

#g=sns.catplot(data=melted_data,x='Feature', y='value', hue='Group',kind='box',height=6,aspect=2,palette='bright')
#g = sns.catplot(data=numeric_melted_data,x='value',y='Feature',hue='Group',kind='box',height=8,aspect=3,palette = 'bright', order=['Control', 'Patient_T1', 'Patient_T2'])
#g = sns.catplot(data=numeric_melted_data,x='value',y='Feature',hue='Group',kind='box',height=8,aspect=3,palette = 'bright', width=0.4)

#g = sns.catplot(data=numeric_melted_data,x='value',y='Feature',hue='Group', kind="box",height=8,aspect=3,palette = 'bright', width=1.7)

#g = sns.catplot(data=numeric_melted_data,x='value',y='Feature',hue='Group', kind="box",height=8,aspect=3,palette = 'bright', width=1.7)

#g= sns.boxplot(data=numeric_melted_data, x="fare", y="deck", hue="deck", dodge=False)
g = sns.catplot(data=melted_data,x='value',y='Feature',hue='Group',height=8,aspect=3,palette = 'bright')


g.set_axis_labels('Features', 'Values')
#g.set_title("Feature profile")
plt.title("Feature profiles")
#plt.legend(title=' ')
#plt.tight_layout()

# Show the plot
plt.show()

##################### finally done ##########


'''
# Sample data
data_group1 = pd.DataFrame({
    'BMI': [2, 20.15, 24.71],
    'butyrate': [1.418, 3.232, 7],
    'propionate': [1.561, 3.222, 8],
    'hydroxytryptophan': [8, 2, 0.165],
    'GABA': [1.577, 1.941, 7],
    'tyramine': [2.578, 5.507, 4]
})

data_group2 = pd.DataFrame({
    'BMI': [22.83, 20.15, 24.71],
    'butyrate': [1.418, 3.232, 0.767],
    'propionate': [1, 3.222, 1.188],
    'hydroxytryptophan': [0.028, 0.082, 0.165],
    'GABA': [1.577, 1.941, 1.127],
    'tyramine': [2.578, 5.507, 2.401]
})

data_group3 = pd.DataFrame({
    'BMI': [22.83, 20.15, 24.71],
    'butyrate': [1.418, 3.232, 0.767],
    'propionate': [1, 3.222, 1.188],
    'hydroxytryptophan': [0.028, 0.082, 0.165],
    'GABA': [1.577, 1.941, 1.127],
    'tyramine': [2.578, 5.507, 2.401]
})

data_group1['Group'] = 'control'
data_group2['Group'] = 'patient_T1'
data_group3['Group'] = 'patient_T2'

'''


import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

#data = pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/log10_abundance_summary_all_groups_1_percent_abundant.txt",delimiter = '\t')
data = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/complete_cohor_log10_scale_abundance_summary_all_groups_1_percent_abundant.txt', delimiter ='\s+')

'''
control = pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt", delimiter = '\t')
#control = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
control.head()


patient_T1 = pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T1.txt", delimiter = '\t')
#control = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
patient_T1.head()

patient_T2 = pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T2.txt", delimiter = '\t')
#control = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
patient_T2.head()
'''




'''
data.head()

#print(data.iloc[:,0])
row_name = data.iloc[0]
#print(len(row_name))
#data_pd = data.iloc[:,1:]
#data_pd = np.quantile((data.iloc[:,1]),[0,0.25,0.5,0.75,1])
#print(data_pd)
control = pd.DataFrame((data.iloc[0:1]))
print(control)
patient_T1 = pd.DataFrame(data.iloc[[0,1],:])
#print("patient", patient_T1)
patient_T2 = pd.DataFrame(data.iloc[[0,2],:])
#print("patient T2", patient_T2)

# Adding a 'Group' column to each dataframe

control =control.copy()
patient_T1=patient_T1.copy()
patient_T2=patient_T2.copy()
'''


# Create a DataFrame from the given data
original_data = pd.DataFrame(data)
# Extract 'Genus' column to be used as the index
original_data.set_index('Genus', inplace=True)
# Transpose the DataFrame
transposed_data = original_data.T
# Rename the index to match the desired column names
transposed_data.reset_index(inplace=True)
transposed_data.rename(columns={'index': 'Feature'}, inplace=True)
# Display the resulting DataFrame
print(transposed_data)



# Extract the 'Feature' column
features = transposed_data['Feature']

# Extract the 'Controls', 'Patient_T1', and 'Patient_T2' columns
controls = transposed_data[['Feature', 'Controls']]
patient_t1 = transposed_data[['Feature', 'Patient_T1']]
patient_t2 = transposed_data[['Feature', 'Patient_T2']]

# Print the extracted DataFrames
print("Controls Data:")
print(controls)

print("\nPatient_T1 Data:")
print(patient_t1)

print("\nPatient_T2 Data:")
print(patient_t2)


'''
control = pd.DataFrame((transposed_data.iloc[0,:,1]))
print(control)
patient_T1 = transposed_data.iloc[:0,1]#pd.DataFrame(data.iloc[[0,1],:])
print("patient", patient_T1)
patient_T2 = pd.DataFrame(data.iloc[[0,2],:])
print("patient T2", patient_T2)
'''

controls =controls.copy()
patient_t1=patient_t1.copy()
patient_t2=patient_t2.copy()

controls['Group'] = 'Control'
patient_t1['Group'] = 'Patient_T1'
patient_t2['Group'] = 'Patient_T2'

'''

data_group1 = pd.DataFrame({
    'BMI': [2, 20.15, 24.71],
    'butyrate': [1.418, 3.232, 7],
    'propionate': [1.561, 3.222, 8],
    'hydroxytryptophan': [8, 2, 0.165],
    'GABA': [1.577, 1.941, 7],
    'tyramine': [2.578, 5.507, 4]
})

data_group2 = pd.DataFrame({
    'BMI': [22.83, 20.15, 24.71],
    'butyrate': [1.418, 3.232, 0.767],
    'propionate': [1, 3.222, 1.188],
    'hydroxytryptophan': [0.028, 0.082, 0.165],
    'GABA': [1.577, 1.941, 1.127],
    'tyramine': [2.578, 5.507, 2.401]
})

data_group3 = pd.DataFrame({
    'BMI': [22.83, 20.15, 24.71],
    'butyrate': [1.418, 3.232, 0.767],
    'propionate': [1, 3.222, 1.188],
    'hydroxytryptophan': [0.028, 0.082, 0.165],
    'GABA': [1.577, 1.941, 1.127],
    'tyramine': [2.578, 5.507, 2.401]
})

data_group1['Group'] = 'Group1'
data_group2['Group'] = 'Group2'
data_group3['Group'] = 'Group3'

# Concatenate dataframes
combined_data = pd.concat([data_group1, data_group2, data_group3])
'''

combined_data = pd.concat([controls,patient_t1,patient_t2])

print (combined_data)


# Melt the data to long format
melted_data = pd.melt(combined_data, id_vars=['Group'], var_name='Feature')

# Convert the 'value' column to numeric
# Filter out non-numeric rows from the 'value' column
numeric_melted_data = melted_data[melted_data['value'].apply(pd.to_numeric, errors='coerce').notna()]
#melted_data['value'] = pd.to_numeric(melted_data['value'])
# Set seaborn style
sns.set(style='whitegrid')
plt.figure(figsize=(12, 10))
'''
# Create horizontal grouped box plot
sns.boxplot(data=melted_data, y='Feature', x='value', hue='Group', width=0.6, palette='bright')
plt.xlabel("Values")
plt.ylabel("Features")
plt.title("Feature profiles")
plt.legend(title=' ')
plt.tight_layout()

# Show the plot
plt.show()
'''

g=sns.catplot(data=melted_data,x='Feature', y='value', hue='Group',kind='box',height=6,aspect=2,palette='bright')
g.set_axis_labels('Features', 'Values')
#g.set_title("Feature profile")
plt.title("Feature profiles")
plt.legend(title=' ')
plt.tight_layout()

# Show the plot
plt.show()













data_group1['Group'] = 'Group 1'
data_group2['Group'] = 'Group 2'
data_group3['Group'] = 'Group 3'

# Combine the data
combined_data = pd.concat([data_group1, data_group2, data_group3])

# List of features
features = data_group1.columns[:-1]  # Exclude the 'Group' column

# Create a facet grid of box plots
g = sns.FacetGrid(combined_data, col='Group', col_wrap=3, height=4, sharey=False)

# Map box plots to the facet grid
g.map_dataframe(sns.boxplot, x='Group', y=None, hue='Group', palette='bright', orient='h', data=combined_data[features])
g.set_axis_labels("", "Values")
g.set_titles(col_template="{col_name}")
g.despine(left=True)
g.add_legend(title='Group')
plt.tight_layout()

# Show the plots
plt.show()












# Combine all dataframes into a single dataframe
data_groups = [data_group1, data_group2, data_group3]
group_names = ['Group 1', 'Group 2', 'Group 3']

# List to store the plots
plots = []

# Loop over each feature
for feature in data_group1.columns:
    plt.figure(figsize=(8, 6))  # Adjust the figure size as needed
    sns.boxplot(data=pd.concat(data_groups), x=feature, y='Group', width=0.3, palette='bright', orient='h')
    plt.title(f'Boxplot of {feature} across Datasets')
    plt.xlabel(feature)
    plt.ylabel('Dataset')
    plt.tight_layout()

    # Add the current plot to the list
    plots.append(plt)

# Show all plots together
for plot in plots:
    plot.show()



import numpy as np
import pandas as pd

import plotnine

from plotnine import *
from plotnine import ggplot


#matplotlib.use("TkAgg")  # or use another appropriate backend

from plotnine import data
from pandas import DataFrame
diamonds = data.diamonds

diamonds["carat_c"] = pd.qcut(
    diamonds["carat"], 2, labels=["Lower carat", "Higher carat"]
)

p10 = (
    ggplot(diamonds, aes("cut", "price", fill="carat_c"))
    + geom_boxplot()
    + xlab("Diamond cut")
    + ylab("Price of diamond (USD)")
    + scale_y_continuous(breaks=np.arange(0, 20001, 2500),
                         limits=[0, 20000])
    + ggtitle("Price of diamonds by cut")
    + theme(
        legend_direction="horizontal",
        legend_box_spacing=0.4,
        axis_line=element_line(size=1, colour="black"),
        panel_grid_major=element_line(colour="#d3d3d3"),
        panel_grid_minor=element_blank(),
        panel_border=element_blank(),
        panel_background=element_blank(),
        plot_title=element_text(size=15, family="Tahoma",
                                face="bold"),
        text=element_text(family="Tahoma", size=11),
        axis_text_x=element_text(colour="black", size=10),
        axis_text_y=element_text(colour="black", size=10),
    )
    + scale_fill_brewer(type="qual", palette="Accent")
)
p10.draw()