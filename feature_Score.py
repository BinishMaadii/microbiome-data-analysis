import pandas as pd
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt
from matplotlib import cm
import numpy as np
from matplotlib.lines import Line2D

# Sample data for the first dataset...
# Sample data for the second dataset...
# ... (your data setup code)


x_pos = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')

x_neg = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T1.txt',sep='\s+')

x_pos_feature = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')

x_neg_feature = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')

# Calculate AUC scores for each feature separately for the first dataset (Control)
auc_scores_first_control = {}
for column in x_neg.columns:
    y_true_control = [0] * len(x_neg)  # Negative class
    y_true_control.extend([1] * len(x_pos))  # Positive class
    y_score_control = list(x_neg[column]) + list(x_pos[column])
    auc_scores_first_control[column] = roc_auc_score(y_true_control, y_score_control)

# Calculate AUC scores for each feature separately for the first dataset (Patient)
auc_scores_first_patient = {}
for column in x_neg_feature.columns:
    y_true_patient = [0] * len(x_neg_feature)  # Negative class
    y_true_patient.extend([1] * len(x_pos_feature))  # Positive class
    y_score_patient = list(x_neg_feature[column]) + list(x_pos_feature[column])
    auc_scores_first_patient[column] = roc_auc_score(y_true_patient, y_score_patient)

# Calculate AUC scores for each feature separately for the second dataset (Control)
auc_scores_second_control = {}
for column in x_neg.columns:
    y_true_control = [1] * len(x_pos)  # Positive class
    y_true_control.extend([0] * len(x_neg))  # Negative class
    y_score_control = list(x_pos[column]) + list(x_neg[column])
    auc_scores_second_control[column] = roc_auc_score(y_true_control, y_score_control)

# Calculate AUC scores for each feature separately for the second dataset (Patient)
auc_scores_second_patient = {}
for column in x_neg_feature.columns:
    y_true_patient = [1] * len(x_pos_feature)  # Positive class
    y_true_patient.extend([0] * len(x_neg_feature))  # Negative class
    y_score_patient = list(x_pos_feature[column]) + list(x_neg_feature[column])
    auc_scores_second_patient[column] = roc_auc_score(y_true_patient, y_score_patient)

# Create a figure with subplots for the two datasets
#fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(15, 6))
fig, axes = plt.subplots(figsize = (10,10))
# Combine AU-ROC scores and feature names for both datasets
all_auc_scores_control = {**auc_scores_first_control, **auc_scores_second_control}
all_auc_scores_patient = {**auc_scores_first_patient, **auc_scores_second_patient}
all_features = list(all_auc_scores_control.keys())

# Normalize AUC scores for colormap
min_auc = min(all_auc_scores_control.values())
max_auc = max(all_auc_scores_control.values())
norm = plt.Normalize(min_auc, max_auc)

# Create colormap
cmap = cm.get_cmap('RdYlBu')

# Plot AU-ROC scores for the combined dataset
for i, feature in enumerate(all_features):
    control_auc = (auc_scores_first_control.get(feature, 0) + auc_scores_second_control.get(feature, 0)) / 2
    patient_auc = (auc_scores_first_patient.get(feature, 0) + auc_scores_second_patient.get(feature, 0)) / 2
    #control_color = cmap(norm(control_auc))
    #patient_color = cmap(norm(patient_auc))

    #axes[0].plot(control_auc, i, marker='o', color=control_color)
    #axes[0].plot(patient_auc, i, marker='*', color=patient_color)
    axes.plot(control_auc, i, marker = 'o', color = 'red')
    axes.plot(patient_auc,i,  marker = '*', color = 'blue')
    print ("control auc", control_auc, "patient auc", patient_auc, " min auc", min_auc, "max auc", max_auc)
#    axes[1].plot(control_auc, i, marker='o', color=control_color)
#    axes[1].plot(patient_auc, i, marker='*', color=patient_color)


'''
# Set plot labels and title for each subplot
for ax in axes:
    ax.set_xlabel('AUC Score')
    ax.set_ylabel('Features')
    ax.set_yticks(np.arange(len(all_features)))
    ax.set_yticklabels(all_features)
    ax.set_xlim(min_auc, max_auc)
'''



axes.set_xlabel('AUC Score')
axes.set_ylabel('Features')
axes.set_yticks(np.arange(len(all_features)))
axes.set_yticklabels(all_features)
axes.set_xlim(min_auc, max_auc)


#axes[0].set_title('Feature AUC Scores - Control')
axes.set_title("Feature AUC Score")
#axes[1].set_title('Feature AUC Scores - Patient')

# Create colorbar
#cbar = plt.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, orientation='vertical', label='Normalized AUC Score')
#cbar.set_ticks([min_auc, max_auc])  # Adjust colorbar ticks

# Create custom legend handles and labels
control_legend = Line2D([], [], marker='o', color='red', markersize=10, label='Control')
patient_legend = Line2D([], [], marker='*', color='blue', markersize=10, label='Patient')

# Add the custom legend handles and labels to the axes
#axes[0].legend(handles=[control_legend, patient_legend], loc='upper right')
axes.legend(handles = [control_legend,patient_legend], loc = 'upper right')
#axes[1].legend(handles=[control_legend, patient_legend], loc='upper right')

plt.tight_layout()
plt.show()



############
#################





##### Done ##### above code##### Done ##### above code##### Done ##### above code##### Done ##### above code##### Done ##### above code
##### Done ##### above code##### Done ##### above code##### Done ##### above code##### Done ##### above code##### Done ##### above code


import pandas as pd
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt
from matplotlib import cm
import numpy as np

'''

# Sample data for the first dataset
x_neg = pd.DataFrame({
    'Akk': [2, 20.15, 24.71],
    'Bacteroidi': [1.418, 3.232, 7],
    'provetalla': [1.561, 3.222, 8],
    'blahblaah': [1.577, 1.941, 7],
    'blablabla': [578, 5.507, 4]

})

x_neg_feature = pd.DataFrame({
    'BMI': [2, 20.15, 24.71],
    'glotin': [1.418, 3.232, 7],
    'Thye': [1.561, 3.222, 8],
    'HMI': [8, 2, 0.165],
    'Age': [1.577, 1.941, 7],
    'Sugar': [2.578, 5.507, 4]

})

# Sample data for the second dataset
x_pos = pd.DataFrame({
    'Akk': [2, 70.15, 24.71],
    'Bacteroidi': [218, 3.232, 7],
    'provetalla': [1.561, 3.222, 8],
    'bla': [8, 2, 0.165],
    'blahblaah': [1.577, 1.941, 7],
    'blablabla': [578, 5.507, 4]
})

x_pos_feature = pd.DataFrame({
    'BMI': [2, 20.15, 24],
    'glotin': [1.418, 3.232, 7],
    'Thye': [1.561, 222, 8],
    'HMI': [8, 2, 165],
    'Age': [77, 1.941, 7],
    'Sugar': [2.578, 5.507, 4]
})

if x_pos.columns.tolist() != x_neg.columns.tolist():
    print("Columns in the datasets are not the same.")
    # Find additional columns in the longer dataset and trim them
    common_columns = set(x_pos.columns).intersection(x_neg.columns)
    extra_columns = set(x_pos.columns).difference(common_columns)
    x_pos = x_pos.drop(columns=extra_columns)
    x_neg = x_neg.drop(columns=extra_columns)

'''

x_pos = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')

x_neg = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T1.txt',sep='\s+')

x_pos_feature = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')

x_neg_feature = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')

#x_pos_feature_without_T = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')

#x_neg_feature_without_T = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')


#x_pos_feature = x_pos_feature_without_T.T
#x_neg_feature = x_neg_feature_without_T.T


'''
if len(x_pos) != len(x_neg) or len(x_pos_feature) != len(x_neg_feature):
    print("Number of samples in the datasets is not the same.")
    # Add or remove rows to match the number of samples in both positive and negative datasets
    min_samples = min(len(x_pos), len(x_pos_feature), len(x_neg), len(x_neg_feature))
    x_pos = x_pos.head(min_samples)
    x_neg = x_neg.head(min_samples)
    x_pos_feature = x_pos_feature.head(min_samples)
    x_neg_feature = x_neg_feature.head(min_samples)
'''
#print (len(x_pos), "len positive",  len(x_pos_feature), "\n", "len(neg)", len (x_neg), "len neg pos", len(x_neg_feature))
print (x_pos.shape, "len positive",  x_pos_feature.shape, "\n", "len(neg)", x_neg.shape, "len neg pos", x_neg_feature.shape)


common_features = set(x_pos.columns) & set(x_pos_feature.columns)


print (common_features)
# Calculate AUC scores for each feature separately for the first dataset
auc_scores_first = {}
for column in x_pos.columns:
    auc_scores_first[column] = roc_auc_score(y_true=[1] * len(x_pos) + [0] * len(x_pos_feature),
                                             y_score=list(x_pos[column]) + list(x_neg[column]))

# Calculate AUC scores for each feature separately for the second dataset
auc_scores_second = {}
for column in x_pos_feature.columns:
    auc_scores_second[column] = roc_auc_score(y_true=[1] * len(x_neg) + [0] * len(x_neg_feature),
                                              y_score=list(x_pos_feature[column]) + list(x_neg_feature[column]))

# Create a figure with subplots for the two datasets
#fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(15, 6))

# Normalize AUC scores for colormap for both datasets
min_auc_first = min(auc_scores_first.values())
max_auc_first = max(auc_scores_first.values())
norm_first = plt.Normalize(min_auc_first, max_auc_first)

min_auc_second = min(auc_scores_second.values())
max_auc_second = max(auc_scores_second.values())
norm_second = plt.Normalize(min_auc_second, max_auc_second)

# Create colormap for each dataset
cmap_first = cm.get_cmap('RdYlBu')
cmap_second = cm.get_cmap('RdYlBu')


# Create colormap
cmap = cm.get_cmap('RdYlBu')

# Create a figure with subplots for the two datasets
#fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(15, 6))
fig, axes = plt.subplots(figsize=(10,10))
# Plot for the first dataset
sorted_auc_scores_first = dict(sorted(auc_scores_first.items(), key=lambda item: item[1], reverse=True))
marker_styles_first = ['o', 's', '^', 'D', 'v', 'p']  # List of marker styles
colors_first = cmap(norm_first(list(sorted_auc_scores_first.values())))

for i, (feature, auc) in enumerate(sorted_auc_scores_first.items()):
    axes.plot(auc,i,marker = 'o', color = 'red', label = 'patient')

axes.set_xlabel('AUC Score')
axes.set_ylabel('Features')
axes.set_yticks(np.arange(len(sorted_auc_scores_first)))
axes.set_yticklabels(list(sorted_auc_scores_first.keys()))
axes.set_title('Feature AUC Scores - First Dataset')

# Plot for the second dataset
sorted_auc_scores_second = dict(sorted(auc_scores_second.items(), key=lambda item: item[1], reverse=True))
marker_styles_second = ['x', '+', '*', 's', 'D', 'p']  # List of marker styles
colors_second = cmap(norm_second(list(sorted_auc_scores_second.values())))

for i, (feature, auc) in enumerate(sorted_auc_scores_second.items()):

    axes.plot(auc, i, marker='*', color='blue', label = 'control')

axes.set_xlabel('AUC Score')
axes.set_ylabel('Features')
axes.set_yticks(np.arange(len(sorted_auc_scores_second)))
axes.set_yticklabels(list(sorted_auc_scores_second.keys()))
axes.set_title('Feature AUC Scores - Second Dataset')

from matplotlib.lines import Line2D

# Create custom legend handles and labels
legend_handles = [Line2D([0], [0], marker='o', color='w', markerfacecolor='red', markersize=10, label='Control'),
                  Line2D([0], [0], marker='*', color='w', markerfacecolor='blue', markersize=10, label='Patient')]

# Add the custom legend handles and labels to the axes
axes.legend(handles=legend_handles, loc='upper right')


#axes.legend()
plt.tight_layout()

plt.show()





##### Done ##### above code##### Done ##### above code##### Done ##### above code##### Done ##### above code##### Done ##### above code
##### Done ##### above code##### Done ##### above code##### Done ##### above code##### Done ##### above code##### Done ##### above code



import pandas as pd
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt
from matplotlib import cm
import numpy as np
from matplotlib.lines import Line2D
# Your code for creating DataFrames and calculating AUC scores...


# Sample data for the first dataset
x_neg = pd.DataFrame({
    'Akk': [2, 20.15, 24.71],
    'Bacteroidi': [1.418, 3.232, 7],
    'provetalla': [1.561, 3.222, 8],
    'bla': [8, 2, 0.165],
    'blahblaah': [1.577, 1.941, 7],
    'blablabla': [578, 5.507, 4]

})

x_neg_feature = pd.DataFrame({
    'BMI': [2, 20.15, 24.71],
    'glotin': [1.418, 3.232, 7],
    'Thye': [1.561, 3.222, 8],
    'HMI': [8, 2, 0.165],
    'Age': [1.577, 1.941, 7],
    'Sugar': [2.578, 5.507, 4]

})

# Sample data for the second dataset
x_pos = pd.DataFrame({
    'Akk': [2, 70.15, 24.71],
    'Bacteroidi': [218, 3.232, 7],
    'provetalla': [1.561, 3.222, 8],
    'bla': [8, 2, 0.165],
    'blahblaah': [1.577, 1.941, 7],
    'blablabla': [578, 5.507, 4]
})

x_pos_feature = pd.DataFrame({
    'BMI': [2, 20.15, 24],
    'glotin': [1.418, 3.232, 7],
    'Thye': [1.561, 222, 8],
    'HMI': [8, 2, 165],
    'Age': [77, 1.941, 7],
    'Sugar': [2.578, 5.507, 4]
})

if x_pos.columns.tolist() != x_neg.columns.tolist():
    print("Columns in the datasets are not the same.")
    # Find additional columns in the longer dataset and trim them
    common_columns = set(x_pos.columns).intersection(x_neg.columns)
    extra_columns = set(x_pos.columns).difference(common_columns)
    x_pos = x_pos.drop(columns=extra_columns)
    x_neg = x_neg.drop(columns=extra_columns)



'''
if len(x_pos) != len(x_neg) or len(x_pos_feature) != len(x_neg_feature):
    print("Number of samples in the datasets is not the same.")
    # Add or remove rows to match the number of samples in both positive and negative datasets
    min_samples = min(len(x_pos), len(x_pos_feature), len(x_neg), len(x_neg_feature))
    x_pos = x_pos.head(min_samples)
    x_neg = x_neg.head(min_samples)
    x_pos_feature = x_pos_feature.head(min_samples)
    x_neg_feature = x_neg_feature.head(min_samples)
'''

# Calculate AUC scores for each feature separately for the first dataset
auc_scores_first = {}
for column in x_pos.columns:
    auc_scores_first[column] = roc_auc_score(y_true=[1] * len(x_pos) + [0] * len(x_pos_feature),
                                             y_score=list(x_pos[column]) + list(x_neg[column]))

# Calculate AUC scores for each feature separately for the second dataset
auc_scores_second = {}
for column in x_pos_feature.columns:
    auc_scores_second[column] = roc_auc_score(y_true=[1] * len(x_neg) + [0] * len(x_neg_feature),
                                              y_score=list(x_pos_feature[column]) + list(x_neg_feature[column]))

# Create a figure with subplots for the two datasets
#fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(15, 6))
#fig,axes = plt.subplots(figsize=(10,10))
# Normalize AUC scores for colormap for both datasets
min_auc_first = min(auc_scores_first.values())
max_auc_first = max(auc_scores_first.values())
norm_first = plt.Normalize(min_auc_first, max_auc_first)

min_auc_second = min(auc_scores_second.values())
max_auc_second = max(auc_scores_second.values())
norm_second = plt.Normalize(min_auc_second, max_auc_second)

# Create colormap for each dataset
#cmap_first = cm.get_cmap('RdYlBu')
#cmap_second = cm.get_cmap('RdYlBu')


# Create a figure with subplots for the two datasets
fig, axes = plt.subplots(figsize=(10, 10))

# Combine AU-ROC scores and feature names for both datasets
all_auc_scores = {**auc_scores_first, **auc_scores_second}
all_features = list(all_auc_scores.keys())

# Normalize AUC scores for colormap
min_auc = min(all_auc_scores.values())
max_auc = max(all_auc_scores.values())
norm = plt.Normalize(min_auc, max_auc)

# Create colormap
cmap = cm.get_cmap('RdYlBu')

# Plot AU-ROC scores for the combined dataset
for i, feature in enumerate(all_features):
    auc = all_auc_scores[feature]
    color = cmap(norm(auc))
    if feature in auc_scores_first:
        color = 'red'
    else:
        color = 'blue'
    axes.plot(auc, i, marker='o', color=color, label=feature)

# Set plot labels and title
axes.set_xlabel('AUC Score')
axes.set_ylabel('Features')
axes.set_yticks(np.arange(len(all_features)))
axes.set_yticklabels(all_features)
axes.set_title('Feature AUC Scores')

from matplotlib.lines import Line2D

# Create custom legend handles and labels
legend_handles = [Line2D([0], [0], marker='o', color='w', markerfacecolor='red', markersize=10, label='Control'),
                  Line2D([0], [0], marker='*', color='w', markerfacecolor='blue', markersize=10, label='Patient')]

# Add the custom legend handles and labels to the axes
axes.legend(handles=legend_handles, loc='upper right')


# Add legend
#axes.legend()

# Create colorbar
#cbar = plt.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, orientation='vertical', label='Normalized AUC Score')
#cbar.set_ticks([min_auc, max_auc])  # Adjust colorbar ticks

plt.tight_layout()
plt.show()













############### working exmaple but with heatmap colors and not the legends

import pandas as pd
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt
from matplotlib import cm
import numpy as np

# Your code for creating DataFrames and calculating AUC scores...


# Sample data for the first dataset
x_neg = pd.DataFrame({
    'Akk': [2, 20.15, 24.71],
    'Bacteroidi': [1.418, 3.232, 7],
    'provetalla': [1.561, 3.222, 8],
    'bla': [8, 2, 0.165],
    'blahblaah': [1.577, 1.941, 7],
    'blablabla': [578, 5.507, 4]

})

x_neg_feature = pd.DataFrame({
    'BMI': [2, 20.15, 24.71],
    'glotin': [1.418, 3.232, 7],
    'Thye': [1.561, 3.222, 8],
    'HMI': [8, 2, 0.165],
    'Age': [1.577, 1.941, 7],
    'Sugar': [2.578, 5.507, 4]

})

# Sample data for the second dataset
x_pos = pd.DataFrame({
    'Akk': [2, 70.15, 24.71],
    'Bacteroidi': [218, 3.232, 7],
    'provetalla': [1.561, 3.222, 8],
    'bla': [8, 2, 0.165],
    'blahblaah': [1.577, 1.941, 7],
    'blablabla': [578, 5.507, 4]
})

x_pos_feature = pd.DataFrame({
    'BMI': [2, 20.15, 24],
    'glotin': [1.418, 3.232, 7],
    'Thye': [1.561, 222, 8],
    'HMI': [8, 2, 165],
    'Age': [77, 1.941, 7],
    'Sugar': [2.578, 5.507, 4]
})

if x_pos.columns.tolist() != x_neg.columns.tolist():
    print("Columns in the datasets are not the same.")
    # Find additional columns in the longer dataset and trim them
    common_columns = set(x_pos.columns).intersection(x_neg.columns)
    extra_columns = set(x_pos.columns).difference(common_columns)
    x_pos = x_pos.drop(columns=extra_columns)
    x_neg = x_neg.drop(columns=extra_columns)



'''
if len(x_pos) != len(x_neg) or len(x_pos_feature) != len(x_neg_feature):
    print("Number of samples in the datasets is not the same.")
    # Add or remove rows to match the number of samples in both positive and negative datasets
    min_samples = min(len(x_pos), len(x_pos_feature), len(x_neg), len(x_neg_feature))
    x_pos = x_pos.head(min_samples)
    x_neg = x_neg.head(min_samples)
    x_pos_feature = x_pos_feature.head(min_samples)
    x_neg_feature = x_neg_feature.head(min_samples)
'''

# Calculate AUC scores for each feature separately for the first dataset
auc_scores_first = {}
for column in x_pos.columns:
    auc_scores_first[column] = roc_auc_score(y_true=[1] * len(x_pos) + [0] * len(x_pos_feature),
                                             y_score=list(x_pos[column]) + list(x_neg[column]))

# Calculate AUC scores for each feature separately for the second dataset
auc_scores_second = {}
for column in x_pos_feature.columns:
    auc_scores_second[column] = roc_auc_score(y_true=[1] * len(x_neg) + [0] * len(x_neg_feature),
                                              y_score=list(x_pos_feature[column]) + list(x_neg_feature[column]))

# Create a figure with subplots for the two datasets
#fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(15, 6))
fig,axes = plt.subplots(figsize=(10,10))
# Normalize AUC scores for colormap for both datasets
min_auc_first = min(auc_scores_first.values())
max_auc_first = max(auc_scores_first.values())
norm_first = plt.Normalize(min_auc_first, max_auc_first)

min_auc_second = min(auc_scores_second.values())
max_auc_second = max(auc_scores_second.values())
norm_second = plt.Normalize(min_auc_second, max_auc_second)

# Create colormap for each dataset
cmap_first = cm.get_cmap('RdYlBu')
cmap_second = cm.get_cmap('RdYlBu')

# Create colormap
cmap = cm.get_cmap('RdYlBu')

# Create a figure with subplots for the two datasets
fig, axes = plt.subplots(figsize=(10, 10))

# Combine AU-ROC scores and feature names for both datasets
all_auc_scores = {**auc_scores_first, **auc_scores_second}
all_features = list(all_auc_scores.keys())

# Normalize AUC scores for colormap
min_auc = min(all_auc_scores.values())
max_auc = max(all_auc_scores.values())
norm = plt.Normalize(min_auc, max_auc)

# Create colormap
cmap = cm.get_cmap('RdYlBu')

# Plot AU-ROC scores for the combined dataset
for i, feature in enumerate(all_features):
    auc = all_auc_scores[feature]
    color = cmap(norm(auc))
    axes.plot(auc, i, marker='o', color=color)

# Set plot labels and title
axes.set_xlabel('AUC Score')
axes.set_ylabel('Features')
axes.set_yticks(np.arange(len(all_features)))
axes.set_yticklabels(all_features)
axes.set_title('Feature AUC Scores')

# Create colorbar
cbar = plt.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, orientation='vertical', label='Normalized AUC Score')
cbar.set_ticks([min_auc, max_auc])  # Adjust colorbar ticks

plt.tight_layout()
plt.show()

























import pandas as pd
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt
from matplotlib import cm
import numpy as np


# Sample data for the first dataset
x_neg = pd.DataFrame({
    'Akk': [2, 20.15, 24.71],
    'Bacteroidi': [1.418, 3.232, 7],
    'provetalla': [1.561, 3.222, 8],
    'bla': [8, 2, 0.165],
    'blahblaah': [1.577, 1.941, 7],
    'blablabla': [578, 5.507, 4]

})

x_neg_feature = pd.DataFrame({
    'BMI': [2, 20.15, 24.71],
    'glotin': [1.418, 3.232, 7],
    'Thye': [1.561, 3.222, 8],
    'HMI': [8, 2, 0.165],
    'Age': [1.577, 1.941, 7],
    'Sugar': [2.578, 5.507, 4]

})

# Sample data for the second dataset
x_pos = pd.DataFrame({
    'Akk': [2, 70.15, 24.71],
    'Bacteroidi': [218, 3.232, 7],
    'provetalla': [1.561, 3.222, 8],
    'bla': [8, 2, 0.165],
    'blahblaah': [1.577, 1.941, 7],
    'blablabla': [578, 5.507, 4]
})

x_pos_feature = pd.DataFrame({
    'BMI': [2, 20.15, 24],
    'glotin': [1.418, 3.232, 7],
    'Thye': [1.561, 222, 8],
    'HMI': [8, 2, 165],
    'Age': [77, 1.941, 7],
    'Sugar': [2.578, 5.507, 4]
})

if x_pos.columns.tolist() != x_neg.columns.tolist():
    print("Columns in the datasets are not the same.")
    # Find additional columns in the longer dataset and trim them
    common_columns = set(x_pos.columns).intersection(x_neg.columns)
    extra_columns = set(x_pos.columns).difference(common_columns)
    x_pos = x_pos.drop(columns=extra_columns)
    x_neg = x_neg.drop(columns=extra_columns)



'''
if len(x_pos) != len(x_neg) or len(x_pos_feature) != len(x_neg_feature):
    print("Number of samples in the datasets is not the same.")
    # Add or remove rows to match the number of samples in both positive and negative datasets
    min_samples = min(len(x_pos), len(x_pos_feature), len(x_neg), len(x_neg_feature))
    x_pos = x_pos.head(min_samples)
    x_neg = x_neg.head(min_samples)
    x_pos_feature = x_pos_feature.head(min_samples)
    x_neg_feature = x_neg_feature.head(min_samples)
'''

# Calculate AUC scores for each feature separately for the first dataset
auc_scores_first = {}
for column in x_pos.columns:
    auc_scores_first[column] = roc_auc_score(y_true=[1] * len(x_pos) + [0] * len(x_pos_feature),
                                             y_score=list(x_pos[column]) + list(x_neg[column]))

# Calculate AUC scores for each feature separately for the second dataset
auc_scores_second = {}
for column in x_pos_feature.columns:
    auc_scores_second[column] = roc_auc_score(y_true=[1] * len(x_neg) + [0] * len(x_neg_feature),
                                              y_score=list(x_pos_feature[column]) + list(x_neg_feature[column]))



# Create a figure with subplots for the two datasets
#fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(15, 6))
fig,axes = plt.subplots(figsize=(10,10))
# Normalize AUC scores for colormap for both datasets
min_auc_first = min(auc_scores_first.values())
max_auc_first = max(auc_scores_first.values())
norm_first = plt.Normalize(min_auc_first, max_auc_first)

min_auc_second = min(auc_scores_second.values())
max_auc_second = max(auc_scores_second.values())
norm_second = plt.Normalize(min_auc_second, max_auc_second)

# Create colormap for each dataset
cmap_first = cm.get_cmap('RdYlBu')
cmap_second = cm.get_cmap('RdYlBu')


# Create colormap
cmap = cm.get_cmap('RdYlBu')

# Create a figure with subplots for the two datasets
fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(15, 6))

# Plot for the first dataset
sorted_auc_scores_first = dict(sorted(auc_scores_first.items(), key=lambda item: item[1], reverse=True))
marker_styles_first = ['o', 's', '^', 'D', 'v', 'p']  # List of marker styles
colors_first = cmap(norm_first(list(sorted_auc_scores_first.values())))

for i, (feature, auc) in enumerate(sorted_auc_scores_first.items()):
    axes.plot(auc, i, marker='o', color='red')

axes.set_xlabel('AUC Score')
axes.set_ylabel('Features')
axes.set_yticks(np.arange(len(sorted_auc_scores_first)))
axes.set_yticklabels(list(sorted_auc_scores_first.keys()))
axes.set_title('Feature AUC Scores - First Dataset')
plt.colorbar(cm.ScalarMappable(norm=norm_first, cmap=cmap), ax=axes, orientation='vertical', label='Normalized AUC Score')

# Plot for the second dataset
sorted_auc_scores_second = dict(sorted(auc_scores_second.items(), key=lambda item: item[1], reverse=True))
marker_styles_second = ['x', '+', '*', 's', 'D', 'p']  # List of marker styles
colors_second = cmap(norm_second(list(sorted_auc_scores_second.values())))

for i, (feature, auc) in enumerate(sorted_auc_scores_second.items()):
    axes.plot(auc, i, marker='*', color='blue')

axes.set_xlabel('AUC Score')
axes.set_ylabel('Features')
axes.set_yticks(np.arange(len(sorted_auc_scores_second)))
axes.set_yticklabels(list(sorted_auc_scores_second.keys()))
axes.set_title('Feature AUC Scores - Second Dataset')
plt.colorbar(cm.ScalarMappable(norm=norm_second, cmap=cmap), ax=axes, orientation='vertical', label='Normalized AUC Score')

plt.tight_layout()
plt.show()










import pandas as pd
from sklearn.metrics import roc_auc_score

control = pd.DataFrame({
    'Akk': [2, 20.15, 24.71],
    'Bacteroidi': [1.418, 3.232, 7],
    'provetalla': [1.561, 3.222, 8],
    'bla': [8, 2, 0.165],
    'blahblaah': [1.577, 1.941, 7],
    'blablabla': [2.578, 5.507, 4]
})

patient = pd.DataFrame({
    'Akk': [2, 70.15, 24.71],
    'Bacteroidi': [218, 3.232, 7],
    'provetalla': [1.561, 3.222, 8],
    'bla': [8, 2, 0.165],
    'blahblaah': [1.577, 1.941, 7],
    'blablabla': [578, 5.507, 4]
})

# Combine both datasets
combined_data = pd.concat([control, patient], ignore_index=True)

# Create target labels
target = [0] * len(control) + [1] * len(patient)

# Calculate AU-ROC for each feature
auc_scores = {}
for feature in combined_data.columns:
    auc_scores[feature] = roc_auc_score(target, combined_data[feature])

# Print AU-ROC scores
for feature, auc in auc_scores.items():
    print(f'Feature: {feature}, AU-ROC Score: {auc:.2f}')




import pandas as pd

'''
control = pd.DataFrame({
    'Akk': [2, 20.15, 24.71],
    'Bacteroidi': [1.418, 3.232, 7],
    'provetalla': [1.561, 3.222, 8],
    'bla': [8, 2, 0.165],
    'blahblaah': [1.577, 1.941, 7],
    'blablabla': [2.578, 5.507, 4]
})

patient = pd.DataFrame({
    'Akk': [2, 70.15, 24.71],
    'Bacteroidi': [218, 3.232, 7],
    'provetalla': [1.561, 3.222, 8],
    'bla': [8, 2, 0.165],
    'blahblaah': [1.577, 1.941, 7],
    'blablabla': [578, 5.507, 4]
})
'''


control = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')

patient = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T1.txt',sep='\s+')

x_pos = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')

x_neg = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T1.txt',sep='\s+')

x_pos_feature = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')

x_neg_feature = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')



from sklearn.feature_selection import mutual_info_classif

X = pd.concat([control, patient], ignore_index=True)  # Combine both datasets
y = ['Control'] * len(control) + ['Patient'] * len(patient)  # Target variable

feature_scores = mutual_info_classif(X, y)


import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))
plt.bar(X.columns, feature_scores)
plt.xlabel('Features')
plt.ylabel('Feature Importance (Mutual Information)')
plt.title('Feature Importance Scores')
plt.xticks(rotation=45)
plt.show()



from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
threshold = 0.00
# Select features with high scores
selected_features = X.columns[feature_scores > threshold]

X_selected = X[selected_features]

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_selected, y, test_size=0.2, random_state=42)

# Train a logistic regression model
model = LogisticRegression()
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, predictions)
print(f'Accuracy: {accuracy:.2f}')
