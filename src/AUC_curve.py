import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
import pandas as pd
# Assuming x_pos and x_neg are your DataFrames


x_neg = pd.DataFrame({
    'Akk': [2, 20.15, 24.71],
    'Bacteroidi': [1.418, 3.232, 7],
    'provetalla': [1.561, 3.222, 8],
    'bla': [8, 2, 0.165],
    'blahblaah': [1.577, 1.941, 7],
    'blablabla': [2.578, 5.507, 4]
})


x_pos = pd.DataFrame({
    'Akk': [2, 70.15, 24.71],
    'Bacteroidi': [218, 3.232, 7],
    'provetalla': [1.561, 3.222, 8],
    'bla': [8, 2, 0.165],
    'blahblaah': [1.577, 1.941, 7],
    'blablabla': [578, 5.507, 4]
})

y_true = np.concatenate((np.ones(len(x_pos)), np.zeros(len(x_neg))))

# Combine y_score arrays for positive and negative datasets for each feature
y_score = []
for column in x_pos.columns:
    y_score.extend(list(x_pos[column]) + list(x_neg[column]))

# Calculate AUC scores
auc_scores = {}
for column in x_pos.columns:
    auc_scores[column] = roc_auc_score(y_true, y_score)

# Plot AUC scores
fig, ax = plt.subplots(figsize=(8, 6))
sorted_auc_scores = dict(sorted(auc_scores.items(), key=lambda item: item[1], reverse=True))

ax.barh(list(sorted_auc_scores.keys()), list(sorted_auc_scores.values()), color='blue')
ax.set_xlabel('AUC Score')
ax.set_title('Feature AUC Scores')
plt.tight_layout()
plt.show()












# Combine y_true arrays for positive and negative datasets
y_true = np.concatenate((np.ones(len(x_pos)), np.zeros(len(x_neg))))

# Combine y_score arrays for positive and negative datasets
y_score = np.concatenate((x_pos.values.flatten(), x_neg.values.flatten()))

# Calculate AUC scores
auc_scores = {}
for column in x_pos.columns:
    auc_scores[column] = roc_auc_score(y_true, y_score)

# Plot AUC scores
fig, ax = plt.subplots(figsize=(8, 6))
sorted_auc_scores = dict(sorted(auc_scores.items(), key=lambda item: item[1], reverse=True))

ax.barh(list(sorted_auc_scores.keys()), list(sorted_auc_scores.values()), color='blue')
ax.set_xlabel('AUC Score')
ax.set_title('Feature AUC Scores')
plt.tight_layout()
plt.show()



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
    'bla': [8, 2, 0.165],
    'blahblaah': [1.577, 1.941, 7],
    'blablabla': [2.578, 5.507, 4]
})

x_neg_feature = pd.DataFrame({
    'Akk': [2, 20.15, 24.71],
    'Bacteroidi': [1.418, 3.232, 7],
    'provetalla': [1.561, 3.222, 8],
    'bla': [8, 2, 0.165],
    'blahblaah': [1.577, 1.941, 7],
    'blablabla': [2.578, 5.507, 4]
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
    'Akk': [2, 20.15, 24],
    'Bacteroidi': [1.418, 3.232, 7],
    'provetalla': [1.561, 222, 8],
    'bla': [8, 2, 165],
    'blahblaah': [77, 1.941, 7],
    'blablabla': [2.578, 5.507, 4]
}) 

'''

x_pos = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')

x_neg = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T1.txt',sep='\s+')

x_pos_feature = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')

x_neg_feature = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')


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

# Create a figure for the plot
fig, ax = plt.subplots(figsize=(10, 6))

# Combine AUC scores and marker styles for both datasets
auc_scores_combined = {**auc_scores_first, **auc_scores_second}
marker_styles = ['o', 's', '^', 'D', 'v', 'p', 'x', '+', '*', 's', 'D', 'p']  # List of marker styles

# Normalize AUC scores for colormap
min_auc_combined = min(auc_scores_combined.values())
max_auc_combined = max(auc_scores_combined.values())
norm_combined = plt.Normalize(min_auc_combined, max_auc_combined)

# Create colormap
cmap = cm.get_cmap('RdYlBu')

# Plot the AUC scores for both datasets
for i, (feature, auc) in enumerate(auc_scores_combined.items()):
    dataset_idx = 0 if feature in auc_scores_first else 1
    color = cmap(norm_combined(auc))
    marker = marker_styles[i % len(marker_styles)]

    ax.scatter(auc, i, marker=marker, color=color, label='Control' if dataset_idx == 0 else 'Patient')

ax.set_xlabel('AUC Score')
ax.set_ylabel('Features')
ax.set_yticks(np.arange(len(auc_scores_combined)))
ax.set_yticklabels(list(auc_scores_combined.keys()))
ax.set_title('Feature AUC Scores')
plt.colorbar(cm.ScalarMappable(norm=norm_combined, cmap=cmap), ax=ax, orientation='vertical',
             label='Normalized AUC Score')

# Add legend
ax.legend()

plt.tight_layout()
plt.show()






############## I removed the belower part of data to make sure the lenght is equal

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
    axes[0].plot(auc, i, marker=marker_styles_first[i % len(marker_styles_first)], color='red')

axes[0].set_xlabel('AUC Score')
axes[0].set_ylabel('Features')
axes[0].set_yticks(np.arange(len(sorted_auc_scores_first)))
axes[0].set_yticklabels(list(sorted_auc_scores_first.keys()))
axes[0].set_title('Feature AUC Scores - First Dataset')
plt.colorbar(cm.ScalarMappable(norm=norm_first, cmap=cmap), ax=axes[0], orientation='vertical', label='Normalized AUC Score')

# Plot for the second dataset
sorted_auc_scores_second = dict(sorted(auc_scores_second.items(), key=lambda item: item[1], reverse=True))
marker_styles_second = ['x', '+', '*', 's', 'D', 'p']  # List of marker styles
colors_second = cmap(norm_second(list(sorted_auc_scores_second.values())))

for i, (feature, auc) in enumerate(sorted_auc_scores_second.items()):
    axes[0].plot(auc, i, marker=marker_styles_second[i % len(marker_styles_second)], color='blue')

axes[0].set_xlabel('AUC Score')
axes[0].set_ylabel('Features')
axes[0].set_yticks(np.arange(len(sorted_auc_scores_second)))
axes[0].set_yticklabels(list(sorted_auc_scores_second.keys()))
axes[0].set_title('Feature AUC Scores - Second Dataset')
plt.colorbar(cm.ScalarMappable(norm=norm_second, cmap=cmap), ax=axes[0], orientation='vertical', label='Normalized AUC Score')

plt.tight_layout()
plt.show()


##### Done ##### above code









# Plot for the first dataset
sorted_auc_scores_first = dict(sorted(auc_scores_first.items(), key=lambda item: item[1], reverse=True))
print(sorted_auc_scores_first)
colors_first = cmap_first(norm_first(list(sorted_auc_scores_first.values())))

bars_first = axes[0].barh(list(sorted_auc_scores_first.keys()), sorted_auc_scores_first.values(), color=colors_first)
axes[0].set_xlabel('AUC Score')
axes[0].set_ylabel('Features')
axes[0].set_title('Feature AUC Scores - First Dataset')
plt.colorbar(cm.ScalarMappable(norm=norm_first, cmap=cmap_first), ax=axes[0], orientation='vertical', label='Normalized AUC Score')

# Plot for the second dataset
sorted_auc_scores_second = dict(sorted(auc_scores_second.items(), key=lambda item: item[1], reverse=True))
colors_second = cmap_second(norm_second(list(sorted_auc_scores_second.values())))

bars_second = axes[1].barh(list(sorted_auc_scores_second.keys()), sorted_auc_scores_second.values(), color=colors_second)
axes[1].set_xlabel('AUC Score')
axes[1].set_ylabel('Features')
axes[1].set_title('Feature AUC Scores - Second Dataset')
plt.colorbar(cm.ScalarMappable(norm=norm_second, cmap=cmap_second), ax=axes[1], orientation='vertical', label='Normalized AUC Score')

plt.tight_layout()
plt.show()






import pandas as pd
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt
from matplotlib import cm

# Sample data for the first dataset
x_neg = pd.DataFrame({
    'Akk': [2, 20.15, 24.71],
    'Bacteroidi': [1.418, 3.232, 7],
    'provetalla': [1.561, 3.222, 8],
    'bla': [8, 2, 0.165],
    'blahblaah': [1.577, 1.941, 7],
    'blablabla': [2.578, 5.507, 4]
})

x_neg_feature = pd.DataFrame({
    'Akk': [2, 20.15, 24.71],
    'Bacteroidi': [1.418, 3.232, 7],
    'provetalla': [1.561, 3.222, 8],
    'bla': [8, 2, 0.165],
    'blahblaah': [1.577, 1.941, 7],
    'blablabla': [2.578, 5.507, 4]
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
    'Akk': [2, 20.15, 24],
    'Bacteroidi': [1.418, 3.232, 7],
    'provetalla': [1.561, 222, 8],
    'bla': [8, 2, 165],
    'blahblaah': [77, 1.941, 7],
    'blablabla': [2.578, 5.507, 4]
})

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

# Normalize AUC scores for colormap for both datasets
min_auc_first = min(auc_scores_first.values())
max_auc_first = max(auc_scores_first.values())
norm_first = plt.Normalize(min_auc_first, max_auc_first)

min_auc_second = min(auc_scores_second.values())
max_auc_second = max(auc_scores_second.values())
norm_second = plt.Normalize(min_auc_second, max_auc_second)

# Create colormap
cmap = cm.get_cmap('RdYlBu')

# Create a figure with subplots for the two datasets
fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(15, 6))

# Plot for the first dataset
sorted_auc_scores_first = dict(sorted(auc_scores_first.items(), key=lambda item: item[1], reverse=True))
colors_first = cmap(norm_first(list(sorted_auc_scores_first.values())))

bars_first = axes[0].barh(list(sorted_auc_scores_first.keys()), sorted_auc_scores_first.values(), color=colors_first)
axes[0].set_xlabel('AUC Score')
axes[0].set_ylabel('Features')
axes[0].set_title('Feature AUC Scores - First Dataset')
plt.colorbar(cmap, ax=axes[0], orientation='vertical', label='Normalized AUC Score')

# Plot for the second dataset
sorted_auc_scores_second = dict(sorted(auc_scores_second.items(), key=lambda item: item[1], reverse=True))
colors_second = cmap(norm_second(list(sorted_auc_scores_second.values())))

bars_second = axes[1].barh(list(sorted_auc_scores_second.keys()), sorted_auc_scores_second.values(), color=colors_second)
axes[1].set_xlabel('AUC Score')
axes[1].set_ylabel('Features')
axes[1].set_title('Feature AUC Scores - Second Dataset')
plt.colorbar(cmap, ax=axes[1], orientation='vertical', label='Normalized AUC Score')

plt.tight_layout()
plt.show()





import pandas as pd
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt
from matplotlib import cm

# Sample data for the first dataset
x_neg = pd.DataFrame({
    'Akk': [2, 20.15, 24.71],
    'Bacteroidi': [1.418, 3.232, 7],
    'provetalla': [1.561, 3.222, 8],
    'bla': [8, 2, 0.165],
    'blahblaah': [1.577, 1.941, 7],
    'blablabla': [2.578, 5.507, 4]
})

x_neg_feature = pd.DataFrame({
    'Akk': [2, 20.15, 24.71],
    'Bacteroidi': [1.418, 3.232, 7],
    'provetalla': [1.561, 3.222, 8],
    'bla': [8, 2, 0.165],
    'blahblaah': [1.577, 1.941, 7],
    'blablabla': [2.578, 5.507, 4]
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
    'Akk': [2, 20.15, 24],
    'Bacteroidi': [1.418, 3.232, 7],
    'provetalla': [1.561, 222, 8],
    'bla': [8, 2, 165],
    'blahblaah': [77, 1.941, 7],
    'blablabla': [2.578, 5.507, 4]
})

# Calculate AUC scores for each feature separately for the first dataset
auc_scores_first = {}
for column in x_pos.columns:
    auc_scores_first[column] = roc_auc_score(y_true=[1] * len(x_pos) + [0] * len(x_neg),
                                             y_score=list(x_pos[column]) + list(x_neg[column]))

# Calculate AUC scores for each feature separately for the second dataset
auc_scores_second = {}
for column in x_pos_feature.columns:
    auc_scores_second[column] = roc_auc_score(y_true=[1] * len(x_pos_feature) + [0] * len(x_neg_feature),
                                              y_score=list(x_pos_feature[column]) + list(x_neg_feature[column]))

# Normalize AUC scores for colormap for both datasets
min_auc_first = min(auc_scores_first.values())
max_auc_first = max(auc_scores_first.values())
norm_first = plt.Normalize(min_auc_first, max_auc_first)

min_auc_second = min(auc_scores_second.values())
max_auc_second = max(auc_scores_second.values())
norm_second = plt.Normalize(min_auc_second, max_auc_second)

# Create colormap
cmap = cm.get_cmap('RdYlBu')

# Create a figure with subplots for the two datasets
fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(15, 6))

# Plot for the first dataset
sorted_auc_scores_first = dict(sorted(auc_scores_first.items(), key=lambda item: item[1], reverse=True))
colors_first = cmap(norm_first(list(sorted_auc_scores_first.values())))

bars_first = axes[0].barh(list(sorted_auc_scores_first.keys()), sorted_auc_scores_first.values(), color=colors_first)
axes[0].set_xlabel('AUC Score')
axes[0].set_ylabel('Features')
axes[0].set_title('Feature AUC Scores - First Dataset')
plt.colorbar(cmap, ax=axes[0], orientation='vertical', label='Normalized AUC Score')

# Plot for the second dataset
sorted_auc_scores_second = dict(sorted(auc_scores_second.items(), key=lambda item: item[1], reverse=True))
colors_second = cmap(norm_second(list(sorted_auc_scores_second.values())))

bars_second = axes[1].barh(list(sorted_auc_scores_second.keys()), sorted_auc_scores_second.values(), color=colors_second)
axes[1].set_xlabel('AUC Score')
axes[1].set_ylabel('Features')
axes[1].set_title('Feature AUC Scores - Second Dataset')
plt.colorbar(cmap, ax=axes[1], orientation='vertical', label='Normalized AUC Score')





'''
# Plot for the first dataset
sorted_auc_scores_first = dict(sorted(auc_scores_first.items(), key=lambda item: item[1], reverse=True))
cmap_first = cm.ScalarMappable(cmap=cmap, norm=norm_first)
cmap_first.set_array([])

bars_first = axes[0].barh(list(sorted_auc_scores_first.keys()), sorted_auc_scores_first.values(), color=cmap_first(norm_first(list(sorted_auc_scores_first.values()))))
axes[0].set_xlabel('AUC Score')
axes[0].set_ylabel('Features')
axes[0].set_title('Feature AUC Scores - First Dataset')
plt.colorbar(cmap_first, ax=axes[0], orientation='vertical', label='Normalized AUC Score')

# Plot for the second dataset
sorted_auc_scores_second = dict(sorted(auc_scores_second.items(), key=lambda item: item[1], reverse=True))
cmap_second = cm.ScalarMappable(cmap=cmap, norm=norm_second)
cmap_second.set_array([])

bars_second = axes[1].barh(list(sorted_auc_scores_second.keys()), sorted_auc_scores_second.values(), color=cmap_second(norm_second(list(sorted_auc_scores_second.values()))))
axes[1].set_xlabel('AUC Score')
axes[1].set_ylabel('Features')
axes[1].set_title('Feature AUC Scores - Second Dataset')
plt.colorbar(cmap_second, ax=axes[1], orientation='vertical', label='Normalized AUC Score')
'''
plt.tight_layout()
plt.show()






import pandas as pd
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt
from matplotlib import cm

# Sample data for the first dataset
x_neg = pd.DataFrame({
    'Akk': [2, 20.15, 24.71],
    'Bacteroidi': [1.418, 3.232, 7],
    'provetalla': [1.561, 3.222, 8],
    'bla': [8, 2, 0.165],
    'blahblaah': [1.577, 1.941, 7],
    'blablabla': [2.578, 5.507, 4]
})

x_pos = pd.DataFrame({
    'Akk': [2, 70.15, 24.71],
    'Bacteroidi': [218, 3.232, 7],
    'provetalla': [1.561, 3.222, 8],
    'bla': [8, 2, 0.165],
    'blahblaah': [1.577, 1.941, 7],
    'blablabla': [578, 5.507, 4]
})

# Calculate AUC scores for each feature separately for the first dataset
auc_scores_pos_first = {}
for column in x_pos.columns:
    auc_scores_pos_first[column] = roc_auc_score(y_true=[1] * len(x_pos),
                                                  y_score=list(x_pos[column]))

auc_scores_neg_first = {}
for column in x_neg.columns:
    auc_scores_neg_first[column] = roc_auc_score(y_true=[0] * len(x_neg),
                                                  y_score=list(x_neg[column]))

# Combine AUC scores from pos and neg dictionaries for the first dataset
auc_scores_combined_first = {**auc_scores_pos_first, **auc_scores_neg_first}

# Sample data for the second dataset
x_neg_feature = pd.DataFrame({
    'Akk': [2, 20.15, 24.71],
    'Bacteroidi': [1.418, 3.232, 7],
    'provetalla': [1.561, 3.222, 8],
    'bla': [8, 2, 0.165],
    'blahblaah': [1.577, 1.941, 7],
    'blablabla': [2.578, 5.507, 4]
})

x_pos_feature = pd.DataFrame({
    'Akk': [2, 20.15, 24],
    'Bacteroidi': [1.418, 3.232, 7],
    'provetalla': [1.561, 222, 8],
    'bla': [8, 2, 165],
    'blahblaah': [77, 1.941, 7],
    'blablabla': [2.578, 5.507, 4]
})

# Calculate AUC scores for each feature separately for the second dataset
auc_scores_pos_second = {}
for column in x_pos_feature.columns:
    auc_scores_pos_second[column] = roc_auc_score(y_true=[1] * len(x_pos_feature),
                                                   y_score=list(x_pos_feature[column]))

auc_scores_neg_second = {}
for column in x_neg_feature.columns:
    auc_scores_neg_second[column] = roc_auc_score(y_true=[0] * len(x_neg_feature),
                                                   y_score=list(x_neg_feature[column]))

# Combine AUC scores from pos and neg dictionaries for the second dataset
auc_scores_combined_second = {**auc_scores_pos_second, **auc_scores_neg_second}

# Create colormap
cmap = cm.get_cmap('RdYlBu')

# Create a figure with subplots for the two datasets
fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(15, 6))

# Plot for the first dataset
sorted_auc_scores_combined_first = dict(sorted(auc_scores_combined_first.items(), key=lambda item: item[1], reverse=True))
norm_first = plt.Normalize(min(sorted_auc_scores_combined_first.values()), max(sorted_auc_scores_combined_first.values()))
cmap_first = cm.ScalarMappable(cmap=cmap, norm=norm_first)
cmap_first.set_array([])

bars_first = axes[0].barh(list(sorted_auc_scores_combined_first.keys()), sorted_auc_scores_combined_first.values(), color=cmap_first(norm_first(list(sorted_auc_scores_combined_first.values()))))
axes[0].set_xlabel('AUC Score')
axes[0].set_ylabel('Features')
axes[0].set_title('Feature AUC Scores - First Dataset')
plt.colorbar(cmap_first, ax=axes[0], orientation='vertical', label='Normalized AUC Score')

# Plot for the second dataset
sorted_auc_scores_combined_second = dict(sorted(auc_scores_combined_second.items(), key=lambda item: item[1], reverse=True))
norm_second = plt.Normalize(min(sorted_auc_scores_combined_second.values()), max(sorted_auc_scores_combined_second.values()))
cmap_second = cm.ScalarMappable(cmap=cmap, norm=norm_second)
cmap_second.set_array([])

bars_second = axes[1].barh(list(sorted_auc_scores_combined_second.keys()), sorted_auc_scores_combined_second.values(), color=cmap_second(norm_second(list(sorted_auc_scores_combined_second.values()))))
axes[1].set_xlabel('AUC Score')
axes[1].set_ylabel('Features')
axes[1].set_title('Feature AUC Scores - Second Dataset')
plt.colorbar(cmap_second, ax=axes[1], orientation='vertical', label='Normalized AUC Score')

plt.tight_layout()
plt.show()



######### Does the job but include only one data ####



import pandas as pd
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt
from matplotlib import cm

# Sample data
x_neg = pd.DataFrame({
    'Akk': [2, 20.15, 24.71],
    'Bacteroidi': [1.418, 3.232, 7],
    'provetalla': [1.561, 3.222, 8],
    'bla': [8, 2, 0.165],
    'blahblaah': [1.577, 1.941, 7],
    'blablabla': [2.578, 5.507, 4]
})


'''
x_neg_feature = pd.DataFrame({
    'Akk': [2, 20.15, 24.71],
    'Bacteroidi': [1.418, 3.232, 7],
    'provetalla': [1.561, 3.222, 8],
    'bla': [8, 2, 0.165],
    'blahblaah': [1.577, 1.941, 7],
    'blablabla': [2.578, 5.507, 4]
})

'''

x_pos = pd.DataFrame({
    'Akk': [2, 70.15, 24.71],
    'Bacteroidi': [218, 3.232, 7],
    'provetalla': [1.561, 3.222, 8],
    'bla': [8, 2, 0.165],
    'blahblaah': [1.577, 1.941, 7],
    'blablabla': [578, 5.507, 4]
})

'''

x_pos_feature = pd.DataFrame({
    'Akk': [2, 20.15, 24],
    'Bacteroidi': [1.418, 3.232, 7],
    'provetalla': [1.561, 222, 8],
    'bla': [8, 2, 165],
    'blahblaah': [77, 1.941, 7],
    'blablabla': [2.578, 5.507, 4]
})
'''

# Calculate AUC scores for each feature separately for x_pos and x_neg
auc_scores = {}
for column in x_pos.columns:
    auc_scores[column] = roc_auc_score(y_true=[1] * len(x_pos) + [0] * len(x_neg),
                                       y_score=list(x_pos[column]) + list(x_neg[column]))

# Sort the AUC scores dictionary by values
sorted_auc_scores = dict(sorted(auc_scores.items(), key=lambda item: item[1], reverse=True))

# Normalize AUC scores for colormap
min_auc = min(sorted_auc_scores.values())
max_auc = max(sorted_auc_scores.values())
norm = plt.Normalize(min_auc, max_auc)

# Create colormap
cmap = cm.get_cmap('RdYlBu')

# Create a horizontal bar plot of AUC scores with feature labels and colors based on colormap
plt.figure(figsize=(10, 6))
bars = plt.barh(list(sorted_auc_scores.keys()), sorted_auc_scores.values(), color=cmap(norm(list(sorted_auc_scores.values()))))
plt.xlabel('AUC Score')
plt.ylabel('Features')
plt.title('Feature AUC Scores')

# Create a colorbar for reference
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
plt.colorbar(sm, orientation='vertical', label='Normalized AUC Score')

plt.tight_layout()
plt.show()





import pandas as pd
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt

# Sample data
x_neg = pd.DataFrame({
    'Akk': [2, 20.15, 24.71],
    'Bacteroidi': [1.418, 3.232, 7],
    'provetalla': [1.561, 3.222, 8],
    'bla': [8, 2, 0.165],
    'blahblaah': [1.577, 1.941, 7],
    'blablabla': [2.578, 5.507, 4]
})

x_pos = pd.DataFrame({
    'Akk': [2, 20.15, 24.71],
    'Bacteroidi': [1.418, 3.232, 7],
    'provetalla': [1.561, 3.222, 8],
    'bla': [8, 2, 0.165],
    'blahblaah': [1.577, 1.941, 7],
    'blablabla': [2.578, 5.507, 4]
})

# Calculate AUC scores for each feature separately for x_pos and x_neg
auc_scores_pos = {}
for column in x_pos.columns:
    auc_scores_pos[column] = roc_auc_score(y_true=[1] * len(x_pos),
                                           y_score=list(x_pos[column]))

auc_scores_neg = {}
for column in x_neg.columns:
    auc_scores_neg[column] = roc_auc_score(y_true=[0] * len(x_neg),
                                           y_score=list(x_neg[column]))

# Combine AUC scores from pos and neg dictionaries
auc_scores_combined = {**auc_scores_pos, **auc_scores_neg}

# Sort the combined AUC scores dictionary by values
sorted_auc_scores_combined = dict(sorted(auc_scores_combined.items(), key=lambda item: item[1], reverse=True))

# Create a horizontal bar plot of combined AUC scores with feature labels and different colors for pos and neg
plt.figure(figsize=(10, 6))
plt.barh(list(sorted_auc_scores_combined.keys()), sorted_auc_scores_combined.values(), color=['blue' if k in auc_scores_pos else 'orange' for k in sorted_auc_scores_combined.keys()])
plt.xlabel('AUC Score')
plt.ylabel('Features')
plt.title('Feature AUC Scores')
plt.tight_layout()
plt.show()



import pandas as pd
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt

# Sample data
x_neg = pd.DataFrame({
    'Akk': [2, 20.15, 24.71],
    'Bacteroidi': [1.418, 3.232, 7],
    'provetalla': [1.561, 3.222, 8],
    'bla': [8, 2, 0.165],
    'blahblaah': [1.577, 1.941, 7],
    'blablabla': [2.578, 5.507, 4]
})

x_pos = pd.DataFrame({
    'Akk': [2, 20.15, 24.71],
    'Bacteroidi': [1.418, 3.232, 7],
    'provetalla': [1.561, 3.222, 8],
    'bla': [8, 2, 0.165],
    'blahblaah': [1.577, 1.941, 7],
    'blablabla': [2.578, 5.507, 4]
})

# Calculate AUC scores for each feature separately for x_pos and x_neg
auc_scores_pos = {}
for column in x_pos.columns:
    auc_scores_pos[column] = roc_auc_score(y_true=[1] * len(x_pos),
                                           y_score=list(x_pos[column]))

auc_scores_neg = {}
for column in x_neg.columns:
    auc_scores_neg[column] = roc_auc_score(y_true=[0] * len(x_neg),
                                           y_score=list(x_neg[column]))

# Sort the AUC scores dictionaries by values
sorted_auc_scores_pos = dict(sorted(auc_scores_pos.items(), key=lambda item: item[1], reverse=True))
sorted_auc_scores_neg = dict(sorted(auc_scores_neg.items(), key=lambda item: item[1], reverse=True))

# Create a horizontal bar plot of AUC scores with x-axis labels and different colors for pos and neg
plt.figure(figsize=(10, 6))
plt.barh(list(sorted_auc_scores_pos.keys()), sorted_auc_scores_pos.values(), color='blue', label='x_pos')
plt.barh(list(sorted_auc_scores_neg.keys()), sorted_auc_scores_neg.values(), color='orange', label='x_neg')
plt.xlabel('AUC Score')
plt.ylabel('Features')
plt.legend()
plt.tight_layout()
plt.show()


#######




import pandas as pd
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt

# Sample data
x_neg = pd.DataFrame({
    'Akk': [2, 20.15, 24.71],
    'Bacteroidi': [1.418, 3.232, 7],
    'provetalla': [1.561, 3.222, 8],
    'bla': [8, 2, 0.165],
    'blahblaah': [1.577, 1.941, 7],
    'blablabla': [2.578, 5.507, 4]
})

x_pos = pd.DataFrame({
    'Akk': [2, 20.15, 24.71],
    'Bacteroidi': [1.418, 3.232, 7],
    'provetalla': [1.561, 3.222, 8],
    'bla': [8, 2, 0.165],
    'blahblaah': [1.577, 1.941, 7],
    'blablabla': [2.578, 5.507, 4]
})

# Calculate AUC scores for each feature
auc_scores = {}
for column in x_neg.columns:
    auc_scores[column] = roc_auc_score(y_true=[0] * len(x_neg) + [1] * len(x_pos),
                                       y_score=list(x_neg[column]) + list(x_pos[column]))

# Sort the AUC scores dictionary by values
sorted_auc_scores = dict(sorted(auc_scores.items(), key=lambda item: item[1], reverse=True))

# Create a horizontal bar plot of AUC scores with x-axis labels
plt.figure(figsize=(10, 6))
plt.barh(list(sorted_auc_scores.keys()), sorted_auc_scores.values(), color='blue')
plt.xlabel('AUC Score')
plt.ylabel('Features')
plt.tight_layout()
plt.show()


######
#########
########







import pandas as pd
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt

# Sample data
x_neg = pd.DataFrame({
    'Akk': [2, 20.15, 24.71],
    'Bacteroidi': [1.418, 3.232, 7],
    'provetalla': [1.561, 3.222, 8],
    'bla': [8, 2, 0.165],
    'blahblaah': [1.577, 1.941, 7],
    'blablabla': [2.578, 5.507, 4]
})

x_pos = pd.DataFrame({
    'Akk': [2, 20.15, 24.71],
    'Bacteroidi': [1.418, 3.232, 7],
    'provetalla': [1.561, 3.222, 8],
    'bla': [8, 2, 0.165],
    'blahblaah': [1.577, 1.941, 7],
    'blablabla': [2.578, 5.507, 4]
})

# Calculate AUC scores for each feature
auc_scores = {}
for column in x_neg.columns:
    auc_scores[column] = roc_auc_score(y_true=[0] * len(x_neg) + [1] * len(x_pos),
                                       y_score=list(x_neg[column]) + list(x_pos[column]))

# Sort the AUC scores dictionary by values
sorted_auc_scores = dict(sorted(auc_scores.items(), key=lambda item: item[1], reverse=True))

# Create a bar plot of AUC scores with y-axis labels
plt.figure(figsize=(10, 6))
plt.bar(sorted_auc_scores.keys(), sorted_auc_scores.values(), color='blue')
plt.ylabel('AUC Score')
plt.xlabel('Features')
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()

###################




import pandas as pd
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
'''
# Sample data
x_neg = pd.DataFrame({
    'Akk': [2, 20.15, 24.71],
    'Bacteroidi': [1.418, 3.232, 7],
    'provetalla': [1.561, 3.222, 8],
    'bla': [8, 2, 0.165],
    'blahblaah': [1.577, 1.941, 7],
    'blablabla': [2.578, 5.507, 4]
})

x_pos = pd.DataFrame({
    'Akk': [2, 20.15, 24.71],
    'Bacteroidi': [1.418, 3.232, 7],
    'provetalla': [1.561, 3.222, 8],
    'bla': [8, 2, 0.165],
    'blahblaah': [1.577, 1.941, 7],
    'blablabla': [2.578, 5.507, 4]
})
'''

x_pos = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')
#print(control.loc[:,"Bacteroides"])
#print(control.iloc[:,1])
#print(control.iloc[:0])
x_neg = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T1.txt',sep='\s+')



# Get the list of column names (feature labels)
feature_labels = x_pos.columns

# Create a figure and axis
fig, ax = plt.subplots()

auc = roc_auc_score(y_true=[1] * len(x_pos) + [0] * len(x_neg), y_score=list(x_pos) + list(x_neg))


print (auc)
'''
# Iterate through each feature and compute ROC curve
for feature in feature_labels:
    fpr, tpr, _ = roc_curve(y_true=[1] * len(x_pos), y_score=x_pos[feature])
    roc_auc = auc(fpr, tpr)

    # Plot the ROC curve
    ax.plot(fpr, tpr, label=f'{feature} (AUC = {roc_auc:.2f}')

'''
ax.plot(auc, label=f'{feature} (AUC = {auc:.2f}')
# Set labels and title
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curve for Features')

# Add a legend
ax.legend()

# Invert the y-axis to match AUC values with feature labels
ax.invert_yaxis()

# Show the plot
plt.show()
