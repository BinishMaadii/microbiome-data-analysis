import numpy as np
from scipy.spatial import distance

# Sample matrices for demonstration purposes
# You'd replace these with your actual matrices
K1 = np.random.rand(5000, 27)
K2 = np.random.rand(5000, 27)
def perm_test(col1, col2, n_permutations=100000):
    observed_dist = distance.euclidean(col1, col2)
    combined = np.concatenate([col1, col2])
    count = 0
    for _ in range(n_permutations):
        np.random.shuffle(combined)
        perm_dist = distance.euclidean(combined[:len(col1)], combined[len(col1):])
        if perm_dist >= observed_dist:
            count += 1
    p_value = count / n_permutations
    return observed_dist, p_value

# Ensure K1 and K2 have the same shape
assert K1.shape == K2.shape
num_columns = K1.shape[1]

# Calculate distances and p-values for each pair of columns
results = [perm_test(K1[:, i], K2[:, i]) for i in range(num_columns)]

for i, (dist_val, p_val) in enumerate(results):
    print(f"Column {i+1} - Euclidean Distance: {dist_val:.4f}, P-value: {p_val:.4f}")

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import MDS, TSNE
from sklearn.preprocessing import StandardScaler, RobustScaler

diff_of_diff_control_PatientT1_weighted = []
diff_of_diff_control_PatientT2_weighted = []

diff_of_diff_control_PatientT1_unweighted = []
diff_of_diff_control_PatientT2_unweighted = []

braycurtis_control_patient1_weighted  = []
braycurtis_control_patient2_weighted  = []

braycurtis_control_patient1_unweighted  = []
braycurtis_control_patient2_unweighted  = []




output_directory = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training'
data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')
#data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_control.txt',sep='\s+')
feature_data_1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
group1 = pd.concat([data_group1, feature_data_1])

data_group2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T1.txt',sep='\s+')
#data_group2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_patient_T1.txtt',sep='\s+')
feature_data_2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')
#data_group2.insert(0,"Condition",1)
group2 = pd.concat([data_group2, feature_data_2])

data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T2.txt',sep='\s+')
#data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_patient_T2.txtt',sep='\s+')
feature_data_3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T2_Metadata.txt',sep='\s+')
group3 = pd.concat([data_group3, feature_data_3])


constant = 1e-10

X1=data_group1.fillna(constant)
Y1=feature_data_1.fillna(constant)

X2=data_group2.fillna(constant)
Y2=feature_data_2.fillna(constant)

X3=data_group3.fillna(constant)
Y3=feature_data_3.fillna(constant)

Y1=feature_data_1.drop(columns=['BMI'])
Y2=feature_data_2.drop(columns=['BMI'])
Y3=feature_data_3.drop(columns=['BMI'])



X = [X1, X2, X3]
Y = [Y1, Y2, Y3]

# Number of clusters (you can change this)
k = 1
labels = ['Control group', '$Patient_{T1}$', '$Patient_{T2}$']
# Lists to store cluster labels and cluster centers for X and Y
X_cluster_labels = []
Y_cluster_labels = []
X_cluster_centers = []
Y_cluster_centers = []

# Perform KMeans clustering for X and Y datasets separately
for dataset_X in X:
    kmeans_X = KMeans(n_clusters=k, random_state=42, n_init=5000, max_iter=10000000, init='random', algorithm='lloyd', tol= 0.0000001)
    #kmeans_X = KMeans(n_clusters=k, random_state=42, n_init=1000, max_iter=1000000, init='random', algorithm='lloyd', tol= 0.000001)  # Best found
    #kmeans_X = KMeans(n_clusters=k, random_state=42, n_init='auto', max_iter=1000000, init='random', algorithm='lloyd', tol= 0.000001)
    cluster_labels_X = kmeans_X.fit_predict(dataset_X)
    cluster_centers_X = kmeans_X.cluster_centers_
    X_cluster_labels.append(cluster_labels_X)
    X_cluster_centers.append(cluster_centers_X)
'''
for dataset_Y in Y:
    #kmeans_Y = KMeans(n_clusters=k, random_state=42,n_init='auto')
    kmeans_Y = KMeans(n_clusters=k, random_state=42, n_init='auto', max_iter=1000000, init='k-means++',algorithm='lloyd', tol=0.000001)
    cluster_labels_Y = kmeans_Y.fit_predict(dataset_Y)
    cluster_centers_Y = kmeans_Y.cluster_centers_
    Y_cluster_labels.append(cluster_labels_Y)
    Y_cluster_centers.append(cluster_centers_Y)
'''
# Plot clusters for X
plt.figure(figsize=(10, 7))
#plt.suptitle('Clusters for X and Y')
#print(custom_palette)
custom_palette = ['red', 'green', 'orange']
# Plot clusters for X
#plt.subplot(121)
for i, dataset_X in enumerate(X):
    cluster_labels = X_cluster_labels[i]
    cluster_center = X_cluster_centers[i]
    #print(cluster_labels, cluster_center)
    # Scatter points in the current cluster with a unique color
    for cluster_num in range(k):
        cluster_points_X = dataset_X[cluster_labels == cluster_num]
        cluster_points_X=np.array(cluster_points_X)
        #print(type(cluster_points_X))
        #plt.scatter(cluster_points_X[:, 0], cluster_points_X[:, 1], label=f'Cluster {cluster_num}')
        plt.scatter(cluster_points_X[:, 0], cluster_points_X[:, 1], label=f'{labels[i]}', s=10, c=custom_palette[i])
    # Mark cluster centers
    plt.scatter(cluster_center[:, 0], cluster_center[:, 1], marker='x', s=100, label=f'{labels[i]}', c=custom_palette[i])
    #plt.xlim(-50, 600)
    #plt.ylim(-50, 150)

plt.title('Clusters(kmean) for (unweighted) Microbiome')
plt.legend()
plt.tight_layout()
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/un_weighted_microbiome_cluster_3groups_kmean.pdf")


#### Bray Curtis form Scratch

import numpy as np
from skbio.stats.distance import permanova
from skbio import DistanceMatrix

# Determine the size of the smaller group
min_size = min(len(X1), len(X2))

# Randomly select a subset of samples from the larger group
X1_subsampled = np.random.choice(X1, size=min_size, replace=False)
X2_subsampled = np.random.choice(X2, size=min_size, replace=False)

# Calculate the Bray-Curtis distance matrix using the subsampled groups
braycurtis_distances = []
for i in range(min_size):
    distances = []
    for j in range(min_size):
        if i != j:
            distance_value = distance.braycurtis(X1_subsampled[i], X2_subsampled[j])
            distances.append(distance_value)
        else:
            distances.append(0.0)
    braycurtis_distances.append(distances)

# Create a distance matrix
dm = DistanceMatrix(braycurtis_distances)

# Perform PERMANOVA with the distance matrix
result = permanova(dm, grouping=None, permutations=999)

# Print the results
print("PERMANOVA pseudo-F statistic:", result['test statistic'])
print("p-value:", result['p-value'])

# Interpret the results based on the p-value
if result['p-value'] < 0.05:
    print("Groups are significantly different.")
else:
    print("No significant difference between groups.")







from scipy.spatial import distance
import numpy as np
from skbio import DistanceMatrix

braycurtis_distances = []
for i in range(len(X1)):
    distances = []
    for j in range(len(X2)):
        if i!= j:
            distance_value = distance.braycurtis(X1.iloc[i], X2.iloc[j])
            distances.append(distance_value)
        else:
            distances.append(0.0)
    braycurtis_distances.append(distances)
type(braycurtis_distances)
print(braycurtis_distances)

'''
# Assuming group1 and group2 are lists of samples (each sample represented as a list or array of values)
braycurtis_distances = []
for i in range(len(X1)):
    distances = []
    for j in range(len(X2)):
        if i != j:
            distance_value = distance.braycurtis(X1[i], X2[j])  # If using a DataFrame
            # Or
            # distance_value = distance.braycurtis(data[i], data[j])  # If using a NumPy array
            distances.append(distance_value)
        else:
            distances.append(0.0)  # Diagonal elements should be 0
    braycurtis_distances.append(distances)
'''
# Create a squareform distance matrix from the calculated distances
dm_data = np.array(braycurtis_distances)
dm = DistanceMatrix(dm_data)

from skbio.stats.distance import permanova
from skbio import DistanceMatrix
# Perform PERMANOVA with the created distance matrix
result1 = permanova(dm, grouping=None, permutations=999)
# Perform PERMANOVA for Group1 vs. Group2
result1 = permanova(DistanceMatrix(braycurtis1), grouping = None, permutations=999)
# Perform PERMANOVA for Group1 vs. Group3
result2 = permanova(DistanceMatrix(braycurtis2), grouping = None, permutations=999)

# Print the results
print("PERMANOVA pseudo-F statistic for Group1 vs. Group2:", result1['test statistic'])
print("p-value for Group1 vs. Group2:", result1['p-value'])

print("PERMANOVA pseudo-F statistic for Group1 vs. Group3:", result2['test statistic'])
print("p-value for Group1 vs. Group3:", result2['p-value'])

# Interpret the results based on the p-values
if result1['p-value'] < 0.05:
    print("Group1 and Group2 are significantly different.")
else:
    print("No significant difference between Group1 and Group2.")

if result2['p-value'] < 0.05:
    print("Group1 and Group3 are significantly different.")
else:
    print("No significant difference between Group1 and Group3.")





########## Worked  for Unweighted ###############
#### for control and patient1  ########

features = X1.columns
import numpy as np
if len(X1) < len(X2):
    num_rows_to_add = len(X2) - len(X1)
    missing_rows = np.zeros((num_rows_to_add, X1.shape[1])) + 0.00000000000001  # Use X1.shape[1] for the number of columns
    X1 = np.vstack((X1, missing_rows))
elif len(X2) < len(X1):
    num_rows_to_add = len(X1) - len(X2)
    missing_rows = np.zeros((num_rows_to_add, X2.shape[1])) + 0.00000000000001  # Use X2.shape[1] for the number of columns
    X2 = np.vstack((X2, missing_rows))
X1_valuesss = X1.values
from scipy.spatial import distance
import matplotlib.pyplot as plt
num_columns = X1.shape[1]  # Get the number of columns
column_distances1 = []
braycurtis1 = []
for i in range(num_columns):
    column1_data1 = X1_valuesss[:,i]# X1.iloc[:, i]  # Get the i-th column of X1
    column1_data2 = X2[:, i]  # Get the i-th column of X2
    euclidean_distance = distance.euclidean(column1_data1, column1_data2)
    euclidean_distance_bray = distance.braycurtis(column1_data1, column1_data2)
    braycurtis1.append(euclidean_distance_bray)
    braycurtis_control_patient1_unweighted.append(euclidean_distance_bray)
    column_distances1.append(euclidean_distance)  # Append the distance to the list
plt.figure(figsize=(12,8))
#normalized_values = [(x - mean) / std_dev for x in column_distances]
sum_distance1 = sum(column_distances1)
normalized_unit1 = [x/sum_distance1 for x in column_distances1]
plt.scatter(range(len(normalized_unit1)), normalized_unit1, c= 'red', label='Control - $Patient_{T1}$')
#### for control and patient2  ########
features = X1.columns
import numpy as np
if len(X1) < len(X3):
    num_rows_to_add = len(X3) - len(X1)
    missing_rows = np.zeros((num_rows_to_add, X1.shape[1])) + 0.00000000000001  # Use X1.shape[1] for the number of columns
    X1 = np.vstack((X1, missing_rows))
elif len(X3) < len(X1):
    num_rows_to_add = len(X1) - len(X3)
    missing_rows = np.zeros((num_rows_to_add, X3.shape[1])) + 0.00000000000001  # Use X3.shape[1] for the number of columns
    X3 = np.vstack((X3, missing_rows))
X1_valuesss = X1.values
from scipy.spatial import distance
import matplotlib.pyplot as plt
num_columns = X1.shape[1]  # Get the number of columns
column_distances2 = []
braycurtis2 = []
for i in range(num_columns):
    column1_data1 = X1_valuesss[:,i]# X1.iloc[:, i]  # Get the i-th column of X1
    column1_data2 = X3[:, i]  # Get the i-th column of X3
    euclidean_distance = distance.euclidean(column1_data1, column1_data2)
    euclidean_distance_bray = distance.braycurtis(column1_data1, column1_data2)
    braycurtis_control_patient2_unweighted.append(euclidean_distance_bray)
    braycurtis2.append(euclidean_distance_bray)
    column_distances2.append(euclidean_distance)  # Append the distance to the list
#plt.figure(figsize=(12,8))
#normalized_values = [(x - mean) / std_dev for x in column_distances]
sum_distance2 = sum(column_distances2)
normalized_unit2 = [x/sum_distance2 for x in column_distances2]
plt.scatter(range(len(normalized_unit2)), normalized_unit2, c= 'blue', label='Control - $Patient_{T2}$')
plt.xticks(range(len(normalized_unit2)), features, rotation=300)
plt.xlabel('Genus', fontsize =12)
plt.ylabel('Normalized Euclidean distance', fontsize =15)
plt.legend()
plt.title("Treatment effect as euclidean distance", fontsize =20)
plt.tight_layout()
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/unweighted_normalized_euclidean_distance_genus_3groups.pdf")

#### Bray curtis ############
plt.figure(figsize=(12,8))
#normalized_values = [(x - mean) / std_dev for x in column_distances]
sum_distance1 = sum(braycurtis1)
normalized_unit1 = [x/sum_distance1 for x in braycurtis1]
plt.scatter(range(len(normalized_unit1)), normalized_unit1, c= 'red', label='Control - $Patient_{T1}$')
sum_distance2 = sum(braycurtis2)
normalized_unit2 = [x/sum_distance2 for x in braycurtis2]
plt.scatter(range(len(normalized_unit2)), normalized_unit2, c= 'blue', label='Control - $Patient_{T2}$')
plt.xticks(range(len(normalized_unit1)), features, rotation=300)
plt.xlabel('Genus', fontsize =12)
plt.ylabel('Normalized braycurtis distance (un-weighted)', fontsize =15)
plt.legend()
plt.title("Treatment effect as braycurtis distance", fontsize =20)
plt.tight_layout()
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/unweighted_normalized_braycurtis_distance_genus_3groups.pdf")

######## Effect size


mean_diff = np.mean(braycurtis1) - np.mean(braycurtis2)
print(braycurtis1)
print(mean_diff)
pooled_std = np.sqrt((np.var(column_distances1) + np.var(column_distances2)) / 2)
pooled_std
effect_size = mean_diff / pooled_std
effect_size
# Define the number of permutations for the permutation test
n_permutations = 1000
permuted_differences = []

from sklearn.utils import shuffle
# Perform a permutation test
for _ in range(n_permutations):
    # Shuffle the group labels for distance2
    shuffled_distance2 = shuffle(column_distances2, random_state=np.random.randint(100))
    # Calculate the difference between shuffled distance2 and distance1
    permuted_diff = np.mean(column_distances1) - np.mean(shuffled_distance2)
    permuted_differences.append(permuted_diff)
# Calculate the p-value by comparing the observed difference to the permuted differences
observed_p_value = (np.abs(permuted_differences) >= np.abs(mean_diff)).mean()
# Print the results
print(f"Observed Effect Size (Cohen's d): {effect_size}")
print(f"Observed p-value: {observed_p_value}")
# Interpret the results
if observed_p_value < 0.05:
    print("The difference between distance1 and distance2 is statistically significant.")
else:
    print("The difference between distance1 and distance2 is not statistically significant.")







mean_diff = np.mean(braycurtis1) - np.mean(braycurtis2)

print(braycurtis1)
print(braycurtis2)
print(mean_diff)
pooled_std = np.sqrt((np.var(braycurtis1) + np.var(braycurtis2)) / 2)
pooled_std
effect_size = mean_diff / pooled_std
effect_size
# Define the number of permutations for the permutation test
n_permutations = 1000
permuted_differences = []

from sklearn.utils import shuffle
# Perform a permutation test
for _ in range(n_permutations):
    # Shuffle the group labels for distance2
    shuffled_distance2 = shuffle(braycurtis2, random_state=np.random.randint(100))
    # Calculate the difference between shuffled distance2 and distance1
    permuted_diff = np.mean(braycurtis1) - np.mean(shuffled_distance2)
    permuted_differences.append(permuted_diff)
# Calculate the p-value by comparing the observed difference to the permuted differences
observed_p_value = (np.abs(permuted_differences) >= np.abs(mean_diff)).mean()
# Print the results
print(f"Observed Effect Size (Cohen's d): {effect_size}")
print(f"Observed p-value: {observed_p_value}")
# Interpret the results
if observed_p_value < 0.05:
    print("The difference between distance1 and distance2 is statistically significant.")
else:
    print("The difference between distance1 and distance2 is not statistically significant.")












###### ANOSIM for unweighted ###########



############################## ANOSIM done weighted ##############
from scipy.spatial import distance
from skbio import DistanceMatrix
from skbio.stats.distance import anosim
# Calculate pairwise Bray-Curtis dissimilarities
braycurtis_distances = distance.cdist(X1_valuesss, X2, metric='braycurtis')
import numpy as np
# Assuming braycurtis_distances is your dissimilarity matrix
#braycurtis_distances = np.array(braycurtis_distances)
# Make the dissimilarity matrix symmetric
#symmetric_braycurtis_distances = (braycurtis_distances + braycurtis_distances.T) / 2
# Now you can create a DistanceMatrix
#from skbio import DistanceMatrix
#braycurtis_distances_dm = DistanceMatrix(symmetric_braycurtis_distances)
# Assuming braycurtis_distances is your dissimilarity matrix
braycurtis_distances = np.array(braycurtis_distances)
# Replace NaN values with zeros
braycurtis_distances[np.isnan(braycurtis_distances)] = 0
# Make the dissimilarity matrix symmetric
symmetric_braycurtis_distances = (braycurtis_distances + braycurtis_distances.T) / 2
# Set the diagonal to zeros (if it's not already)
np.fill_diagonal(symmetric_braycurtis_distances, 0)
# Now you can create a DistanceMatrix
braycurtis_distances_dm = DistanceMatrix(symmetric_braycurtis_distances)
# Assuming you have a grouping variable to define groups for X1 and X2
# For example, if both X1 and X2 belong to the same group, you can create a grouping variable like this:
grouping =  ['Group1'] * 33  + ['Group2'] * 34
# Perform ANOSIM
result = anosim(braycurtis_distances_dm, grouping=None, permutations=999)
print(result)
print("ANOSIM statistic:", result['test statistic'])
print("p-value:", result['p-value'])
print("Number of permutations:", result['number of permutations'])
# Interpret the results based on the p-value
if result['p-value'] < 0.05:
    print("The Bray-Curtis dissimilarities between the two groups are statistically different.")
else:
    print("There is no significant difference in Bray-Curtis dissimilarities between the two groups.")











################## Weighted ###############

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import MDS, TSNE
from sklearn.preprocessing import StandardScaler, RobustScaler

output_directory = '/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training'
data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt',sep='\s+')
#data_group1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_control.txt',sep='\s+')
feature_data_1 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
group1 = pd.concat([data_group1, feature_data_1])

data_group2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T1.txt',sep='\s+')
#data_group2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_patient_T1.txtt',sep='\s+')
feature_data_2 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')
#data_group2.insert(0,"Condition",1)
group2 = pd.concat([data_group2, feature_data_2])

data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T2.txt',sep='\s+')
#data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_patient_T2.txtt',sep='\s+')
feature_data_3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T2_Metadata.txt',sep='\s+')
group3 = pd.concat([data_group3, feature_data_3])



# Provided dictionary
data_dict = {
    'Akkermansia': 0.09077598828696926,
    'Alistipes': 0.020497803806734993,
    'Anaerostipes': 0.04685212298682284,
    'Bacteroides': 0.029282576866764276,
    'Barnesiella': 0.021961932650073207,
    'Bifidobacterium': 0.01171303074670571,
    'Blautia': 0.014641288433382138,
    'Collinsella': 0.021961932650073207,
    'Dialister': 0.029282576866764276,
    'Erysipelatoclostridium': 0.020497803806734993,
    'Eubacterium': 0.027818448023426062,
    'Faecalibacterium': 0.01171303074670571,
    'Lachnoclostridium': 0.013177159590043924,
    'Oscillibacter': 0.017569546120058566,
    'Parabacteroides': 0.013177159590043924,
    'Prevotella': 0.01171303074670571,
    'Ruminiclostridium': 0.02635431918008785,
    'Ruminococcus': 0.02635431918008785,
    'butyrate': 0.08784773060029283,
    'propionate': 0.07320644216691069,
    'acetate': 0.13177159590043924,
    'serotonin': 0.04978038067349927,
    'dopamine': 0.036603221083455345,
    'kynurenine': 0.036603221083455345,
    'hydroxytryptophan': 0.0424597364568082,
    'GABA': 0.043923865300146414,
    'tyramine': 0.0424597364568082
}

# Initialize empty lists for control microbiome and control metabolome weights
weight_control_microbiome_weight = []
control_metabolome_weight = []

# Flag to identify when to switch to control metabolome weights
switch_to_metabolome = False

# Iterate through the dictionary and append weights to the appropriate list
for name, weight in data_dict.items():
    if name == "butyrate":
        switch_to_metabolome = True

    if switch_to_metabolome:
        control_metabolome_weight.append(weight)
    else:
        weight_control_microbiome_weight.append(weight)

# Print the resulting lists
print("Control Microbiome Weights:")
print(weight_control_microbiome_weight)
print("\nControl Metabolome Weights:")
print(control_metabolome_weight)

data_dict = {
    'Akkermansia': 0.0681421083284799,
    'Alistipes': 0.004659289458357601,
    'Anaerostipes': 0.023296447291788,
    'Bacteroides': 0.006988934187536401,
    'Barnesiella': 0.0064065230052417,
    'Bifidobacterium': 0.0157251019219569,
    'Blautia': 0.005824111822947,
    'Collinsella': 0.029120559114735003,
    'Dialister': 0.010483401281304601,
    'Erysipelatoclostridium': 0.016307513104251603,
    'Eubacterium': 0.010483401281304601,
    'Faecalibacterium': 0.009318578916715201,
    'Lachnoclostridium': 0.0052417006406523005,
    'Oscillibacter': 0.004076878276062901,
    'Parabacteroides': 0.0128130460104834,
    'Prevotella': 0.005824111822947,
    'Ruminiclostridium': 0.022714036109493303,
    'Ruminococcus': 0.0052417006406523005,
    'butyrate': 0.15026208503203262,
    'propionate': 0.10774606872451951,
    'acetate': 0.1019219569015725,
    'serotonin': 0.0844496214327315,
    'dopamine': 0.0728013977868375,
    'kynurenine': 0.041351193942923706,
    'hydroxytryptophan': 0.0809551543389633,
    'GABA': 0.058823529411764705,
    'tyramine': 0.039021549213744906
}

# Initialize empty lists for weights
patient1_weight_microbiome = []
patient1_weight_metabolome = []

# Iterate through the dictionary and append weights to the appropriate list
for name, weight in data_dict.items():
    if name in ['Akkermansia', 'Alistipes', 'Anaerostipes', 'Bacteroides', 'Barnesiella', 'Bifidobacterium', 'Blautia',
                'Collinsella', 'Dialister', 'Erysipelatoclostridium', 'Eubacterium', 'Faecalibacterium',
                'Lachnoclostridium', 'Oscillibacter', 'Parabacteroides', 'Prevotella', 'Ruminiclostridium', 'Ruminococcus']:
        patient1_weight_microbiome.append(weight)
    else:
        patient1_weight_metabolome.append(weight)

# Print the resulting lists
print("Patient 1 Weight (Microbiome):", patient1_weight_microbiome)
print("Patient 1 Weight (Metabolome):", patient1_weight_metabolome)



############
# Provided data
data_weight = [
    "name Akkermansia weigh 0.013141840508639945",
    "name Alistipes weigh 0.008158208192867574",
    "name Anaerostipes weigh 0.021982340448685595",
    "name Bacteroides weigh 0.006368454318312585",
    "name Barnesiella weigh 0.02444282176900944",
    "name Bifidobacterium weigh 0.007278209361518352",
    "name Blautia weigh 0.012645000427868874",
    "name Collinsella weigh 0.023052309003656245",
    "name Dialister weigh 0.028417873713552005",
    "name Erysipelatoclostridium weigh 0.013634686634106826",
    "name Eubacterium weigh 0.0",
    "name Faecalibacterium weigh 0.01703705693583451",
    "name Lachnoclostridium weigh 0.007231273578574659",
    "name Oscillibacter weigh 0.01960661956343108",
    "name Parabacteroides weigh 0.010425134863845102",
    "name Prevotella weigh 0.0",
    "name Ruminiclostridium weigh 0.015173949039321875",
    "name Ruminococcus weigh 0.015130241321623357",
    "name butyrate weigh 0.10906986830131801",
    "name propionate weigh 0.04723108110685725",
    "name acetate weigh 0.12076564897363597",
    "name serotonin weigh 0.1097618835095365",
    "name dopamine weigh 0.023718823862481787",
    "name kynurenine weigh 0.1446519317797454",
    "name hydroxytryptophan weigh 0.04756512607914499",
    "name GABA weigh 0.0709548545014504",
    "name tyramine weigh 0.08255476220498188"
]

# Initialize empty lists for microbiome and metabolome weights
patient2_weight_microbiome = []
patient2_weight_metabolome = []

# Flag to identify when to switch to metabolome weights
switch_to_metabolome = False

# Extract weights from each line and append them to the appropriate list
for line in data_weight:
    parts = line.split()  # Split the line by whitespace
    if len(parts) >= 4 and parts[0] == "name" and parts[2] == "weigh":
        try:
            weight = float(parts[3])  # Extract the weight and convert to float

            if parts[1] == "butyrate":
                switch_to_metabolome = True

            if switch_to_metabolome:
                patient2_weight_metabolome.append(weight)
            else:
                patient2_weight_microbiome.append(weight)
        except ValueError:
            pass  # Ignore lines where weight is not a valid float
# Print the resulting lists
print("Microbiome Weights:")
print(patient2_weight_microbiome)
print("\nMetabolome Weights:")
print(patient2_weight_metabolome)
########################

constant = 1e-10

G1=data_group1.fillna(constant)
GY1=feature_data_1.fillna(constant)

G2=data_group2.fillna(constant)
GY2=feature_data_2.fillna(constant)

G3=data_group3.fillna(constant)
GY3=feature_data_3.fillna(constant)

GGY1=GY1.drop(columns=['BMI'])
GGY2=GY2.drop(columns=['BMI'])
GGY3=GY3.drop(columns=['BMI'])

len(weight_control_microbiome_weight)
len(G1)
X1=weight_control_microbiome_weight*G1
Y1=control_metabolome_weight*GGY1
print(control_metabolome_weight)
print(patient1_weight_metabolome)
print(patient2_weight_metabolome)
X2=patient1_weight_microbiome*G2
Y2=patient1_weight_metabolome*GGY2

X3= patient2_weight_microbiome*G3
Y3= patient2_weight_metabolome*GGY3

X = [X1, X2, X3]
Y = [Y1, Y2, Y3]

# Number of clusters (you can change this)
k = 1
labels = ['Control group', '$Patient_{T1}$', '$Patient_{T2}$']
# Lists to store cluster labels and cluster centers for X and Y
X_cluster_labels = []
Y_cluster_labels = []
X_cluster_centers = []
Y_cluster_centers = []

# Perform KMeans clustering for X and Y datasets separately
for dataset_X in X:
    kmeans_X = KMeans(n_clusters=k, random_state=42, n_init=5000, max_iter=10000000, init='random', algorithm='lloyd', tol= 0.0000001)
    #kmeans_X = KMeans(n_clusters=k, random_state=42, n_init=1000, max_iter=1000000, init='random', algorithm='lloyd', tol= 0.000001)  # Best found
    #kmeans_X = KMeans(n_clusters=k, random_state=42, n_init='auto', max_iter=1000000, init='random', algorithm='lloyd', tol= 0.000001)
    cluster_labels_X = kmeans_X.fit_predict(dataset_X)
    cluster_centers_X = kmeans_X.cluster_centers_
    X_cluster_labels.append(cluster_labels_X)
    X_cluster_centers.append(cluster_centers_X)
'''
for dataset_Y in Y:
    #kmeans_Y = KMeans(n_clusters=k, random_state=42,n_init='auto')
    kmeans_Y = KMeans(n_clusters=k, random_state=42, n_init='auto', max_iter=1000000, init='k-means++',algorithm='lloyd', tol=0.000001)
    cluster_labels_Y = kmeans_Y.fit_predict(dataset_Y)
    cluster_centers_Y = kmeans_Y.cluster_centers_
    Y_cluster_labels.append(cluster_labels_Y)
    Y_cluster_centers.append(cluster_centers_Y)
'''
# Plot clusters for X
plt.figure(figsize=(10, 7))
#plt.suptitle('Clusters for X and Y')
#print(custom_palette)
custom_palette = ['red', 'green', 'orange']
# Plot clusters for X
#plt.subplot(121)
for i, dataset_X in enumerate(X):
    cluster_labels = X_cluster_labels[i]
    cluster_center = X_cluster_centers[i]
    #print(cluster_labels, cluster_center)
    # Scatter points in the current cluster with a unique color
    for cluster_num in range(k):
        cluster_points_X = dataset_X[cluster_labels == cluster_num]
        cluster_points_X=np.array(cluster_points_X)
        #print(type(cluster_points_X))
        #plt.scatter(cluster_points_X[:, 0], cluster_points_X[:, 1], label=f'Cluster {cluster_num}')
        plt.scatter(cluster_points_X[:, 0], cluster_points_X[:, 1], label=f'{labels[i]}', s=10, c=custom_palette[i])
    # Mark cluster centers
    plt.scatter(cluster_center[:, 0], cluster_center[:, 1], marker='x', s=100, label=f'{labels[i]}', c=custom_palette[i])
    #plt.xlim(-50, 600)
    #plt.ylim(-50, 150)

plt.title('Clusters(kmean) for (weighted) Microbiome')
plt.legend()
plt.tight_layout()
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/weighted_microbiome_cluster_3groups_kmean.pdf")



########### Eculeadian Distance

from scipy.spatial.distance import pdist, cdist
from sklearn.preprocessing import StandardScaler
from scipy.spatial import distance
from scipy.spatial import distance
import numpy as np


X1_transpose = X1.T
X2_trasnpose = X2.T
# Assuming X1 and X2 are DataFrames with the same number of columns
X1_values = X1_transpose.values
X2_values = X2_trasnpose.values


X1.values
X1
# Initialize an empty list to store Euclidean distances
euclidean_distances = []

# Calculate the Euclidean distance between corresponding rows in X1 and X2
for i in range(min(X1_values.shape[0], X2_values.shape[0])):
    euclidean_distance = distance.euclidean(X1_values[i], X2_values[i])
    euclidean_distances.append(euclidean_distance)

len(euclidean_distances)
X1_values.shape
euclidean_distances
# If X1 and X2 have different numbers of rows, you can choose how to handle the remaining rows.
# For example, you can calculate distances for as many rows as possible and ignore the extra rows.



from scipy.spatial import distance
from scipy.spatial import distance
import numpy as np

X1_transpose = X1.T
X2_trasnpose = X2.T

# Initialize an empty list to store Euclidean distances
euclidean_distances = []
# Determine the common columns between X1_values and X2_values
common_columns = list(set(X1_transpose.columns).intersection(X2_trasnpose.columns))

X1_values = X1_transpose.values
X2_values = X2_trasnpose.values

X1_values.shape[:,0]
X2_values.shape[1]

X1_values[2].iloc[0]
X1_values.shape
X2_values.shape
X1_values

common_columns[45]
# Calculate the Euclidean distance between corresponding rows in X1_values and X2_values
for i in range(X1_values.shape[1]):  # Loop through the number of rows (assuming same number of rows)
    euclidean_distance = distance.euclidean(X1_values[:, i], X2_values[:, i])
    euclidean_distances.append(euclidean_distance)

from scipy.spatial import distance
# Initialize an empty list to store Euclidean distances
euclidean_distances = []
# Calculate the Euclidean distance between corresponding rows using common columns
common_columns = set(X1_values.columns).intersection(X2_values.columns)



 '''  This part does the job to calculate the distance between the datasets     '''
if X2_values.shape[1] < X1_values.shape[1]:
    cols = X2_values.shape[1]

print(cols)
for i in range(cols):
    euclidean_distance = distance.euclidean(X1_values[:, i], X2_values[:, i])
    euclidean_distances.append(euclidean_distance)
euclidean_distances
len(euclidean_distances)



braycurtis_distances =[]

X1_valuz= X1.values
X2_valuz = X2.values

X1_valuz.shape  # 67, 18
X2_valuz.shape   # 54, 18


X1_valuz[:,17]

X1_valuz[64:]


for i in range(cols):
    euclidean_distance = distance.braycurtis(X1_valuz[i:], X2_valuz[i:])
    #euclidean_distance = distance.braycurtis(X1_valuz[:, i], X2_valuz[:, i])
    #euclidean_distance = distance.braycurtis(X1_values[:, i], X2_values[:, i])
    braycurtis_distances.append(euclidean_distance)

len(braycurtis_distances)
euclidean_distances
len(euclidean_distances)


##########

###




# Calculate the Euclidean distance between corresponding rows using common columns
for i in range((X2_values.shape[1])):
#    euclidean_distance = distance.euclidean(X1_values[common_columns].iloc[i], X2_values[common_columns].iloc[i])
    euclidean_distance = distance.euclidean(X1_values[1], X2_values[1])
    euclidean_distances.append(euclidean_distance)


# Calculate the Euclidean distance between corresponding rows using common columns
for i in range(min(X1_values.shape[0], X2_values.shape[0])):
    euclidean_distance = distance.euclidean(X1_values[common_columns].iloc[i], X2_values[common_columns].iloc[i])
    euclidean_distances.append(euclidean_distance)


# Calculate the Euclidean distance between corresponding rows using common columns
for i in range(min(X1_values, X2_values.shape[0])):
    euclidean_distance = distance.euclidean(X1_values[common_columns], X2_values[common_columns])
    euclidean_distances.append(euclidean_distance)





euclidean_distance = distance.euclidean(X1.values.ravel(), X2.values.ravel())
manhattan_distance = distance.cityblock(X1.values.ravel(), X2.values.ravel())
from sklearn.metrics.pairwise import cosine_similarity
cosine_distance = 1 - cosine_similarity(X1, X2)
cosine_distance.shape
bray_curtis_distance = distance.braycurtis(X1.values.ravel(), X2.values.ravel())
from scipy.spatial import distance
# Assuming X1 and X2 are DataFrames with the same number of columns
X1_values = X1.values
X2_values = X2.values
# Initialize an empty distance matrix
distance_matrix = np.zeros((X1_values.shape[0], X2_values.shape[0]))
# Calculate the Bray-Curtis distance between each pair of rows
for i in range(X1_values.shape[0]):
    for j in range(X2_values.shape[0]):
        distance_matrix[i, j] = distance.braycurtis(X1_values[i], X2_values[j])
if len(X1) < len(X2):
    # Create a matrix of zeros with the same number of columns as X2
    missing_columns = np.zeros((len(X1), len(X2) - len(X1))) + 0.00000000000001
    # Concatenate the missing columns to X1
    X1 = np.vstack((X1, missing_columns))
else:
    missing_columns = np.zeros((len(X2), len(X1) - len(X2))) + 0.00000000000001
    # Concatenate the missing columns to X2
    X2 = np.vstack((X2, missing_columns))
##################### Doing it ###########
########################################
if len(X1) < len(X2):
    # Calculate the number of rows to add to X1
    num_rows_to_add = len(X2) - len(X1)
    # Create a matrix of zeros to pad X1
    missing_rows = np.zeros((num_rows_to_add, X1.shape[0])) + 0.00000000000001
    # Concatenate the missing rows to X1
    #X1 = np.vstack((X1, missing_rows))
    X1 = np.hstack((X1, missing_rows))
elif len(X2) < len(X1):
    num_rows_to_add = len(X1) - len(X2)
    # Create a matrix of zeros to pad X2
    missing_rows = np.zeros((num_rows_to_add, X2.shape[0])) + 0.00000000000001
    # Concatenate the missing rows to X2
    #X2 = np.vstack((X2, missing_rows))
    X2 = np.hstack((X2, missing_rows))





########## Worked weighted ###############
#### for control and patient1  ########

features = X1.columns
import numpy as np
if len(X1) < len(X2):
    num_rows_to_add = len(X2) - len(X1)
    missing_rows = np.zeros((num_rows_to_add, X1.shape[1])) + 0.00000000000001  # Use X1.shape[1] for the number of columns
    X1 = np.vstack((X1, missing_rows))
elif len(X2) < len(X1):
    num_rows_to_add = len(X1) - len(X2)
    missing_rows = np.zeros((num_rows_to_add, X2.shape[1])) + 0.00000000000001  # Use X2.shape[1] for the number of columns
    X2 = np.vstack((X2, missing_rows))
X1_valuesss = X1.values
from scipy.spatial import distance
import matplotlib.pyplot as plt
num_columns = X1.shape[1]  # Get the number of columns
column_distances1 = []
braycurtis1 = []
for i in range(num_columns):
    column1_data1 = X1_valuesss[:,i]# X1.iloc[:, i]  # Get the i-th column of X1
    column1_data2 = X2[:, i]  # Get the i-th column of X2
    euclidean_distance = distance.euclidean(column1_data1, column1_data2)
    euclidean_distance_bray = distance.braycurtis(column1_data1, column1_data2)
    braycurtis1.append(euclidean_distance_bray)
    column_distances1.append(euclidean_distance)  # Append the distance to the list
plt.figure(figsize=(12,8))
#normalized_values = [(x - mean) / std_dev for x in column_distances]
sum_distance1 = sum(column_distances1)
normalized_unit1 = [x/sum_distance1 for x in column_distances1]
plt.scatter(range(len(normalized_unit1)), normalized_unit1, c= 'red', label='Control - $Patient_{T1}$')

#### for control and patient2  ########
features = X1.columns
import numpy as np
if len(X1) < len(X3):
    num_rows_to_add = len(X3) - len(X1)
    missing_rows = np.zeros((num_rows_to_add, X1.shape[1])) + 0.00000000000001  # Use X1.shape[1] for the number of columns
    X1 = np.vstack((X1, missing_rows))
elif len(X3) < len(X1):
    num_rows_to_add = len(X1) - len(X3)
    missing_rows = np.zeros((num_rows_to_add, X3.shape[1])) + 0.00000000000001  # Use X3.shape[1] for the number of columns
    X3 = np.vstack((X3, missing_rows))
X1_valuesss = X1.values
from scipy.spatial import distance
import matplotlib.pyplot as plt
num_columns = X1.shape[1]  # Get the number of columns
column_distances2 = []
braycurtis2 = []
for i in range(num_columns):
    column1_data1 = X1_valuesss[:,i]# X1.iloc[:, i]  # Get the i-th column of X1
    column1_data2 = X3[:, i]  # Get the i-th column of X3
    euclidean_distance = distance.euclidean(column1_data1, column1_data2)
    euclidean_distance_bray = distance.braycurtis(column1_data1, column1_data2)
    braycurtis2.append(euclidean_distance_bray)
    column_distances2.append(euclidean_distance)  # Append the distance to the list
#plt.figure(figsize=(12,8))
#normalized_values = [(x - mean) / std_dev for x in column_distances]
sum_distance2 = sum(column_distances2)
normalized_unit2 = [x/sum_distance2 for x in column_distances2]
plt.scatter(range(len(normalized_unit2)), normalized_unit2, c= 'blue', label='Control - $Patient_{T2}$')
plt.xticks(range(len(normalized_unit2)), features, rotation=300)
plt.xlabel('Genus', fontsize =12)
plt.ylabel('Normalized Euclidean distance', fontsize =15)
plt.legend()
plt.title("Treatment effect as euclidean distance", fontsize =20)
plt.tight_layout()
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/normalized_euclidean_distance_genus_3groups.pdf")

#### Bray curtis ############
plt.figure(figsize=(12,8))
#normalized_values = [(x - mean) / std_dev for x in column_distances]
sum_distance1 = sum(braycurtis1)
normalized_unit1 = [x/sum_distance1 for x in braycurtis1]
plt.scatter(range(len(normalized_unit1)), normalized_unit1, c= 'red', label='Control - $Patient_{T1}$')
sum_distance2 = sum(braycurtis2)
normalized_unit2 = [x/sum_distance2 for x in braycurtis2]
plt.scatter(range(len(normalized_unit2)), normalized_unit2, c= 'blue', label='Control - $Patient_{T2}$')
plt.xticks(range(len(normalized_unit1)), features, rotation=300)
plt.xlabel('Genus', fontsize =12)
plt.ylabel('Normalized braycurtis distance', fontsize =15)
plt.legend()
plt.title("Treatment effect as braycurtis distance", fontsize =20)
plt.tight_layout()
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/normalized_braycurtis_distance_genus_3groups.pdf")

########## Calculating Effect Size  #############

# Calculate the observed effect size (Cohen's d)
mean_diff = np.mean(column_distances1) - np.mean(column_distances2)
print(mean_diff)
pooled_std = np.sqrt((np.var(column_distances1) + np.var(column_distances2)) / 2)
pooled_std
effect_size = mean_diff / pooled_std
effect_size
# Define the number of permutations for the permutation test
n_permutations = 1000
permuted_differences = []

from sklearn.utils import shuffle
# Perform a permutation test
for _ in range(n_permutations):
    # Shuffle the group labels for distance2
    shuffled_distance2 = shuffle(column_distances2, random_state=np.random.randint(100))
    # Calculate the difference between shuffled distance2 and distance1
    permuted_diff = np.mean(column_distances1) - np.mean(shuffled_distance2)
    permuted_differences.append(permuted_diff)
# Calculate the p-value by comparing the observed difference to the permuted differences
observed_p_value = (np.abs(permuted_differences) >= np.abs(mean_diff)).mean()
# Print the results
print(f"Observed Effect Size (Cohen's d): {effect_size}")
print(f"Observed p-value: {observed_p_value}")

# Interpret the results
if observed_p_value < 0.05:
    print("The difference between distance1 and distance2 is statistically significant.")
else:
    print("The difference between distance1 and distance2 is not statistically significant.")



#### For Bray-Curtis distance


mean_diff = np.mean(braycurtis1) - np.mean(braycurtis2)
print(braycurtis1)
print(mean_diff)
pooled_std = np.sqrt((np.var(braycurtis1) + np.var(braycurtis2)) / 2)
pooled_std
effect_size = mean_diff / pooled_std
effect_size
# Define the number of permutations for the permutation test
n_permutations = 1000
permuted_differences = []

from sklearn.utils import shuffle
# Perform a permutation test
for _ in range(n_permutations):
    # Shuffle the group labels for distance2
    shuffled_distance2 = shuffle(braycurtis2, random_state=np.random.randint(100))
    # Calculate the difference between shuffled distance2 and distance1
    permuted_diff = np.mean(braycurtis1) - np.mean(shuffled_distance2)
    permuted_differences.append(permuted_diff)
# Calculate the p-value by comparing the observed difference to the permuted differences
observed_p_value = (np.abs(permuted_differences) >= np.abs(mean_diff)).mean()
# Print the results
print(f"Observed Effect Size (Cohen's d): {effect_size}")
print(f"Observed p-value: {observed_p_value}")
# Interpret the results
if observed_p_value < 0.05:
    print("The difference between distance1 and distance2 is statistically significant.")
else:
    print("The difference between distance1 and distance2 is not statistically significant.")


#############braycurtis distance from scratch

from scipy.spatial import distance
import numpy as np
from skbio import DistanceMatrix
len(X1)
len(X2)
distance_value = distance.braycurtis(X1[1], X2[1])
# Assuming group1 and group2 are lists of samples (each sample represented as a list or array of values)
braycurtis_distances = []
for i in range(len(X1)):
    distances = []
    for j in range(len(X2)):
        if i != j:
            distance_value = distance.braycurtis(X1[i], X2[j])  # If using a DataFrame
            # Or
            # distance_value = distance.braycurtis(data[i], data[j])  # If using a NumPy array
            distances.append(distance_value)
        else:
            distances.append(0.0)  # Diagonal elements should be 0
    braycurtis_distances.append(distances)

# Create a squareform distance matrix from the calculated distances
dm_data = np.array(braycurtis_distances)
dm = DistanceMatrix(dm_data)


######### PERMONOVA ##########

from skbio.stats.distance import permanova
from skbio import DistanceMatrix

# Assuming braycurtis_group1_group2 and braycurtis_group1_group3 are lists of pairwise distances

grouping1 = ['Group1'] * len(X1_valuesss) + ['Group2'] * len(X2)
grouping2 = ['Group1'] * len(X1_valuesss) + ['Group3'] * len(X3)

print(braycurtis1)


import numpy as np
from skbio.stats.distance import DistanceMatrix

# Create a distance matrix from braycurtis1
num_samples = len(braycurtis1)
dm_data = np.zeros((num_samples, num_samples))

# Fill the distance matrix with your Bray-Curtis distances
for i in range(num_samples):
    for j in range(num_samples):
        dm_data[i, j] = braycurtis1[i]

# Create the DistanceMatrix
dm = DistanceMatrix(dm_data)

# Perform PERMANOVA with the created distance matrix
result1 = permanova(dm, grouping=None, permutations=999)

# Perform PERMANOVA for Group1 vs. Group2
result1 = permanova(DistanceMatrix(braycurtis1), grouping = None, permutations=999)

# Perform PERMANOVA for Group1 vs. Group3
result2 = permanova(DistanceMatrix(braycurtis2), grouping = None, permutations=999)

# Print the results
print("PERMANOVA pseudo-F statistic for Group1 vs. Group2:", result1['test statistic'])
print("p-value for Group1 vs. Group2:", result1['p-value'])

print("PERMANOVA pseudo-F statistic for Group1 vs. Group3:", result2['test statistic'])
print("p-value for Group1 vs. Group3:", result2['p-value'])

# Interpret the results based on the p-values
if result1['p-value'] < 0.05:
    print("Group1 and Group2 are significantly different.")
else:
    print("No significant difference between Group1 and Group2.")

if result2['p-value'] < 0.05:
    print("Group1 and Group3 are significantly different.")
else:
    print("No significant difference between Group1 and Group3.")




#######################

############################## ANOSIM done weighted ##############
from scipy.spatial import distance
from skbio import DistanceMatrix
# Calculate pairwise Bray-Curtis dissimilarities
braycurtis_distances = distance.cdist(X1_valuesss, X2, metric='braycurtis')
import numpy as np
# Assuming braycurtis_distances is your dissimilarity matrix
#braycurtis_distances = np.array(braycurtis_distances)
# Make the dissimilarity matrix symmetric
#symmetric_braycurtis_distances = (braycurtis_distances + braycurtis_distances.T) / 2
# Now you can create a DistanceMatrix
#from skbio import DistanceMatrix
#braycurtis_distances_dm = DistanceMatrix(symmetric_braycurtis_distances)
# Assuming braycurtis_distances is your dissimilarity matrix
braycurtis_distances = np.array(braycurtis_distances)
# Replace NaN values with zeros
braycurtis_distances[np.isnan(braycurtis_distances)] = 0
# Make the dissimilarity matrix symmetric
symmetric_braycurtis_distances = (braycurtis_distances + braycurtis_distances.T) / 2
# Set the diagonal to zeros (if it's not already)
np.fill_diagonal(symmetric_braycurtis_distances, 0)
# Now you can create a DistanceMatrix
braycurtis_distances_dm = DistanceMatrix(symmetric_braycurtis_distances)
# Assuming you have a grouping variable to define groups for X1 and X2
# For example, if both X1 and X2 belong to the same group, you can create a grouping variable like this:
grouping =  ['Group1'] * 33  + ['Group2'] * 34
# Perform ANOSIM
result = anosim(braycurtis_distances_dm, grouping, permutations=999)
print(result)
print("ANOSIM statistic:", result['test statistic'])
print("p-value:", result['p-value'])
print("Number of permutations:", result['number of permutations'])
# Interpret the results based on the p-value
if result['p-value'] < 0.05:
    print("The Bray-Curtis dissimilarities between the two groups are statistically different.")
else:
    print("There is no significant difference in Bray-Curtis dissimilarities between the two groups.")

############################################################
##########################################################################################


########### MDS do not try as do not understand ##########
if len(X1) < len(X2):
    num_rows_to_add = len(X2) - len(X1)
    missing_rows = np.zeros((num_rows_to_add, X1.shape[1])) + 0.00000000000001  # Use X1.shape[1] for the number of columns
    X1 = np.vstack((X1, missing_rows))
elif len(X2) < len(X1):
    num_rows_to_add = len(X1) - len(X2)
    missing_rows = np.zeros((num_rows_to_add, X2.shape[1])) + 0.00000000000001  # Use X2.shape[1] for the number of columns
    X2 = np.vstack((X2, missing_rows))
X1_valuesss = X1.values
from sklearn.manifold import MDS
from scipy.spatial import distance
from scipy.spatial.distance import euclidean
# Calculate the pairwise Euclidean distances
distance_matrix = np.zeros((len(X1), len(X2)))
for i in range(len(X1)):
    for j in range(len(X2)):
        #distance_matrix[i][j] = distance.euclidean(X1.iloc[i], X2[j])
        distance_matrix[i][j] = distance.euclidean(X1_valuesss[i], X2[j])
symmetric_distance_matrix = distance_matrix.copy()
# Calculate the symmetric distances
for i in range(len(distance_matrix)):
    for j in range(i + 1, len(distance_matrix)):
        symmetric_distance = (distance_matrix[i, j] + distance_matrix[j, i]) / 2
        symmetric_distance_matrix[i, j] = symmetric_distance
        symmetric_distance_matrix[j, i] = symmetric_distance
# Perform MDS
mds = MDS(n_components=2, dissimilarity='precomputed')
X_mds = mds.fit_transform(symmetric_distance_matrix)
X_mds.shape
# Create a scatter plot for MDS
plt.figure(figsize=(12, 8))
plt.scatter(X_mds[:, 0], X_mds[:, 1], c='blue', label='MDS Projection')
plt.xlabel('MDS Dimension 1', fontsize=12)
plt.ylabel('MDS Dimension 2', fontsize=12)
plt.legend()
plt.title('Multidimensional Scaling (MDS) Projection', fontsize=15)
plt.tight_layout()
plt.show()



#############################################

import numpy as np
from scipy.spatial import distance
from sklearn.utils import shuffle

# Generate synthetic data for distance1 and distance2
np.random.seed(0)
n_samples = 100
n_features = 10
group1 = np.random.rand(n_samples, n_features)
group2 = np.random.rand(n_samples, n_features)
group3 = np.random.rand(n_samples, n_features)
# Calculate distance matrices
distance1 = distance.cdist(group1, group2, metric='euclidean')
distance2 = distance.cdist(group1, group3, metric='euclidean')
# Calculate the observed effect size (Cohen's d)
mean_diff = np.mean(distance1) - np.mean(distance2)
pooled_std = np.sqrt((np.var(distance1) + np.var(distance2)) / 2)
effect_size = mean_diff / pooled_std
effect_size
# Define the number of permutations for the permutation test
n_permutations = 1000
permuted_differences = []
# Perform a permutation test
for _ in range(n_permutations):
    # Shuffle the group labels for distance2
    shuffled_distance2 = shuffle(distance2, random_state=np.random.randint(100))
    # Calculate the difference between shuffled distance2 and distance1
    permuted_diff = np.mean(distance1) - np.mean(shuffled_distance2)
    permuted_differences.append(permuted_diff)
permuted_differences
mean_diff
# Calculate the p-value by comparing the observed difference to the permuted differences
observed_p_value = (np.abs(permuted_differences) >= np.abs(mean_diff)).mean()

# Print the results
print(f"Observed Effect Size (Cohen's d): {effect_size}")
print(f"Observed p-value: {observed_p_value}")

# Interpret the results
if observed_p_value < 0.05:
    print("The difference between distance1 and distance2 is statistically significant.")
else:
    print("The difference between distance1 and distance2 is not statistically significant.")

#############################################



from scipy.spatial import distance

X1.shape
X2.shape
# Calculate pairwise Euclidean distances between dataset1 and dataset2
distances12 = distance.cdist(X1, X2, metric='braycurtis')


distances12 = distance.cdist(X1, X2, metric='euclidean')
distances12 = distance.cdist(X1.T, X2.T, metric='braycurtis')

distances12_  = distance.braycurtis(X1.T, X2.T)

distances12.shape



#################




distances12
print(len(distances12))
(X1.shape[1])
X1
len(X1)
len(X2)
scaler =StandardScaler()
X1_scaled = scaler.fit_transform(X1)
X2_scaler = scaler.fit_transform(X2)

distances12_ = cdist(X1_scaled, X2_scaler, metric='euclidean')
len(distances12)

from scipy.spatial import distance

#bray_curtis_distance = distance.braycurtis(X1,X2)

# Calculate Bray-Curtis distance between each pair of samples
bray_curtis_distances = []
for i in range(X1.shape[0]):
    for j in range(X2.shape[0]):
        distance_value = distance.braycurtis(X1.iloc[i], X2.iloc[j])
        bray_curtis_distances.append(distance_value)

len(bray_curtis_distances)
X1.iloc[i]
X2