from sklearn.metrics import mean_squared_error
from sklearn.cluster import KMeans
import skopt
from sklearn.linear_model import BayesianRidge
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_regression
from sklearn.metrics import mean_squared_error, explained_variance_score, r2_score, mean_absolute_error, median_absolute_error
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.model_selection import KFold, learning_curve
from sklearn.preprocessing import StandardScaler, RobustScaler, PowerTransformer
from sklearn.neighbors import KNeighborsRegressor, NearestNeighbors
from sklearn.metrics import r2_score, mean_squared_error, explained_variance_score
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import BayesianRidge
from sklearn.feature_selection import RFE
from sklearn.metrics import mean_squared_error
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.datasets import load_diabetes
from sklearn.model_selection import KFold, GridSearchCV, cross_val_score
from sklearn.linear_model import BayesianRidge
from sklearn.feature_selection import RFECV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import BayesianRidge
from sklearn.model_selection import KFold
from sklearn.feature_selection import RFECV
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import BaggingRegressor
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.metrics import mean_squared_error, explained_variance_score, r2_score, mean_absolute_error, median_absolute_error
from sklearn.preprocessing import PowerTransformer
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import ElasticNet
from skopt import BayesSearchCV
import pandas as pd
import numpy as np

data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T2.txt',sep='\s+')
#data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_patient_T2.txtt',sep='\s+')
feature_data_3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T2_Metadata.txt',sep='\s+')
onecolumn = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/one_column_patient2.csv', sep ='\s+')
#group4 = pd.concat([data_group3, feature_data_3], axis=0)
data2 = pd.concat([onecolumn, feature_data_3], axis='columns')
data11 = pd.concat([data2,  data_group3], axis= 'columns')
#data11.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Patients_after_therapy.txt', sep='\t', index=False)
selected_features= pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Patient_T2_MI_kfold.txt', sep ='\s+')
selected_predictors = pd.concat([data11[selected_features.iloc[:,0]], data11['BMI']], axis='columns')

constant = 0.0000009
from sklearn.experimental import enable_iterative_imputer
#from sklearn.impute import IterativeImputer
#imputer = IterativeImputer(random_state=0)
#data11_imputed = imputer.fit_transform(data11)
#data11_ = pd.DataFrame(data11_imputed, columns=data11.columns)
data11_ = selected_predictors.fillna(constant)
#data = np.log(data11_.replace(0,constant))
dataas = (data11_.replace(0,constant))
list_of_feature = []
X = dataas.drop(['BMI'], axis= 1)
k = dataas['BMI']

X = data11.drop(['BMI'], axis= 1)
k = data11['BMI']


X

scaler = StandardScaler()
dataas_scaled = pd.DataFrame(scaler.fit_transform(dataas), columns=dataas.columns)

dataas_scaled
X = dataas_scaled.drop(['BMI'], axis= 1)
y = dataas_scaled['BMI']
Y= y.values.reshape(-1,1)

clusterz =[]
import numpy as np
import pandas as pd
from sklearn.cluster import AffinityPropagation
from sklearn.metrics import mean_squared_error
def compute_AFOM_with_AP(X, y):
    #m = len(X.columns)  # m is number of features/variables
    #n = len(X)   # n is number of data points or observation or rows ,
    X = X.values
    n,m=X.shape
    total_rmse = 0
    for p in range(m):
        # Create a clustering model without using variable p
        # X_without_p = np.delete(X, p, axis=1) # As I am not dropping from X so it is commented
        model = AffinityPropagation(random_state=42)
        clusters = model.fit_predict(y)
        k_val = len(np.unique(clusters))  # Number of clusters formed by AffinityPropagation
        # For each cluster, compute the mean of variable p
        cluster_means = [np.mean(X[clusters == r, p]) for r in range(k_val)]
        # Compute squared differences and sum to get RMSE for variable p
        rmse = mean_squared_error(X[:, p], [cluster_means[r] for r in clusters], squared=False)
        total_rmse += rmse
        clusterz.append(clusters)
    afom = total_rmse
    afom_adjusted = afom / max(1, (k_val - 1) / n+1) # because my X does not have  total features.
    #afom_adjusted = afom / ((k_val - 1) / n)
    return afom_adjusted
X_df = pd.DataFrame(X)
#type(Y)
afom_result = compute_AFOM_with_AP(X_df, Y)
print(afom_result)

clusterz

import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

from sklearn.decomposition import PCA
# Function to visualize clusters using PCA reduced data
def visualize_clusters(X, clusters, feature_excluded):
    pca = PCA(n_components=2)
    reduced_data = pca.fit_transform(X)
    plt.figure(figsize=(10, 7))
    # Scatter plot of the reduced data
    plt.scatter(reduced_data[:, 0], reduced_data[:, 1], c=clusters, cmap='rainbow', edgecolor='k', s=100)
    plt.title(f'Clusters excluding feature: {feature_excluded}')
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.colorbar().set_label('Cluster ID')
    plt.show()
# Iterate through each set of clusters and visualize
for p, current_clusters in enumerate(clusterz):
    feature_excluded = X_df.columns[p]
    visualize_clusters(X_df.values, current_clusters, feature_excluded)

visualize_clusters(X_df.values, clusterz[0])


def visualize_clusters(X, clusters, excluded_feature):
    pca = PCA(n_components=2)
    reduced_data = pca.fit_transform(X)

    plt.figure(figsize=(12, 9))
    plt.scatter(reduced_data[:, 0], reduced_data[:, 1], c=clusters, cmap='rainbow', edgecolor='k', s=100)

    # Add annotations
    for i, txt in enumerate(clusters):
        plt.annotate(txt, (reduced_data[i, 0], reduced_data[i, 1]), fontsize=9, ha='center', va='center', color='white',
                     weight='bold')

    plt.title(f'Clusters using Affinity Propagation (Excluding: {excluded_feature})')
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.colorbar().set_label('Cluster ID')
    plt.show()

for p, current_clusters in enumerate(clusterz):
    feature_excluded = X_df.columns[p]
    visualize_clusters(X_df.values, current_clusters, feature_excluded)
visualize_clusters(X_df.values, current_clusters, feature_excluded)


def visualize_clusters(X, clusters, feature_names):
    pca = PCA(n_components=2)
    reduced_data = pca.fit_transform(X)
    plt.figure(figsize=(12, 9))
    plt.scatter(reduced_data[:, 0], reduced_data[:, 1], c=clusters, cmap='rainbow', edgecolor='k', s=100)
    # Add annotations
    for i, txt in enumerate(feature_names):
        plt.annotate(txt, (reduced_data[i, 0], reduced_data[i, 1]), fontsize=9, ha='center', va='center', color='black',
                     weight='bold')
    plt.title('Clusters using Affinity Propagation')
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.colorbar().set_label('Cluster ID')
    plt.show()
# Create a new list `all_clusters` to save clusters for each feature
all_clusters = []
def compute_AFOM_with_AP(X, y):
    X = X.values
    n, m = X.shape
    total_rmse = 0
    for p in range(m):
        model = AffinityPropagation(random_state=42)
        clusters = model.fit_predict(y)
        all_clusters.append(clusters)  # Storing clusters for each feature
        k_val = len(np.unique(clusters))
        cluster_means = [np.mean(X[clusters == r, p]) for r in range(k_val)]
        rmse = mean_squared_error(X[:, p], [cluster_means[r] for r in clusters], squared=False)
        total_rmse += rmse
    afom = total_rmse
    afom_adjusted = afom / max(1, (k_val - 1) / n + 1)
    return afom_adjusted
X_df = pd.DataFrame(X)
afom_result = compute_AFOM_with_AP(X_df, Y)
# After running compute_AFOM_with_AP, you'd call visualize_clusters for each feature
for i, col in enumerate(X_df.columns):
    print(f"Visualizing clusters excluding feature: {col}")
    visualize_clusters(X_df.drop(columns=col).values, all_clusters[i], X_df.columns.tolist())

#############

def visualize_clusters(X, clusters, feature_names):
    pca = PCA(n_components=2)
    reduced_data = pca.fit_transform(X)

    plt.figure(figsize=(12, 9))

    # Create a scatter plot for each cluster with a unique label
    unique_clusters = np.unique(clusters)
    for clust in unique_clusters:
        cluster_mask = clusters == clust
        plt.scatter(reduced_data[cluster_mask, 0], reduced_data[cluster_mask, 1], label=feature_names[clust],
                    edgecolor='k', s=100)

    plt.title('Clusters using Affinity Propagation')
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.legend(title="Feature Excluded")
    plt.colorbar().set_label('Cluster ID')
    plt.show()
# Create a new list `all_clusters` to save clusters for each feature
all_clusters = []
def compute_AFOM_with_AP(X, y):
    X = X.values
    n, m = X.shape
    total_rmse = 0
    for p in range(m):
        model = AffinityPropagation(random_state=42)
        clusters = model.fit_predict(y)
        all_clusters.append(clusters)  # Storing clusters for each feature
        k_val = len(np.unique(clusters))
        cluster_means = [np.mean(X[clusters == r, p]) for r in range(k_val)]
        rmse = mean_squared_error(X[:, p], [cluster_means[r] for r in clusters], squared=False)
        total_rmse += rmse
    afom = total_rmse
    afom_adjusted = afom / max(1, (k_val - 1) / n + 1)
    return afom_adjusted
X_df = pd.DataFrame(X)
afom_result = compute_AFOM_with_AP(X_df, Y)
# After running compute_AFOM_with_AP, you'd call visualize_clusters for each feature
for i, col in enumerate(X_df.columns):
    print(f"Visualizing clusters excluding feature: {col}")
    visualize_clusters(X_df.drop(columns=col).values, all_clusters[i], X_df.columns.tolist())


#### Comparison of Affinity clusters and Y ######
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.cluster import AffinityPropagation

def visualize_clusters_with_pca(X, Y):
    # Compute clusters using AffinityPropagation on Y
    model = AffinityPropagation(random_state=42)
    clusters_Y = model.fit_predict(Y)
    # Apply PCA to X for visualization
    pca = PCA(n_components=2)
    reduced_X = pca.fit_transform(X)
    plt.figure(figsize=(12, 9))
    plt.scatter(reduced_X[:, 0], reduced_X[:, 1], c=clusters_Y, edgecolor='k', s=100, cmap='rainbow')
    plt.title('PCA of X with Clusters from Affinity Propagation on Y')
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.colorbar().set_label('Cluster ID')
    plt.show()
X_df = pd.DataFrame(X)
visualize_clusters_with_pca(X_df.values, Y)


########### Anotation of plot ######

import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.cluster import AffinityPropagation
from adjustText import adjust_text
def visualize_clusters_with_pca_and_annotations(X_df, Y):
    # Compute clusters using AffinityPropagation on Y
    model = AffinityPropagation(random_state=42)
    clusters_Y = model.fit_predict(Y)
    # Apply PCA to X for visualization
    pca = PCA(n_components=2)
    reduced_X = pca.fit_transform(X_df.values)
    plt.figure(figsize=(14, 12))
    scatter = plt.scatter(reduced_X[:, 0], reduced_X[:, 1], c=clusters_Y, edgecolor='k', s=100, cmap='rainbow')
    # Annotate the points
    texts = []
    for i, column_name in enumerate(X_df.columns):
        texts.append(plt.text(reduced_X[i, 0], reduced_X[i, 1], column_name))
    # Adjust text to minimize overlaps
    adjust_text(texts)
    plt.title('PCA of X with Clusters from Affinity Propagation on Y')
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.colorbar(scatter).set_label('Cluster ID')
    plt.show()
# Use your data for visualization
visualize_clusters_with_pca_and_annotations(X_df, Y)

###########################

import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.cluster import AffinityPropagation

def visualize_clusters_with_pca_and_legends(X_df, Y):
    # Compute clusters using AffinityPropagation on Y
    model = AffinityPropagation(random_state=42)
    clusters_Y = model.fit_predict(Y)

    # Apply PCA to X for visualization
    pca = PCA(n_components=2)
    reduced_X = pca.fit_transform(X_df.values)

    plt.figure(figsize=(14, 12))

    # Create an empty list to hold the legend handles
    legend_handles = []

    # Loop through unique clusters and plot them with labels
    unique_clusters = np.unique(clusters_Y)
    for cluster in unique_clusters:
        mask = clusters_Y == cluster
        scatter = plt.scatter(reduced_X[mask, 0], reduced_X[mask, 1], edgecolor='k', s=100, label=", ".join(X_df.columns[mask]))

    plt.title('PCA of X with Clusters from Affinity Propagation on Y')
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.legend(title="Columns in Cluster")
    plt.show()

# Use your data for visualization
visualize_clusters_with_pca_and_legends(X_df, Y)

################

import numpy as np


def visualize_clusters_with_pca_and_legends(X_df, Y):
    # Compute clusters using AffinityPropagation on Y
    model = AffinityPropagation(random_state=42)
    clusters_Y = model.fit_predict(Y)

    # Apply PCA to X for visualization
    pca = PCA(n_components=2)
    reduced_X = pca.fit_transform(X_df.values)

    plt.figure(figsize=(14, 12))

    # Create an empty list to hold the legend handles
    legend_handles = []

    # Loop through unique clusters and plot them with labels
    unique_clusters = np.unique(clusters_Y)
    for cluster in unique_clusters:
        mask = clusters_Y == cluster

        # Determine the column (feature) that is closest to the mean of the cluster for labeling
        cluster_mean = np.mean(Y[mask], axis=0)
        closest_feature_idx = np.argmin(np.linalg.norm(X_df.values - cluster_mean, axis=0))
        label = X_df.columns[closest_feature_idx]

        scatter = plt.scatter(reduced_X[mask, 0], reduced_X[mask, 1], edgecolor='k', s=100, label=label)

    plt.title('PCA of X with Clusters from Affinity Propagation on Y')
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.legend(title="Representative Column for Cluster")
    plt.show()


# Use your data for visualization
visualize_clusters_with_pca_and_legends(X_df, Y)


###########

import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.cluster import AffinityPropagation
from adjustText import adjust_text
def visualize_clusters_with_pca_and_annotations(X_df, Y):
    # Compute clusters using AffinityPropagation on Y
    model = AffinityPropagation(random_state=42)
    clusters_Y = model.fit_predict(Y)
    # Apply PCA to X for visualization
    pca = PCA(n_components=2)
    reduced_X = pca.fit_transform(X_df.values)
    plt.figure(figsize=(14, 12))
    scatter = plt.scatter(reduced_X[:, 0], reduced_X[:, 1], c=clusters_Y, edgecolor='k', s=100, cmap='rainbow')
    # Annotate the points
    texts = []
    for i, column_name in enumerate(X_df.columns):
        texts.append(plt.text(reduced_X[i, 0], reduced_X[i, 1], column_name))
    # Adjust text to minimize overlaps
    #adjust_text(texts)

    plt.title('PCA of X with Clusters from Affinity Propagation on Y')
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.colorbar(scatter).set_label('Cluster ID')
    plt.legend(title='Clustered by Affinity')
    plt.show()
# Use your data for visualization
visualize_clusters_with_pca_and_annotations(X_df, Y)


import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.cluster import AffinityPropagation
from adjustText import adjust_text
def visualize_clusters_with_pca_and_annotations(X_df, Y):
    # Compute clusters using AffinityPropagation on Y
    model = AffinityPropagation(random_state=42)
    clusters_Y = model.fit_predict(Y)
    # Apply PCA to X for visualization
    pca = PCA(n_components=2)
    reduced_X = pca.fit_transform(X_df.values)
    plt.figure(figsize=(14, 12))
    scatter = plt.scatter(reduced_X[:, 0], reduced_X[:, 1], c=clusters_Y, edgecolor='k', s=100, cmap='rainbow')
    # Annotate the points
    texts = []
    for i, column_name in enumerate(X_df.columns):
        texts.append(plt.text(reduced_X[i, 0], reduced_X[i, 1], column_name))
    # Loop through unique clusters and plot them with labels
    unique_clusters = np.unique(clusters_Y)
    #for cluster in unique_clusters:
    #    mask = clusters_Y == cluster
    #    scatter = plt.scatter(reduced_X[mask, 0], reduced_X[mask, 1], edgecolor='k', s=100, label=", ".join(X_df.columns[mask]))
    # Adjust text to minimize overlaps
    #adjust_text(texts)
    plt.title('PCA of X with Clusters from Affinity Propagation on Y')
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.colorbar(scatter).set_label('Cluster ID')
    #plt.legend(title='Clustered by Affinity')
    plt.show()
    plt.tight_layout()
# Use your data for visualization
visualize_clusters_with_pca_and_annotations(X_df, Y)



'''
def compute_AFOM(X, k):
    n, m = X.shape  # n is number of data points, m is number of features/variables
    total_rmse = 0
    # Iterate over all variables/features to compute RMSE
    for p in range(m):
        # Create a clustering model without using variable p
        X_without_p = np.delete(X, p, axis=1)
        model = KMeans(n_clusters=k)
        clusters = model.fit_predict(X_without_p)
        # For each cluster, compute the mean of variable p
        cluster_means = [np.mean(X[clusters == r, p]) for r in range(k)]
        # Compute squared differences and sum to get RMSE for variable p
        rmse = mean_squared_error(X[:, p], [cluster_means[r] for r in clusters], squared=False)
        total_rmse += rmse
    # Aggregate the RMSE values to get AFOM
    afom = total_rmse
    # Adjust for cluster size
    afom_adjusted = afom / ((k - 1) / n)
    return afom_adjusted

def evaluate_clusters(X, k_range):
    results = {}
    for k in k_range:
        results[k] = compute_AFOM(X, k)
    return results
'''

#X = np.random.rand(100, 5)  # 100 data points, 5 features
#k_values = range(2, 11)  # Evaluating cluster sizes from 2 to 10
#afom_results = evaluate_clusters(X, k_values)
#print(afom_results)

#X = np.random.rand(100, 5)  # 100 data points, 5 features
#k = 3  # Number of clusters
#print(compute_AFOM(X, k))



################

from sklearn.cluster import KMeans
def compute_AFOM(X, k_val):
    n, m = X.shape  # n is number of data points, m is number of features/variables
    total_rmse = 0

    for p in range(m):
        # Create a clustering model without using variable p
        X_without_p = np.delete(X, p, axis=1)
        model = KMeans(n_clusters=k_val, n_init=50)
        clusters = model.fit_predict(X_without_p)
        # For each cluster, compute the mean of variable p
        cluster_means = [np.mean(X[clusters == r, p]) for r in range(k_val)]
        # Compute squared differences and sum to get RMSE for variable p
        rmse = mean_squared_error(X[:, p], [cluster_means[r] for r in clusters], squared=False)
        total_rmse += rmse
    afom = total_rmse
    afom_adjusted = afom / ((k_val - 1) / n)
    return afom_adjusted
def evaluate_clusters(X, k_range):
    results = {}
    for k_val in k_range:
        results[k_val] = compute_AFOM(X, k_val)
    return results
# Example usage:
# Assuming myX and k are pandas dataframes
# Convert them to numpy arrays for computation
myX_np = X.values
myX_np
k_np = k.values.ravel()

# Assuming the range of clusters you're evaluating is from 2 to the length of k
k_values = range(2, len(k_np) + 1)
afom_results = evaluate_clusters(myX_np, k_values)
print(afom_results)





import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

# Define the AFOM function and evaluation function
def compute_AFOM(X, k_val):
    n, m = X.shape
    total_rmse = 0

    for p in range(m):
        X_without_p = np.delete(X, p, axis=1)
        model = KMeans(n_clusters=k_val, n_init=50)
        clusters = model.fit_predict(X_without_p)
        cluster_means = [np.mean(X[clusters == r, p]) for r in range(k_val)]
        rmse = mean_squared_error(X[:, p], [cluster_means[r] for r in clusters], squared=False)
        total_rmse += rmse

    afom = total_rmse
    afom_adjusted = afom / ((k_val - 1) / n)
    return afom_adjusted

def evaluate_clusters(X, k_range):
    results = {}
    for k_val in k_range:
        results[k_val] = compute_AFOM(X, k_val)
    return results

# Generate synthetic data
np.random.seed(0)
myX = np.random.rand(50, 7) * 100  # 50 samples, 7 features

# Define k - you mentioned it's a 1D array with length equal to number of samples, so let's generate random values for it
k = np.random.rand(50) * 20

# Convert to numpy arrays (if they aren't already)
myX_np = np.array(myX)
k_np = np.array(k).ravel()

# Evaluate clusters
k_values = range(2, len(k_np) + 1)
afom_results = evaluate_clusters(myX_np, k_values)

# Print and plot the results
print(afom_results)
plt.plot(list(afom_results.keys()), list(afom_results.values()), '-o')
plt.xlabel('Number of Clusters, k')
plt.ylabel('Adjusted AFOM')
plt.title('AFOM for different k values')
plt.show()

