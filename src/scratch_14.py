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
import pandas as pd
# Generate synthetic data
np.random.seed(0)
myX = pd.DataFrame(np.random.rand(50, 7) * 100)  # 50 samples, 7 features
# Define k - you mentioned it's a 1D array with length equal to number of samples, so let's generate random values for it
k = pd.DataFrame(np.random.rand(50) * 20)
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_ = scaler.fit_transform(myX)
k_ = scaler.fit_transform(k.values.reshape(-1,1))
# Convert to numpy arrays (if they aren't already)
myX_np = np.array(X_)
myX_np
k_np = np.array(k).ravel()
k_np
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
