import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Step 1: Data Preprocessing and Baseline Assumptions
# ---------------------------------------------------

# Sample data (replace this with your actual dataset)
data = np.random.rand(100, 5)

# Standardization (optional)
scaler = StandardScaler()
data_standardized = scaler.fit_transform(data)

# Step 2: Calculating PCA
# ------------------------

# Calculate the covariance matrix
covariance_matrix = np.cov(data_standardized.T)

# Calculate eigenvectors and eigenvalues
eigenvalues, eigenvectors = np.linalg.eig(covariance_matrix)

# Sort eigenvectors in descending order of eigenvalues
eigenvectors = eigenvectors[:, np.argsort(eigenvalues)[::-1]]

# Step 3: Selecting Principal Components (PCs)
# --------------------------------------------

# Choose the number of principal components to retain
num_pcs = 2

# Select the top num_pcs eigenvectors
selected_eigenvectors = eigenvectors[:, :num_pcs]

# Project data onto the selected principal components
data_projected = np.dot(data_standardized, selected_eigenvectors)

# Step 4: Visualization
# ---------------------

# Biplot
plt.scatter(data_projected[:, 0], data_projected[:, 1])
for i in range(data.shape[1]):
    plt.arrow(0, 0, selected_eigenvectors[i, 0], selected_eigenvectors[i, 1], color='r', alpha=0.5)
    plt.text(selected_eigenvectors[i, 0], selected_eigenvectors[i, 1], f'Feature {i+1}', color='r')

plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.title('Biplot')
plt.grid()
plt.show()

# Scree plot
explained_variance_ratio = eigenvalues / np.sum(eigenvalues)
plt.bar(range(1, len(explained_variance_ratio)+1), explained_variance_ratio)
plt.xlabel('Principal Component')
plt.ylabel('Explained Variance Ratio')
plt.title('Scree Plot')
plt.grid()
plt.show()






import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Generate synthetic data
np.random.seed(42)
X = np.random.rand(60, 1) * 10
y = 2 * X + np.random.randn(60, 1) * 2
#print (X)

# Split the data into training and testing sets (optional but recommended)
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Fit the linear regression model on the training data
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions on the testing data
y_pred = model.predict(X_test)

# Calculate the variance explained (R-squared) on the testing data
r_squared = r2_score(y_test, y_pred)
print("Variance Explained (R-squared):", r_squared)

# Visualize the data and the linear regression model
plt.scatter(X, y, label="Original Data")
plt.plot(X_test, y_pred, color='red', label="Linear Regression Model")
plt.xlabel("X")
plt.ylabel("y")
plt.legend()
plt.title("Linear Regression Model")
plt.show()
