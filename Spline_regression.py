from scipy.interpolate import UnivariateSpline
from sklearn.metrics import mean_squared_error
import numpy as np
import skopt

# Generate synthetic data for demonstration (Replace with your data)
X = np.random.rand(100, 1) * 10
y = np.sin(X) + np.random.randn(100, 1)

# Define a function to create and evaluate a spline regression model
def spline_regression_model(smoothing_factor):
    spline = UnivariateSpline(X[:, 0], y[:, 0], s=smoothing_factor)
    y_pred = spline(X[:, 0])
    mse = mean_squared_error(y, y_pred)
    return -mse  # Negative because BayesSearchCV seeks to maximize the score

# Define hyperparameter search space for spline regression
spline_param_dist = {
    'smoothing_factor': (0.1, 10.0),  # Adjust the range as needed
}

# Initialize BayesSearchCV for the Spline Regression model
spline_search = skopt.BayesSearchCV(spline_regression_model, spline_param_dist, n_iter=10, cv=5, scoring='neg_mean_squared_error', verbose=3)
parameters = spline_search.best_estimator_
print(spline_search)
# Fit the Bayesian search model on the training data
spline_search.fit(X, y)

# Get the best hyperparameters for the Spline Regression model
best_spline_params = spline_search.best_params_
print("Best Spline Regression Params:", best_spline_params)

#######################################




import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
from scipy.interpolate import UnivariateSpline

# Generate synthetic data for demonstration
np.random.seed(0)
X = np.sort(5 * np.random.rand(80, 1), axis=0)
y = np.sin(X).ravel() + np.random.randn(80)

# Create a spline regression model
def fit_spline_regression(X, y, smoothing_factor):
    spline = UnivariateSpline(X[:, 0], y, s=smoothing_factor)
    return spline

# Define a function to evaluate the spline model
def evaluate_spline_regression(spline, X, y):
    y_pred = spline(X[:, 0])
    mse = mean_squared_error(y, y_pred)
    return mse

# Hyperparameter tuning using cross-validation
smoothing_factors = np.linspace(0.01, 100, 1000)  # Adjust the range as needed
best_mse = float('inf')
best_spline = None

for smoothing_factor in smoothing_factors:
    spline = fit_spline_regression(X, y, smoothing_factor)
    mse = evaluate_spline_regression(spline, X, y)
    if mse < best_mse:
        best_mse = mse
        best_spline = spline
    print(smoothing_factor)

# Plot the data and fitted spline
plt.scatter(X, y, label='Data')
plt.plot(X, best_spline(X[:, 0]), color='red', label='Spline Regression')
plt.xlabel('X')
plt.ylabel('y')
plt.legend()
plt.title('Spline Regression Example')
plt.show()

# Print the best smoothing factor and corresponding MSE
print(f'Best Smoothing Factor: {smoothing_factors[np.argmin(best_mse)]:.2f}', smoothing_factor)
print(f'Best Mean Squared Error: {np.min(best_mse):.2f}', best_mse)
