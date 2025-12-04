import pandas as pd
import numpy as np


class LassoRegression:
    """
    This class implements the Lasso Regression model from scratch.
    Lasso regression is a type of linear regression that uses shrinkage.
    Shrinkage is where data values are shrunk towards a central point, like the mean.
    A tuning parameter, lambda controls the strength of the L1 penalty.
    """

    def __init__(self, learning_rate= 0.01, n_iters= 100, lambda_l= 1):
        self.lr = learning_rate
        self.iterations = n_iters
        self.lambda_l = lambda_l
        self.theta = None
        self.bias = None
        self.loss = []

    def _linear_model(self, X):
        """
        Compute the linear model for the given feature matrix.

        Args:
            X (numpy.ndarray): the feature matrix to compute.

        Returns:
            numpy.ndarray: the computed linear model.
        """
        return np.dot(X, self.theta) + self.bias

    def _initialize_parameters(self, n_features):
        """
        Initialize the weights and bias with random values.

        Args:
            n_features (int): the number of features in the dataset.
        """
        self.theta = np.random.random_sample(n_features)
        self.bias = np.random.random_sample()

    def _compute_theta_derivative(self, X, y, linear_model):
        """
        Compute the derivative of theta for the given feature matrix, target vector, and linear model.

        Args:
            X (numpy.ndarray): the feature matrix.
            y (numpy.ndarray): the target vector.
            linear_model (numpy.ndarray): the computed linear model.

        Returns:
            numpy.ndarray: the computed derivative of theta.
        """
        n_samples, n_features = X.shape
        d_theta = np.zeros(n_features)

        for j in range(n_features):
            if self.theta[j] > 0:
            #This condition checks whether the current value of the feature coefficient (theta) is positive.
                d_theta[j] = -(2/n_samples) * (np.dot(X[:, j], (y - linear_model)) + self.lambda_l)
            else:
                d_theta[j] = -(2/n_samples) * (np.dot(X[:, j], (y - linear_model)) - self.lambda_l)

        return d_theta



    def _compute_bias_derivative(self, X, y, linear_model):
        """
        Compute the derivative of the bias for the given feature matrix, target vector, and linear model.

        Args:
            X (numpy.ndarray): The feature matrix.
            y (numpy.ndarray): The target vector.
            linear_model (numpy.ndarray): The predicted target values (linear model output).

        Returns:
            float: The derivative of the bias.
        """
        d_bias = -(2/X.shape[0]) * np.sum(y - linear_model)
        return d_bias

    def _validate_inputs(self, X, y):
        """
        Validate the dimensions of the feature matrix and the target vector.

        Args:
            X (numpy.ndarray): The feature matrix.
            y (numpy.ndarray): The target vector.

        Raises:
            AssertionError: If the number of samples in the feature matrix and the target vector is not equal.
        """
        assert X.shape[0] == y.shape[0], 'The number of samples in the feature matrix and the target vector should be equal.'

    def _calculate_cost(self, y, z):
        """
        Calculate the Lasso cost (error) for the given target, prediction, and lambda.

        Args:
            y (numpy.ndarray): The true target values.
            z (numpy.ndarray): The predicted target values.

        Returns:
            float: The calculated Lasso cost (root mean squared error + L1 penalty).
        """
        n_samples = y.shape[0]
        lasso_loss = (1/n_samples) * np.sum(np.square(y - z)) + (self.lambda_l * np.sum(np.abs(self.theta)))
        return np.sqrt(lasso_loss)

    def fit(self, X, y):
        self._validate_inputs(X, y)
        self._initialize_parameters(X.shape[1])

        for _ in range(self.iterations):
            linear_model = self._linear_model(X)
            d_theta = self._compute_theta_derivative(X, y, linear_model)
            d_bias = self._compute_bias_derivative(X, y, linear_model)
            self.theta -= self.lr * d_theta
            self.bias -= self.lr * d_bias
            self.loss.append(self._calculate_cost(y, linear_model))

    def predict(self, X):
        """
        Predict the target value for the given feature matrix.

        Args:
            X (numpy.ndarray): the feature matrix to predict.

        Returns:
            numpy.ndarray: the predicted target values.
        """
        return self._linear_model(X)

    def cost(self):
        """
        Return the computed loss for the model.

        Returns:
            list: the list of loss values for each iteration.
        """
        return self.loss

################                        ######################################
################                        ######################################
##############################################################################

import pandas as pd
from matplotlib import pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D


def my_plot(cost):
    iterations = [i for i in range(1, 1001)]
    fig, ax = plt.subplots()
    ax.plot(iterations, cost, color='red')
    ax.set_xlabel('Iterations')
    ax.set_ylabel('Cost')
    ax.set_title('Cost vs Iterations')


def surface_plot(X, y, prediction, degree):
    fig = plt.figure(figsize=[12, 12])
    ax = fig.add_subplot(5, 2, degree, projection='3d')

    ax.scatter(X[:, 0], X[:, 1], y, zdir='z', s=20, c='#9467bd', depthshade=True)

    Y_plot = np.asarray(prediction)  # converting the prediction data to a numpy array.
    X = np.asarray(X)

    #ax.plot_trisurf(X[:, 0], X[:, 1], Y_plot, cmap='viridis')
    ax.scatter(X[:,0],X[:,1],Y_plot,cmap='viridis')
    ax.set_xlabel('$Age$', fontsize=10, rotation=150)
    ax.set_ylabel('$BMI$', fontsize=10, rotation=150)
    ax.set_zlabel('$Insurance$', fontsize=10, rotation=60)
    ax.set_title('Degree: ' + str(degree), fontsize=20)
    plt.show()


def generate_similar_data(num_samples=100, seed=None):
    np.random.seed(seed)

    age_mean = 35
    age_std = 10
    bmi_mean = 30
    bmi_std = 5
    children_mean = 1
    children_std = 1

    age = np.random.normal(age_mean, age_std, num_samples)
    bmi = np.random.normal(bmi_mean, bmi_std, num_samples)
    children = np.random.normal(children_mean, children_std, num_samples).astype(int)

    data = pd.DataFrame({'age': age, 'bmi': bmi, 'children': children})

    return data

from sklearn.preprocessing import PolynomialFeatures
#  This class is used to generate a new feature matrix consisting of all polynomial combinations of the features

# Generate 30 samples of similar data
data = generate_similar_data(num_samples=10000, seed=42)
#print(data)

poly = PolynomialFeatures(4, include_bias= False)


#print ("poly  ===== ",poly)
X = data.iloc[:, :2] # it will select the first 2 rows # yes you should know the shape of your data
#print("X head", X.shape, "data shape", data.shape)

#X.head()


X = poly.fit_transform(X)
""" standardizing features.
first subtracts the mean of each feature (column-wise, as specified by axis=0), and then divides the result by the standard deviation of each feature. This process is also known as z-score normalization or standard scaling. The outcome is that your features will have a mean of 0 and a standard deviation of 1. 
"""
X = (X - X.mean(axis= 0)) / X.std(axis= 0)

y = data.iloc[:, 2]  # it will select the  column at second index means the third row

print("y head")
#y.head()

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y)

y_train = y_train.to_numpy()

y_test = y_test.to_numpy()


lasso = LassoRegression(learning_rate= 0.001, n_iters= 1000, lambda_l= 100)
lasso.fit(X_train, y_train)
y_predicted_l = lasso.predict(X_train)
cost_lasso = lasso.cost()


#my_plot(cost_lasso)

surface_plot(X_train, y_train, y_predicted_l, 4)

print ("X_train", X_train.shape, "y_train", y_train.shape, "y_predicted " ,y_predicted_l.shape)
