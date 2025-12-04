import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
#Find the correlation between the functions
# Define the quintic functions
def quintic_function_1(x):
    return x**5 + 3*x**4 - 2*x**3 + 4*x**2 - 3*x + 1

def quintic_function_2(x):
    return x**5 - 2*x**4 + 4*x**3 - x**2 + 2*x - 3

# Time points
T1 = 1
T2 = 30

# Generate x values
x_values = np.linspace(-5, 5, 100)
#x_values = [1.308964529593601, 1.335597897273791, 1.8009177596535042, 2.1973619867619063, 2.3351132573045286, 2.8629778724741963, 2.9805358109642155, 3.7688398330393476, 3.823416406154491, 4.465236905988578, 5.076821984316876, 5.426221205400025, 5.435390069683368, 7.922553659686687, 8.459041373408548, 8.996948078031402, 31.804061370264936]
# Calculate the y values for each function at T1 and T2
y_values_T1_func1 = quintic_function_1(x_values)
y_values_T2_func1 = quintic_function_1(x_values)
y_values_T1_func2 = quintic_function_2(x_values)
y_values_T2_func2 = quintic_function_2(x_values)

# Create the 3D plot
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')

# Plot the first function at T1
ax.plot(x_values, y_values_T1_func1, T1, label='Function 1 at T1')

# Plot the first function at T2
#ax.plot(x_values, y_values_T2_func1, T2, label='Function 1 at T2')

# Plot the second function at T1
#ax.plot(x_values, y_values_T1_func2, T1, label='Function 2 at T1')

# Plot the second function at T2
ax.plot(x_values, y_values_T2_func2, T2, label='Function 2 at T2')

# Set labels for the axes
ax.set_xlabel('X Label')
ax.set_ylabel('Y Label')
ax.set_zlabel('Time')

# Add a legend
ax.legend()

# Show the plot
plt.show()
