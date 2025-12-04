import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

# Generate sample data
np.random.seed(1)
n = 100  # Number of observations
groups = np.repeat(['Group 1', 'Group 2'], n // 2)  # Random factor (group)
fixed_factor = np.random.normal(0, 1, n)  # Fixed factor
random_factor = np.random.normal(0, 0.5, n)  # Random factor (intercept)
error = np.random.normal(0, 0.2, n)  # Error term
outcome = 2 + 1.5 * fixed_factor + 0.5 * random_factor + error  # Outcome variable

# Create a DataFrame with the generated data
data = pd.DataFrame({'outcome': outcome, 'fixed_factor': fixed_factor,
                     'random_factor': random_factor, 'group': groups})

# Specify the LME formula
formula = "outcome ~ fixed_factor"

# Fit the LME model
lme_model = sm.MixedLM.from_formula(formula, data=data, groups=data['group'])
lme_result = lme_model.fit()

# Print the model summary
print(lme_result.summary())


import matplotlib.pyplot as plt

# Extract the random effects
random_effects = lme_result.random_effects

# Plot the random effects for each group
for group, effect in random_effects.items():
    plt.scatter(data[data['group'] == group]['fixed_factor'], effect, label=group)

# Plot the fixed effects
plt.plot(data['fixed_factor'], lme_result.fittedvalues, color='red', label='Fixed Effects')

# Add labels and legend
plt.xlabel('Fixed Factor')
plt.ylabel('Outcome')
plt.legend()

# Show the plot
plt.show()



import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt

# Generate sample data
np.random.seed(1)
n = 100  # Number of observations
groups = np.repeat(['Group 1', 'Group 2'], n // 2)  # Random factor (group)
fixed_factor = np.random.normal(0, 1, n)  # Fixed factor
random_factor = np.random.normal(0, 0.5, n)  # Random factor (intercept)
error = np.random.normal(0, 0.2, n)  # Error term
outcome = 2 + 1.5 * fixed_factor + 0.5 * random_factor + error  # Outcome variable

# Create a DataFrame with the generated data
data = pd.DataFrame({'outcome': outcome, 'fixed_factor': fixed_factor,
                     'random_factor': random_factor, 'group': groups})

# Specify the LME formula
formula = "outcome ~ fixed_factor"

# Fit the LME model
lme_model = sm.MixedLM(data['outcome'], pd.DataFrame(data['fixed_factor']), groups=data['group'])
lme_result = lme_model.fit()

# Print the model summary
print(lme_result.summary())

# Extract the random effects
random_effects = lme_result.random_effects

# Plot the random effects for each group
for group, effect in random_effects.items():
    x_values = data[data['group'] == group]['fixed_factor']
    y_values = [val[0] for val in effect.values()]  # Extract the effect values

    plt.scatter(x_values, y_values, label=group)

# Plot the fixed effects
plt.plot(data['fixed_factor'], lme_result.fittedvalues, color='red', label='Fixed Effects')

# Add labels and legend
plt.xlabel('Fixed Factor')
plt.ylabel('Outcome')
plt.legend()

# Show the plot
plt.show()




import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt

# Generate sample data
np.random.seed(1)
n = 100  # Number of observations
groups = np.repeat(['Group 1', 'Group 2'], n // 2)  # Random factor (group)
fixed_factor = np.random.normal(0, 1, n)  # Fixed factor
random_factor = np.random.normal(0, 0.5, n)  # Random factor (intercept)
error = np.random.normal(0, 0.2, n)  # Error term
outcome = 2 + 1.5 * fixed_factor + 0.5 * random_factor + error  # Outcome variable

# Create a DataFrame with the generated data
data = pd.DataFrame({'outcome': outcome, 'fixed_factor': fixed_factor,
                     'random_factor': random_factor, 'group': groups})

# Specify the LME formula
formula = "outcome ~ fixed_factor"

# Fit the LME model
lme_model = sm.MixedLM.from_formula(formula, data=data, groups=data['group'])
lme_result = lme_model.fit()

# Print the model summary
print(lme_result.summary())

# Extract the random effects
random_effects = lme_result.random_effects

# Plot the random effects for each group
for group, effect in random_effects.items():
    x_values = data[data['group'] == group]['fixed_factor']
    y_values = [val[0] for val in effect.values()]  # Extract the effect values

    plt.scatter(x_values, y_values, label=group)

# Plot the fixed effects
plt.plot(data['fixed_factor'], lme_result.fittedvalues, color='red', label='Fixed Effects')

# Add labels and legend
plt.xlabel('Fixed Factor')
plt.ylabel('Outcome')
plt.legend()

# Show the plot
plt.show()





import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

# Generate sample data
np.random.seed(1)
n = 50  # Number of observations
groups = np.repeat(['Group 1', 'Group 2'], n // 2)  # Random factor (group)
fixed_factor = np.random.normal(0, 1, n)  # Fixed factor
random_factor = np.random.normal(0, 0.5, n)  # Random factor (intercept)
error = np.random.normal(0, 0.2, n)  # Error term
outcome = 2 + 1.5 * fixed_factor + 0.5 * random_factor + error  # Outcome variable

# Create a DataFrame with the generated data
data = pd.DataFrame({'outcome': outcome, 'fixed_factor': fixed_factor,
                     'random_factor': random_factor, 'group': groups})

# Specify the LME formula
formula = "outcome ~ fixed_factor"

# Fit the LME model
lme_model = sm.MixedLM.from_formula(formula, data=data, groups=data['group'])
lme_result = lme_model.fit()

# Print the model summary
print(lme_result.summary())

# Extract the random effects
random_effects = lme_result.random_effects

# Plot the random effects for each group
for group, effect in random_effects.items():
    x_values = data[data['group'] == group]['fixed_factor']
    y_values = effect
    print(x_values, "############", y_values)
plt.scatter(x_values, y_values, label=group)

# Plot the fixed effects
plt.plot(data['fixed_factor'], lme_result.fittedvalues, color='red', label='Fixed Effects')

# Add labels and legend
plt.xlabel('Fixed Factor')
plt.ylabel('Outcome')
plt.legend()

# Show the plot
plt.show()







import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

# Generate sample data
np.random.seed(1)
n = 100  # Number of observations
groups = np.repeat(['Group 1', 'Group 2'], n // 2)  # Random factor (group)
fixed_factor = np.random.normal(0, 1, n)  # Fixed factor
random_factor = np.random.normal(0, 0.5, n)  # Random factor (intercept)
error = np.random.normal(0, 0.2, n)  # Error term
outcome = 2 * fixed_factor + 0.5 * random_factor + error  # Outcome variable

# Create a DataFrame with the generated data
data = pd.DataFrame({'outcome': outcome, 'fixed_factor': fixed_factor,
                     'random_factor': random_factor, 'group': groups})

# Specify the LME formula
formula = "outcome ~ fixed_factor"

# Fit the LME model
lme_model = sm.MixedLM.from_formula(formula, data=data, groups=data['group'])
lme_result = lme_model.fit()

# Print the model summary
print(lme_result.summary())

# Extract the random effects
random_effects = lme_result.random_effects
x= []
y=[]
# Plot the random effects for each group
fig, ax = plt.subplots()
for group, effect in random_effects.items():
    x_values = data[data['group'] == group]['fixed_factor']
    y_values = effect
    x.append(x_values)
    y.append(y_values)
    #print("y_values", "##########", y_values)

print ("lenght of x", len(x),  "##########", "lenght of Y", len(y) )

print("####################")
print(x)
print("######   now Y is ##############")
print("####################")
print("####################")
print("####################")
print(y)
min_size=min(len(x_values),len(y_values))

x=x[:min_size]
y=y[:min_size]

ax.scatter(x, y, label=group)

ax.set_xlabel('Fixed Factor')
ax.set_ylabel('Random Effect')
ax.set_title('Random Effects by Group')
ax.legend()
plt.show()

# Plot the observed and predicted values
fig, ax = plt.subplots()
observed = data['outcome']
predicted = lme_result.fittedvalues
ax.scatter(fixed_factor, observed, label='Observed')
ax.scatter(fixed_factor, predicted, label='Predicted')
ax.set_xlabel('Fixed Factor')
ax.set_ylabel('Outcome')
ax.set_title('Observed vs Predicted Values')
ax.legend()
plt.show()
