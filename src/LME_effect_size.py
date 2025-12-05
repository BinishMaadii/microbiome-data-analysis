

####################
####################




import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

# Generate sample data
np.random.seed(1)
n = 100  # Number of observations
groups = np.repeat(['Group 1', 'Group 2'], n // 2)  # Random factor (group)
fixed_factor = np.random.normal(0, 1, n)  # Fixed factor
random_factor = np.random.normal(0, 5, n)  # Random factor (intercept)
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

# Get unique group labels from the data
unique_groups = data['group'].unique()
# Initialize the x and y lists
x = []
y = []

# Append the fixed_factor values to the x list
x_values = data['fixed_factor']
x.extend(x_values)

# Append the random effect values to the y list
for group in unique_groups:
    if group in random_effects:
        y_values = random_effects[group]
        y.extend(y_values)

print(y)
print(x)
# Plot the histogram for x
plt.hist(x, bins=20, alpha=0.5, label='x')
# Plot the histogram for y
plt.hist(y, bins=20, alpha=0.5, label='y')

# Add labels and legend
plt.xlabel('Value')
plt.ylabel('Frequency')
plt.title('Histogram')
plt.legend()

# Show the plot
plt.show()



##################
###################



import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

# Generate sample data
np.random.seed(1)
n = 100  # Number of observations
groups = np.repeat(['Group 1', 'Group 2'], n // 2)  # Random factor (group)
fixed_factor = np.random.normal(0, 1, n)  # Fixed factor
random_factor = np.random.normal(0, 5, n)  # Random factor (intercept)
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

# Get unique group labels from the data
unique_groups = data['group'].unique()
# Initialize the x and y lists
x = []
y = []

# Append the random effects values to the x and y lists
for group in unique_groups:
    if group in random_effects:
        x_values = data[data['group'] == group]['fixed_factor']
        y_values = random_effects[group]
        x.extend(x_values)
        y.extend(y_values)

print(len(x), "###", x)
print(len(y), "###", y)
# Plot the histogram for x
plt.hist(x, bins=20, alpha=0.5, label='x')
# Plot the histogram for y
plt.hist(y, bins=20, alpha=0.5, label='y')

# Add labels and legend
plt.xlabel('Value')
plt.ylabel('Frequency')
plt.title('Histogram')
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

# Get unique group labels from the data
unique_groups = data['group'].unique()

# Plot the random effects for each group
fig, ax = plt.subplots()

for group in unique_groups:
    x_values = data[data['group'] == group]['fixed_factor']
    if group in random_effects:
        y_values = random_effects[group]
        ax.scatter(x_values, y_values, label=group)

ax.set_xlabel('Fixed Factor')
ax.set_ylabel('Random Effect')
ax.set_title('Random Effects by Group')
ax.legend()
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

# Plot the random effects for each group
fig, ax = plt.subplots()

for group, effect in random_effects.items():
    x_values = data[data['group'] == group]['fixed_factor']
    y_values = effect[group]  # Use the effect for the specific group

    ax.scatter(x_values, y_values, label=group)

ax.set_xlabel('Fixed Factor')
ax.set_ylabel('Random Effect')
ax.set_title('Random Effects by Group')
ax.legend()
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
random_factor = np.random.normal(0, 5, n)  # Random factor (intercept)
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

# Get unique group labels from the data
unique_groups = data['group'].unique()
# Initialize the x and y lists
x = []
y = []

# Plot the random effects for each group
fig, ax = plt.subplots()
#for group, effect in random_effects.items():
#    x_values = data[data['group'] == group]['fixed_factor']
#    y_values = effect

for group in unique_groups:
    x_values = data[data['group'] == group]['fixed_factor']
    if group in random_effects:
        y_values = random_effects[group]
        #ax.scatter(x_values, y_values, label=group)
    # Append the values to the x and y lists
        x.extend(x_values)
        y.extend(y_values)
print("len x", len(x), "x values", x )
print ("len y", len(y), "y values", y)

plt.hist(x,bins=20)
plt.hist(y,bins=2)
ax.scatter(x, y)
ax.set_xlabel('Fixed Factor')
ax.set_ylabel('Random Effect')
ax.set_title('Random Effects')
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

# Plot the random effects for each group
fig, ax = plt.subplots()
for group, effect in random_effects.items():
    x_values = data[data['group'] == group]['fixed_factor']
    y_values = effect

    # Append the values directly to the x and y lists
    x.extend(x_values)
    y.extend(y_values)

ax.scatter(x, y)
ax.set_xlabel('Fixed Factor')
ax.set_ylabel('Random Effect')
ax.set_title('Random Effects')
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

# Plot the random effects for each group
fig, ax = plt.subplots()
for group, effect in random_effects.items():
    x_values = data[data['group'] == group]['fixed_factor']
    y_values = effect

    # Flatten the x and y values to have a single-dimensional array
    x = np.concatenate(x_values.values)
    y = np.concatenate(y_values.values)

    ax.scatter(x, y, label=group)

ax.set_xlabel('Fixed Factor')
ax.set_ylabel('Random Effect')
ax.set_title('Random Effects by Group')
ax.legend()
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
outcome = 2 + 1.5 * fixed_factor + 0.5 * random_factor + error  # Outcome variable

# Create a DataFrame with the generated data
data = pd.DataFrame({'outcome': outcome, 'fixed_factor': fixed_factor,
                     'random_factor': random_factor, 'group': groups})

# Specify the LME formula
formula = "outcome ~ fixed_factor"

# Fit the LME model
lme_model = smf.mixedlm(formula, data=data, groups=data['group'])
lme_result = lme_model.fit()

# Print the model summary
print(lme_result.summary())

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
formula = "outcome ~ fixed_factor + (1 | group)"

# Fit the LME model
lme_model = smf.mixedlm(formula, data=data, groups=data['group'])
lme_result = lme_model.fit()

# Print the model summary
print(lme_result.summary())

# Extract the random effects
random_effects = lme_result.random_effects

# Plot the random effects for each group
for group, effect in random_effects.items():
    x_values = data[data['group'] == group]['fixed_factor']
    y_values = effect  # Use the effect directly without extracting values

    plt.scatter(x_values, y_values, label=group)

# Plot the fixed effects
plt.plot(data['fixed_factor'], lme_result.fittedvalues, color='red', label='Fixed Effects')

# Add labels and legend
plt.xlabel('Fixed Factor')
plt.ylabel('Random Effects')
plt.legend()

# Show the plot
plt.show()





import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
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

# Extract the random effects
random_effects = lme_result.random_effects

# Plot the random effects for each group
for group, effect in random_effects.items():
    x_values = data[data['group'] == group]['fixed_factor']
    y_values = effect  # Use the effect directly without extracting values

    plt.scatter(x_values, y_values, label=group)

# Plot the fixed effects
plt.plot(data['fixed_factor'], lme_result.fittedvalues, color='red', label='Fixed Effects')

# Add labels and legend
plt.xlabel('Fixed Factor')
plt.ylabel('Random Effects')
plt.legend()

# Show the plot
plt.show()


########################
#########################
##########

import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt

# Generate random data
np.random.seed(0)
n = 100  # number of observations
group = np.repeat(['Group 1', 'Group 2'], n // 2)
x = np.random.normal(0, 1, n)
y = 2 * x + np.random.normal(0, 1, n)
df = pd.DataFrame({'Group': group, 'X': x, 'Y': y})

# Fit the LME model
model = sm.MixedLM.from_formula('Y ~ X', df, groups=df['Group'])
result = model.fit()

# Print the model summary
print(result.summary())




# Load packages
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

# Load dataset
data = sm.datasets.get_rdataset('dietox', 'geepack').data

# Run LMER
md = smf.mixedlm("Weight ~ Time", data, groups=data["Pig"], re_formula="~Time")
mdf = md.fit(method=["lbfgs"])
print(mdf.summary())

from pymer4.models import Lmer

model = Lmer('Weight ~ Time + Evit + (1 + Time|Pig)', data=data)
display(model.fit())
# ANOVA results from fitted model
display(model.anova())
# Plot estimated model coefficients
model.plot_summary()

