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

# Plot diagnostic plots
fig, ax = plt.subplots(2, 2, figsize=(10, 8))
sm.graphics.plot_fit(result, 1, ax=ax[0, 0])
sm.graphics.plot_fit(result, 2, ax=ax[0, 1])
sm.graphics.plot_reinfluence(result, ax=ax[1, 0])
sm.graphics.plot_partregress_grid(result, ax=ax[1, 1])

# Obtain predicted values and confidence intervals
pred = result.get_prediction()
pred_mean = pred.predicted_mean
pred_ci = pred.conf_int()

# Plot fitted values vs observed values
ax[0, 0].scatter(df['X'], df['Y'], label='Observed')
ax[0, 0].plot(df['X'], pred_mean, color='r', label='Fitted')
ax[0, 0].fill_between(df['X'], pred_ci[:, 0], pred_ci[:, 1], color='r', alpha=0.3)
ax[0, 0].legend()

plt.tight_layout()
plt.show()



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

# Obtain predicted values and residuals
pred = result.predict(df)
residuals = result.resid

# Plot fitted values vs observed values
plt.scatter(pred, df['Y'])
plt.plot(df['Y'], df['Y'], color='r', linestyle='--')
plt.xlabel('Fitted Values')
plt.ylabel('Observed Values')
plt.title('Fitted Values vs Observed Values')
plt.show()

# Plot residuals
plt.scatter(pred, residuals)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Fitted Values')
plt.ylabel('Residuals')
plt.title('Residuals vs Fitted Values')
plt.show()
