import numpy as np
from scipy import stats
# Example data for three groups
group1 = [12, 14, 16, 13, 15]
group2 = [20, 21, 22, 19, 18]
group3 = [9, 11, 10, 8, 12]

# Check normality assumption (using Shapiro-Wilk test)
normality_results = [stats.shapiro(group) for group in [group1, group2, group3]]
print("Normality Test Results:", normality_results)

# Check homogeneity of variances assumption (using Levene's test)
levene_results = stats.levene(group1, group2, group3)
print("Levene's Test Results:", levene_results)


# Example Shannon diversity indices for each group (sample)
group1_shannon = 2.5
group2_shannon = 3.2
group3_shannon = 2.8

# Perform one-way ANOVA using the group values
#f_stat, p_value = stats.f_oneway(group1, group2, group3)
 ## OR ###

# Combine the Shannon diversity indices into a list or array for ANOVA
shannon_indices = [group1_shannon, group2_shannon, group3_shannon]

# Perform one-way ANOVA
f_stat, p_value = stats.f_oneway(*shannon_indices)

# Output the results
print("F-statistic:", f_stat)
print("P-value:", p_value)


##### Non parametric test  ######

from scipy import stats
# Example Shannon diversity indices for each group (sample)
group1_shannon = 2.5
group2_shannon = 3.2
group3_shannon = 2.8

# Combine the Shannon diversity indices into a list or array for the Kruskal-Wallis test
shannon_indices = [group1_shannon, group2_shannon, group3_shannon]

# Perform Kruskal-Wallis test
h_stat, p_value = stats.kruskal(*shannon_indices)

# Output the results
print("Kruskal-Wallis H-statistic:", h_stat)
print("P-value:", p_value)


