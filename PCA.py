
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer

# Synthetic dataset
data = np.array([[1, 'A', 5, 10],
                 [2, 'B', 7, 12],
                 [3, 'C', 0, 15],
                 [4, 'D', 8, 18],
                 [5, 'E', 6, 11]])

# Convert the numpy array to a Pandas DataFrame
data_df = pd.DataFrame(data, columns=['ID', 'Category', 'Feature1', 'Feature2'])

# Handle missing values (NaN) by imputation
imputer = SimpleImputer(strategy='mean')
data_df.Feature1= imputer.fit_transform(data_df['Feature1'].values.reshape(-1,1))[:,0]
data_df

# Perform PCA on numeric columns
pca_data = PCA(n_components=2)
pca_result = pca_data.fit_transform(data_df[numeric_columns])

# Create a DataFrame to store the PCA results
pca_df = pd.DataFrame(data=pca_result, columns=['PCA1', 'PCA2'])

# Combine the PCA results with the 'Category' column
final_df = pd.concat([data_df['Category'], pca_df], axis=1)

# Reprint the DataFrame to verify the changes
print(final_df)


import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer

# Synthetic dataset
data = np.array([[1, 'A', 5, 10],
                 [2, 'B', 7, 12],
                 [3, 'C', 0, 15],
                 [4, 'D', 8, 18],
                 [5, 'E', 6, 11]])

# Convert the numpy array to a Pandas DataFrame
data_df = pd.DataFrame(data, columns=['ID', 'Category', 'Feature1', 'Feature2'])

# Identify numeric columns (excluding the 'Category' column)
data_df_without_zero= data_df.drop('Category',axis=1)

numeric_columns = data_df_without_zero.select_dtypes(include=[np.number]).columns

print(len(numeric_columns))


import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
import numpy as np

# Synthetic dataset
data = np.array([[1, 'A', 5, 10],
                 [2, 'B', 7, 12],
                 [3, 'C', 0, 15],
                 [4, 'D', 8, 18],
                 [5, 'E', 6, 11]])

# Convert the numpy array to a Pandas DataFrame
data_df = pd.DataFrame(data, columns=['ID', 'Category', 'Feature1', 'Feature2'])

# Convert numeric columns to appropriate data types (integers and floats)
numeric_columns = data_df.drop('Category',axis=1).select_dtypes(include=[np.number]).columns
print(len(numeric_columns))

# Convert categorical data to numerical using one-hot encoding
data_df = pd.get_dummies(data_df, columns=['Category'])

data_df[numeric_columns] = data_df[numeric_columns].astype(float)

data_df[data_df.select_dtypes(include=['object']).columns] = data_df.select_dtypes(include=['object']).astype(float)
#data_df['ID']=data_df['ID'].astype(float)

# Handle missing values (NaN) by imputation

imputer = SimpleImputer(strategy='mean')
print(imputer)
data_df[numeric_columns] = imputer.fit_transform(data_df[numeric_columns].values)

print(data_df)

# Standardize the data (optional but recommended for PCA)
scaler = StandardScaler()
data_df[numeric_columns] = scaler.fit_transform(data_df[numeric_columns])

# Apply PCA
pca = PCA(n_components=2)
pca_data = pca.fit_transform(data_df[numeric_columns])

# Create a new DataFrame with the PCA results
pca_df = pd.DataFrame(data=pca_data, columns=['PC1', 'PC2'])
print(pca_df)



import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
import statistics

# Synthetic dataset
data = np.array([[1, 'A', 5, 10],
                 [2, 'B', 7, 12],
                 [3, 'C', 0, 15],
                 [4, 'D', 8, None],
                 [5, 'E', 6, 11]])
#data[data=='None'] =np.nan
#data[data=='0']=np.nan


# We can calculate the shape of numpy data using data.shape[0] and features values by using data.shape[1] as it takes the first component to count the feature size. In this case
# if the feature size are not equal or missing then those values should be compensated with some other values.

 ## In order to check the entry type and making sure to exclude nul or none values.

#1- converting into dataframe as it is easy to check the type in this mode
# Create a DataFrame
columns = ['ID', 'Category', 'Feature1', 'Feature2'] # I can find the first row to get the labels to make it generic
data_df = pd.DataFrame(data, columns=columns)

#print(data_df)
#incase if you have non-numeric column
data_df = pd.get_dummies(data_df,columns=['Category'], drop_first=True)

#print (data_df)
#data_df.replace({'None':np.nan,0:np.nan}, inplace=True)

#Numeric type searching
numeric_column = data_df.select_dtypes(include=[np.number]).columns
#print(numeric_column)
data_df[numeric_column]=data_df[numeric_column].astype(float)

#print(data_df)

 # removing the empty values
empty_value_remover= SimpleImputer(strategy="mean")
print(empty_value_remover)

data_df[numeric_column] = empty_value_remover.fit_transform(data_df[numeric_column])
print(data_df)

###########
###########

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
import statistics
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import plotly.express as px
# Synthetic dataset
data = np.array([[1, 'A', 5, 10],
                 [2, 'B', 7, 12],
                 [3, 'C', 0, 15],
                 [4, 'D', 8, 18],
                 [5, 'E', 6, 11]])

columns = ['ID', 'Category', 'Feature1', 'Feature2'] # I can find the first row to get the labels to make it generic
data_df = pd.DataFrame(data, columns=columns)

# One-hot encode the 'Category' column
data_df = pd.get_dummies(data_df, columns=['Category'])

# Replace 'None' and 0 with np.nan
data_df.replace({'None': np.nan, 0: np.nan}, inplace=True)

# Convert numeric columns to appropriate data types (integers and floats)
numeric_columns = data_df.select_dtypes(include=[np.number]).columns
data_df[numeric_columns] = data_df[numeric_columns].astype(float)

# Check for occurrences of np.nan (including both 'None' and 0) in each numeric feature
for col_name in data_df.columns:
    column_values = data_df[col_name]
    if any(pd.isnull(value) or value == 0 for value in column_values):
        # Calculate the mean of the feature (ignoring np.nan values)
        feature_mean = np.nanmean(column_values)

        # Replace np.nan and 0 values with the calculated mean
        data_df[col_name].fillna(feature_mean, inplace=True)
        data_df[col_name].replace(0, feature_mean, inplace=True)

#print(data_df)

empty_value_remover= SimpleImputer(strategy="mean")
#print(empty_value_remover)

category_column= [col for col in data_df.columns if col.startswith('Category_')]
data_df[category_column]= empty_value_remover.fit_transform(data_df[category_column]) # .values.reshape(-1,1))[:,0]
#data_df[numeric_column] = empty_value_remover.fit_transform(data_df[numeric_column])
#print(data_df)

#Standarization
standard = StandardScaler()
data_df[category_column]=standard.fit_transform(data_df[category_column])
#print(data_df)

# Now the question is to choose principal components we can automate the process for them to be chosen and then decide on the results

def de_correlation(df):
    copy_data_df = df.copy() # reserving a dataframe for data_df
    for col in df.columns:
        #copy_data_df[col]=df[col].sample(len(df)).values
        copy_data_df[col]=np.random.permutation(df[col]) # to make sure the size of rows is intact
    return copy_data_df

# PCA for data as initialization and variance
pca_data = PCA()
pca_data.fit(data_df)
first_variance = pca_data.explained_variance_ratio_

#print(len(data_df), " first_variance", first_variance)

#Now finding the variance, and for this permutation test is performed to select the best variance due to its explanation capability
permutation_num = 10
#calculated_variance_initialization = np.zeros((permutation_num, len(data_df.columns)))
#calculated_variance_initialization = np.zeros((permutation_num, data_df.shape[1]))
calculated_variance_initialization = np.zeros((permutation_num, len(pca_data.explained_variance_ratio_)))

#print ("first variance", first_variance, '\n', "second variance", calculated_variance_initialization)

#Permutating over several principal components
#print(data_df)
for index in range(permutation_num):
    de_correlator = de_correlation(data_df)
    pca_data.fit(de_correlator)
    #print(pca_data.explained_variance_ratio_, "index =", index )
    #print("calculated_variance_initialization shape:", calculated_variance_initialization.shape)
    #print("pca_data.explained_variance_ratio_ shape:", pca_data.explained_variance_ratio_.shape)
    calculated_variance_initialization[index,:] = pca_data.explained_variance_ratio_

p_value = np.sum(first_variance > calculated_variance_initialization, axis = 0) /permutation_num
#print (p_value)

# Change the style to a predefined style (e.g., 'ggplot', 'seaborn', 'fivethirtyeight', etc.)
plt.style.use('ggplot')
x_values = [int (x) for x in range(len(p_value))]
y_values= p_value
# Create your plot using matplotlib functions (e.g., plt.plot(), plt.scatter(), etc.)
plt.plot(x_values, y_values)
plt.xlabel('X-axis label')
plt.ylabel('Y-axis label')
plt.title('Title of the plot')
#plt.show()

 ##### I am going to calculate the index loading, for this I have to calculate the covariance matrix using the following formula

# Since my data has some non-numeric data, I have to extract the numeric data out of it
#print(data_df)
#numeric_data_for_covariance = data_df[:,2:].astype(float)
#print(numeric_data_for_covariance)
#print ((data_df) , " \n", "#################")
covariance_matrix = data_df.cov()
#print(covariance_matrix)
eig_val, eig_vec = np.linalg.eig(covariance_matrix)
#print("eigen values", eig_val, "\n", "eigen vector", eig_vec, "\n", "############")
# In order to remove the imaginary part due to numerical artifacts a tolerance factor can be decided and eigenvalues and eigenvectors can checked for them
real_eig_value = np.real(eig_val)
#print(real_eig_value)
real_eig_vector = np.real(eig_vec)
#print(real_eig_vector)
'''
#tolerance = 1e-5
#print(np.isclose(real_eig_value,atol=tolerance))
#real_mask = np.isclose(eig_val,eig_vec, atol=tolerance)
#print(real_mask)
real_eig_val = eig_val.real.copy()
real_eig_val[~real_mask] = 0
print("###################")
print ("real eigen values", real_eig_val)
# for eigenvector
real_eig_vec = eig_vec[:,real_mask]
print("real eigen vectors", real_eig_vec)
'''
r = np.zeros((len(real_eig_vector), covariance_matrix.shape[0]))
#print("r value", r)
for i in range(len(real_eig_vector)):
    for j in range(covariance_matrix.shape[0]):
        r[i][j] = (real_eig_vector[i][j] ** 2 * real_eig_value[i]) # ** 2  / np.sqrt(covariance_matrix[j][j])
print(r)


fig =px.scatter(r,x=0,y=1,color=data_df[columns])
fig.show()
#fig = go.Figure()
##fig.add_trace(go.Scatter(x=[f'PC{i}' for i in range(len(p_value))], y=p_value, name='p-value sign'))
#fig.add_trace(go.Scatter(x=[f'PC{i}' for i in range(len(p_value))], y=p_value, name='p-value sign'))
#fig.update_layout(title= "PCA permutation test and P-value")

# Convert to a matplotlib figure and display using plt
#matplotlib_fig = fig.to_image(format='png')
#plt.imshow(matplotlib_fig)
#plt.show()

print ("It is done")
##### We reached till here
###################



# Step 3: Encoding Categorical Variables
# One-hot encode the 'Category' column
encoder = OneHotEncoder(sparse=False)
one_hot_encoded = pd.DataFrame(encoder.fit_transform(df[['Category']]), columns=encoder.get_feature_names(['Category']))
df = pd.concat([df, one_hot_encoded], axis=1)
df.drop('Category', axis=1, inplace=True)

# Step 4: Data Splitting (optional, for supervised learning)
# For PCA only, this step is not required.

# Step 5: Perform PCA
# Select the features for PCA (in this example, all columns except 'ID')
X = df.drop('ID', axis=1)

# Instantiate PCA with the desired number of components (here, 2 components)
pca = PCA(n_components=2)

# Fit and transform the data using PCA
X_pca = pca.fit_transform(X)

# Optional: Calculate the explained variance ratio
explained_variance_ratio = pca.explained_variance_ratio_

# Optional: Print the explained variance ratio for each component
print("Explained Variance Ratio:", explained_variance_ratio)

# You can now use X_pca for further analysis or visualization with reduced dimensions.
