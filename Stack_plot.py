

import pandas as pd
import matplotlib.pyplot as plt

# Example data
data = {'Category': ['Controls', 'Patients_T1', 'Patients_T2'],
        'Akkar': [10, 20, 30],
        'Cubin': [15, 25, 35],
        'Tatin': [5, 15, 25]}

import json
with open('/Users/binishbatool/PycharmProjects/Mirobiome_profiles/paper_Prochazkova/dictionary_data_convert.txt', 'w') as convert_file:
	convert_file.write(json.dumps(data))

# Create a DataFrame from the example data
df = pd.DataFrame(data)
print(df)
df.set_index('Category', inplace=True)  # Set 'Category' column as the index

# Transpose the dataframe to have rows as columns
df = df.T
print(df)
# Define custom colors for each column
colors = ['blue', 'green', 'orange', 'red']  # Add more colors if needed

# Plot the stacked bar chart with custom colors
df.plot(kind='bar', stacked=True, color=colors)

# Customize the plot
plt.xlabel('X-axis Label')
plt.ylabel('Y-axis Label')
plt.title('Stacked Bar Plot')

# Add legends based on column names
plt.legend(title='Legends', labels=df.columns)
# Show the plot
plt.show()


'''
import pandas as pd
import matplotlib.pyplot as plt

# Read the table from the text file
table_file = '/Users/binishbatool/PycharmProjects/Mirobiome_profiles/paper_Prochazkova/combined_table.txt'
df = pd.read_csv(table_file, sep='\t', index_col=0)

# Transpose the dataframe to have rows as columns
df = df.T

# Define custom colors for each column
colors = ['blue', 'green', 'orange', 'red']  # Add more colors if needed

# Plot the stacked bar chart with custom colors
df.plot(kind='bar', stacked=True, color=colors)

# Customize the plot
plt.xlabel('X-axis Label')
plt.ylabel('Y-axis Label')
plt.title('Stacked Bar Plot')

# Add legends based on column names
plt.legend(title='Legends', labels=df.columns)

# Show the plot
plt.show()
'''