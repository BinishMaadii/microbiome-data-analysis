import pandas as pd
from pandas import DataFrame
import matplotlib.pyplot as plt
from mpl_toolkits import mplot3d
from mpl_toolkits.mplot3d import Axes3D

# Read the CSV file into a DataFrame
df = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/prevelance_summary_control_T1_T2.csv', delimiter='\t')
data={}
print ("###############")
print ("###############")
print ("###############")
# Iterate over column indices
for column_index in range(len(df.columns)):
    column_data = df.iloc[:, column_index]
    data[df.columns[column_index]] = column_data
    #print("data index is =", column_index, "data values is =", data[column_index], "column name is = ", df.columns[column_index])
    # Process the column_data as needed
    #print(f"Column {column_index}: {column_data}")
    #print("column index = ", column_index, "column value= ", column_data)

#print(data)
fig = plt.figure(figsize=(8, 6))
ax=fig.add_subplot(111,projection='3d')
ax.scatter([int(x) for x in data[0:]], cmap='Blues',s=50,label='Data spread')
ax.set_xlabel('ye')
ax.set_ylabel('vo')
ax.set_zlabel('hey')
# For the color bar
cbar= fig.colorbar(ax.scatter([int(x) for x in data[0:]], cmap,'Blues', s=50 ), ax=ax)

cbar.set_label('Time', rotation=360, labelpad = 15)

ax.legel()
ax.set_title("I have made this")
plt.show()


# Add a color bar to represent the time axis
cbar = fig.colorbar(ax.scatter(x, y, z, c=z, cmap='viridis', s=50), ax=ax)
cbar.set_label('Time', rotation=270, labelpad=15)

# Add a legend for the data points
ax.legend()

# Set the title
ax.set_title('3D Data Points with Time as Z-axis')

# Show the plot
plt.show()






