import numpy as np
import matplotlib.pyplot as plt # for plotting
import seaborn as sns # for color pallet
import pandas as pd


table_file = '/Users/binishbatool/PycharmProjects/Mirobiome_profiles/paper_Prochazkova/combined_table.txt'
table={}
with open(table_file, 'r') as file:
    lines = file.readlines()
for line in lines[0:1]: # here
    new_parts = line.strip().split('\t')
    #data.append([int(x) for x in parts[1:]])
    #print(data)
    print(new_parts)
    print(line)
    table.append(new_parts)
    print(new_parts, "this is line", line)
#type(parts)
print(new_parts)
print(table)

#data = {}

# Example data
table = [
    ['Genus                       Controls    Patient_T1'],
    ['"Erysipelatoclostridium"     1.12924       1.02127'],
    ['"Barnesiella"                1.1402        1.49233'],
    ['"Collinsella"                1.38006       1.12955'],
    ['"Dialister"                  1.38532       0'],
    ['"Anaerostipes"               1.4585        1.59372'],
    ['"Ruminiclostridium"          1.67835       2.53271'],
    ['"Akkermansia"                1.73699       2.5185'],
    ['"Ruminococcus"               1.78385       1.19532'],
    ['"Lachnoclostridium"          1.79568       1.90725'],
    ['"Oscillibacter"              1.91474       2.9944'],
    ['"Parabacteroides"            2.12418       2.30092'],
    ['"Eubacterium"                2.32395       1.94014'],
    ['"Alistipes"                  2.53138       3.61253'],
    ['"Bifidobacterium"            2.94271       3.17641'],
    ['"Blautia"                    4.17702       3.04994'],
    ['"Prevotella"                 4.63652       3.32806'],
    ['"Faecalibacterium"           5.70495       3.86563'],
    ['"Bacteroides"               21.7143       18.1943'],
    ['"not_resolved"              26.1031       29.7288'],
    ['"Clostridium"                0             1.10485'],
    ['"Sporobacter"                0             1.54873']
]


with open('/Users/binishbatool/PycharmProjects/Mirobiome_profiles/paper_Prochazkova/datatable.txt','w') as file:
    file.write(table)

# Extract the header and remove leading/trailing spaces
header = [column.strip() for column in table[0][0].split()]

# Initialize the data dictionary
data = {column: [] for column in header}

# Process each row of the table
for row in table[1:]:
    # Split the row values and remove leading/trailing spaces
    values = [value.strip() for value in row[0].split()]
    # Assign the values to the corresponding columns in the data dictionary
    for column, value in zip(header, values):
        data[column].append(value)
# Print the resulting data dictionary
#print(data)


# Create a DataFrame from the example data
#df = pd.DataFrame(data)
table.to_csv("/Users/binishbatool/PycharmProjects/Mirobiome_profiles/paper_Prochazkova/datatable.csv")
df=pd.DataFrame(table)
print(df)
df.set_index('Genus', inplace=True)  # Set 'Category' column as the index
# Transpose the dataframe to have rows as columns
df = df.T
print(df)
# Define custom colors for each column

#colors = ['blue', 'green', 'orange', 'red'] # Add more colors if needed
colors = sns.color_palette("tab20", 20)
df.to_csv("/Users/binishbatool/PycharmProjects/Mirobiome_profiles/paper_Prochazkova/dataframe.csv")
print(df)
dfp = pd.read_csv('/Users/binishbatool/PycharmProjects/Mirobiome_profiles/paper_Prochazkova/dataframe.csv')
print(dfp)

# Plot the stacked bar chart with custom colors
dfp.plot(kind='bar', stacked=True, color=colors) # this was causing error. I will check once I am back

# Customize the plot
plt.xlabel('X-axis Label')
plt.ylabel('Y-axis Label')
plt.title('Stacked Bar Plot')

# Add legends based on column names
plt.legend(title='Legends', labels=dfp.columns)

# Show the plot
plt.show()





############
#######################
#######################



# Process each row in the table
for row in table:  # Skip the first row as it contains column labels
    parts = row.split()  # Split row by whitespace
    category = parts[0].strip('"')  # Extract the category name
    print(category)
    values = [float(value) if value.replace('.', '', 1).isdigit() else 0 for value in parts[1:]]  # Convert the values to float or replace with 0
    #print (values)
    data[category] = values  # Add category and values to the data dictionary
    print(data)

print(data)

# Process each row in the table
interator =0
for row in table[1:]:
    parts = row.split()  # Split row by whitespace
    print(parts[0], " and second", parts[1], "while", parts[0:] )
    print(parts)
    category = parts[0].strip('"')  # Extract the category name
    #if interator >= 1:
    values = [float(value) for value in parts[1:]] # Convert the values to float
    data[category] = values  # Add category and values to the data dictionary

print(data)









row_names = [row.strip('"').strip() for row in parts]
# Get values from the group and categories
quarter =      ["Q1", "Q2", "Q3", "Q4"] # Genus names
jeans =        [100, 75, 50, 133]  # Controls
tshirt =        [44, 120, 150, 33] # Patient_T1
formal_shirt =  [70, 90, 111, 80] # Patient_T2
print(row_names)
# add colors
colors = ['#FF9999', '#00BFFF', '#C1FFC1', '#CAE1FF', '#FFDEAD']
# The position of the bars on the x-axis
r = range(len(quarter))
barWidth = 1
# plot bars
plt.figure(figsize=(10, 7))
plt.bar(r, jeans, color=colors[0], edgecolor='white', width=barWidth, label="jeans")
plt.bar(r, tshirt, bottom=np.array(jeans), color=colors[1], edgecolor='white', width=barWidth, label='tshirt')
plt.bar(r, formal_shirt, bottom=np.array(jeans) + np.array(tshirt), color=colors[2], edgecolor='white', width=barWidth,
        label='formal shirt')
plt.legend()
# Custom X axis
plt.xticks(r, quarter, fontweight='bold')
plt.ylabel("sales")
#plt.savefig("stacked1.png")
plt.show()