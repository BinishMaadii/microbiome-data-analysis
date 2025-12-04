
import numpy as np
from mpl_toolkits import mplot3d
import pandas as pd
from pandas import DataFrame
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Read the CSV file into a DataFrame
#df = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/prevelance_summary_control_T1_T2.csv', delimiter='\t')

df_control = pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/selected_mat_genus_high_prevelance_control.txt", delimiter= '\t')
df_T1= pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/selected_mat_genus_high_prevelance_patient_T1.txt", delimiter= '\t')
df_T2= pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/selected_mat_genus_high_prevelance_patient_T2.txt", delimiter= '\t')

with open("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/selected_mat_genus_high_prevelance_control.txt", 'r') as file:
    lines = file.readlines()
controldata = []
control_rows_name = []
for line in lines[:]:
    digit = line.strip().split('\t')
    controldata.append([int(x) for x in digit[1:]])
    control_rows_name.append([x for x in digit[:1]])
#print(control_rows_name)
line=''
lines.clear()
with open("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/selected_mat_genus_high_prevelance_patient_T1.txt", 'r') as file:
    lines = file.readlines()

patient_T1_data = []
patient_T1_rows_name = []
for line in lines[:]:
    digit = line.strip().split('\t')
    patient_T1_data.append([int(x) for x in digit[1:]])
    patient_T1_rows_name.append([x for x in digit[:1]])
#print(control_rows_name)
line=''
lines.clear()
#print(controldata[1])

with open("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/selected_mat_genus_high_prevelance_patient_T2.txt", 'r') as file:
    lines = file.readlines()

patient_T2_data = []
patient_T2_rows_name = []
for line in lines[:]:
    digit = line.strip().split('\t')
    patient_T2_data.append([int(x) for x in digit[1:]])
    patient_T2_rows_name.append([x for x in digit[:1]])
#print(control_rows_name)
line=''
lines.clear()

xprime=[]
yprime=[]
zprime=[]
fig=plt.figure(figsize=(12,12))
ax=plt.axes(projection ='3d')
heat_map = plt.get_cmap('hsv')
for i in range(len(patient_T2_data)):
    x= controldata[i]
    y= patient_T1_data[i]
    z= patient_T2_data[i]
    #print ("len of x = ", len(x), "len of y", len(y),  "len of z", len(z))
    for j in range(len(z)):
        #print(j, " <= iterator is ",  x[j], "x[j]", y[j],"y[j]", "z[j]", z[j])
        xprime.append(x[j])
        yprime.append(y[j])
        zprime.append(z[j])
    #print("iterator = i", i , "len of x prime", len(xprime), "shape is" , np.shape(xprime),  "len of y prime", len(yprime), " shape ", np.shape(yprime), "len of z prime", len(zprime), "shape",  np.shape(zprime) )
    trisurf= ax.plot_trisurf(xprime, yprime, zprime, cmap=heat_map, antialiased= True)
    #fig.colorbar(trisurf,ax=ax,shrink=0.5,aspect=5)
    #ax.scatter3D(xprime,yprime,zprime,c=zprime,cmap='hsv')
    xprime.clear()
    yprime.clear()
    zprime.clear()
    #print(" After iterator = i", i , "len of x prime", len(xprime), "shape is" , np.shape(xprime),  "len of y prime", len(yprime), " shape ", np.shape(yprime), "len of z prime", len(zprime), "shape",  np.shape(zprime) )
ax.set_title('Tri-Surface plot')
fig.colorbar(trisurf,ax=ax,shrink=0.5,aspect=5)
plt.show()













# Iterate over column indices
for column_index in range(len(df.columns)):
    column_data = df.iloc[:, column_index]
    data.append(column_data)
    if column_index == 1:
        control_data_X = df.iloc[:,column_index]
        print ("index = 1 ", column_index)
    elif column_index == 2:
        patient_data_T1_Y= df.iloc[:,column_index]
        print("index = 2", column_index)
    elif column_index ==3:
        patient_data_T2_Z = df.iloc[:,column_index]
        print("index = 3", column_index )
num_points = 1000
max_range = max(patient_data_T2_Z)
length= len(patient_data_T2_Z)
x = np.random.randn(num_points)
y = np.random.randn(num_points)
#z = np.linspace(0, 10, num_points)  # Time axis (z-axis)
z=np.linspace(0,num_points,length)
#z = np.cos(x**2 + y**3)
fig=plt.figure(figsize=(10,10))
ax=plt.axes(projection='3d')
#creating a map
heat_map =plt.get_cmap('hot')

#Plot
#trisurf=ax.plot_trisurf(control_data_X,patient_data_T1_Y,patient_data_T2_Z , cmap=heat_map, antialiased = False)
trisurf=ax.plot_surface(patient_data_T1_Y,patient_data_T2_Z,z)
#trisurf = ax.plot_trisurf(x,y,z,cmap=heat_map)
fig.colorbar(trisurf, ax=ax, shrink=0.5, aspect=5)
ax.set_title('Tri-Surface plot')

# Adding labels
ax.set_xlabel('control', fontweight='bold')
ax.set_ylabel('T1', fontweight='bold')
ax.set_zlabel('T2', fontweight='bold')

# show plot
plt.show()

X, Y= np.meshgrid(patient_data_T1_Y, patient_data_T2_Z)

#z = np.linspace(0, 19, num_points)# Time axis (z-axis)
z=np.random.rand(len(patient_data_T2_Z))

Z = X**2+Y**2
#z = np.random.rand(len(patient_data_T1_Y))

ax = plt.axes(projection='3d')

# Creating plot
ax.plot_surface(X, Y, Z)
plt.show()


#print (len(patient_data_T1_Y))
#print ("######", len(patient_data_T2_Z))
print ("###")
#print (z)

fig=plt.figure(figsize=(10,9))
plt.contourf(X,Y,Z,cmap='hsv')
plt.show()
'''

    column_data = df.iloc[:, column_index]
    # Use the column index as the x-coordinates
    x = [column_index] * len(column_data)
    # Use the row indices as the y-coordinates
    y = df.index
    # Use the column data as the z-coordinates
    z = column_data
'''



    # Scatter plot with color 'Blues' and size 50
ax.scatter(patient_data_T1_Y, patient_data_T2_Z, z,c=patient_data_T2_Z,cmap='hsv', s=30, label='3-D')

# Set labels and title
ax.set_xlabel('Controls')
ax.set_ylabel('Patient_T1')
ax.set_zlabel('Patient_T2')

ax.set_xlabel('Patient_T1')
ax.set_ylabel('Patient_T2')
ax.set_zlabel('Time')
ax.set_title('3D Data Scatter Plot')

# Show the legend
ax.legend()

# Show the plot
plt.show()

#plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/3d_scatter.jpeg")
'''

import pandas as pd
from pandas import DataFrame
import matplotlib.pyplot as plt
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
    #data.append(column_data)
    data[df.columns[column_index]] = column_data
    #print("data index is =", column_index, "data values is =", data[column_index], "column name is = ", df.columns[column_index])
    # Process the column_data as needed
    #print(f"Column {column_index}: {column_data}")
    #print("column index = ", column_index, "column value= ", column_data)

print (data)
fig = plt.figure(figsize=(8, 6))
ax=fig.add_subplot(111,projection='3d')
ax.scatter(data,cmap='Blues', s=50 ,label='Data Spread')
#ax.scatter([float(x) for x in data[1:]], cmap='Blues',s=50,label='Data spread')

ax.set_xlabel('ye')
ax.set_ylabel('vo')
ax.set_zlabel('hey')

'''