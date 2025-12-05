
import numpy as np
from mpl_toolkits import mplot3d
import pandas as pd
from pandas import DataFrame
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from mpl_toolkits.mplot3d import Axes3D

# Read the CSV file into a DataFrame
#df = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/prevelance_summary_control_T1_T2.csv', delimiter='\t')

with open("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/selected_mat_genus_high_prevelance_control.txt", 'r') as file:
    lines = file.readlines()
controldata = []
controldata_sum=[]
control_rows_name = []
for line in lines[:]:
    digit = line.strip().split('\t')
    controldata.append([int(x) for x in digit[1:]])
    controldata_sum.append(sum([int(x) for x in digit[1:]]))
    control_rows_name.append([x for x in digit[:1]])

#plt.hist(controldata_sum, bins=30)
#print(controldata)
#print (len(controldata_sum),"  data = " , type(controldata),  " value ", controldata_sum)
line=''
lines.clear()
with open("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/selected_mat_genus_high_prevelance_patient_T1.txt", 'r') as file:
    lines = file.readlines()

patient_T1_data = []
patient_T1_data_sum=[]
patient_T1_rows_name = []
for line in lines[:]:
    digit = line.strip().split('\t')
    patient_T1_data.append([int(x) for x in digit[1:]])
    patient_T1_data_sum.append(sum([int(x) for x in digit[1:]]))
    patient_T1_rows_name.append([x for x in digit[:1]])
#print(control_rows_name)
line=''
lines.clear()
#print(controldata[1])

with open("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/selected_mat_genus_high_prevelance_patient_T2.txt", 'r') as file:
    lines = file.readlines()

patient_T2_data = []
patient_T2_data_sum=[]
patient_T2_rows_name = []
for line in lines[:]:
    digit = line.strip().split('\t')
    patient_T2_data.append([int(x) for x in digit[1:]])
    patient_T2_data_sum.append(sum([int(x) for x in digit[1:]]))
    patient_T2_rows_name.append([x for x in digit[:1]])
#print(control_rows_name)
line=''
lines.clear()
xprime=[]
yprime=[]
zprime=[]
fig=plt.figure(figsize=(12,12))
ax=fig.add_subplot(111, projection ='3d')
heat_map = plt.get_cmap('hsv')
for i in range(len(patient_T2_data)):
    x= controldata[i]
    y= patient_T1_data[i]
    z= patient_T2_data[i]
    #print (type(controldata))
    #ax.plot_surface(x, y, z, edgecolor='hsv',lw=0.5,rstride=8,cstride=8,alpha=0.3)
    # the 'walls' of the graph.
    #ax.contour(x, y, z, zdir='z', offset=-100, cmap='coolwarm')
    #ax.contour(x, y, z, zdir='x', offset=-40, cmap='coolwarm')
    #ax.contour(x, y, z, zdir='y', offset=40, cmap='coolwarm')
    #print ("len of x = ", len(x), "len of y", len(y),  "len of z", len(z))
    for j in range(len(z)):
        #print(j, " <= iterator is ",  x[j], "x[j]", y[j],"y[j]", "z[j]", z[j])
        xprime.append(x[j])
        yprime.append(y[j])
        zprime.append(z[j])
        Zprime=np.array(zprime)
        Xprime=np.array(xprime)
        Yprime=np.array(yprime)
    #print(xprime)
    #print("iterator = i", i , "len of x prime", len(xprime), "shape is" , np.shape(xprime),  "len of y prime", len(yprime), " shape ", np.shape(yprime), "len of z prime", len(zprime), "shape",  np.shape(zprime) )
    #trisurf= ax.plot_trisurf(xprime, yprime, zprime, cmap=heat_map, antialiased= True)
    #fig.colorbar(trisurf,ax=ax,shrink=0.5,aspect=5)
    #ax.scatter3D(xprime,yprime,zprime,c=zprime,cmap='hsv')
    #scatter_plotly= go.Scatter3d(x=xprime, y=yprime,z=zprime, mode='markers',marker=dict(size=4,color='red',symbol='circle'))
    scatter=ax.scatter(yprime, zprime, xprime,marker='*', cmap='hsv')
    for t0, t in zip(yprime,zprime):
        ax.plot([0,0],[t0,t],[t,t], color = 'blue',linestyle ='dotted',alpha=0.5)
    for t,cont in zip(zprime, xprime):
        ax.plot([cont,cont],[0,0],[t,cont], color = 'blue', linestyle = 'dotted', alpha = 0.5)
    '''
    ax.plot_surface(Xprime, Yprime, Zprime, edgecolor='hsv',lw=0.5,rstride=8,cstride=8,alpha=0.3)
    # the 'walls' of the graph.
    ax.contour(Xprime, Yprime, Zprime, zdir='z', offset=-100, cmap='coolwarm')
    ax.contour(Xprime, Yprime, Zprime, zdir='x', offset=-40, cmap='coolwarm')
    ax.contour(Xprime, Yprime, Zprime, zdir='y', offset=40, cmap='coolwarm')
    '''
    xprime.clear()
    yprime.clear()
    zprime.clear()
    #np.delete(Xprime)
    #np.delete(Yprime)
    #np.delete(Zprime)
    '''
    ax.plot_surface(xprime, yprime, zprime, edgecolor='hsv',lw=0.5,rstride=8,cstride=8,alpha=0.3)
    # the 'walls' of the graph.
    ax.contour(xprime, yprime, zprime, zdir='z', offset=-100, cmap='coolwarm')
    ax.contour(xprime, yprime, zprime, zdir='x', offset=-40, cmap='coolwarm')
    ax.contour(xprime, yprime, zprime, zdir='y', offset=40, cmap='coolwarm')
    xprime.clear()
    yprime.clear()
    zprime.clear()
    '''
#data= [scatter_plotly, line_plotly]
    #print(" After iterator = i", i , "len of x prime", len(xprime), "shape is" , np.shape(xprime),  "len of y prime", len(yprime), " shape ", np.shape(yprime), "len of z prime", len(zprime), "shape",  np.shape(zprime) )
#fig_plotly=go.Figure(data=data)
#fig_plotly.write_html("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/rotatory_3D_Scatter_plot.html", width= 1000,height= 1000)

ax.set_title('Tri-Surface plot')
# Add labels and title
ax.set_xlabel('Subjects at T0')
ax.set_ylabel('Subjects at T1')
ax.set_zlabel('Health Contol')
#fig.colorbar(trisurf,ax=ax,shrink=0.5,aspect=5)
plt.show()
