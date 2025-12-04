
import seaborn as sns
import pandas as pd
from matplotlib import pyplot as plt

url = "/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/prevelance_summary_control_T1_T2.csv"
df = pd.read_csv(url, delimiter='\t')
df = df.set_index('Genus')
# Create the clustermap and obtain the axes
cluster_map = sns.clustermap(df, annot=True, cmap='tab20', method="average" ,standard_scale=1, fmt='.2f', figsize=(10,9), cbar_pos=(0,0.1,0.3,0.4),linewidth=.5, metric="braycurtis" )
ax = cluster_map.ax_heatmap
#ax.plot(figsize=(10,10))
# Add x-axis and y-axis labels
ax.set_xlabel('Groups', fontsize= 15, labelpad=20)
ax.set_ylabel('Genus', fontsize =15)
# Add a title
ax.set_title('Distance Clustering (Bray Curtis)', fontsize= 20, y= 1.4 )
plt.subplots_adjust(bottom=0.1, top=0.82, right= 0.73)
# Show the plot
plt.show()
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/clustered_distance_Genus_method_average.pdf')




import seaborn as sns
import pandas as pd
from matplotlib import pyplot as plt

url = "/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/only_T1_and_T2.tex"
df = pd.read_csv(url, delimiter='\t')
df = df.set_index('Genus')
# Create the clustermap and obtain the axes
cluster_map = sns.clustermap(df, annot=True, cmap='tab20', method="single" ,standard_scale=1, fmt='.2f', figsize=(10,9), cbar_pos=(0,0.1,0.3,0.4),linewidth=.5, metric="braycurtis" )
ax = cluster_map.ax_heatmap
#ax.plot(figsize=(10,10))
# Add x-axis and y-axis labels
ax.set_xlabel('Groups', fontsize= 15, labelpad=20)
ax.set_ylabel('Genus', fontsize =15)

# Add a title
ax.set_title('Distance Clustering (Bray Curtis)', fontsize= 20, y= 1.4 )
plt.subplots_adjust(bottom=0.1, top=0.82, right= 0.73)
# Show the plot
plt.show()
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/clustered_distance_Genus_between_T1_T2.pdf')



import seaborn as sns
import pandas as pd
from matplotlib import pyplot as plt

url = "/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/only_control_and_T2.tex"
df = pd.read_csv(url, delimiter='\t')
df = df.set_index('Genus')
# Create the clustermap and obtain the axes
cluster_map = sns.clustermap(df, annot=True, cmap='tab20', method="single" ,standard_scale=1, fmt='.2f', figsize=(10,9), cbar_pos=(0,0.1,0.3,0.4),linewidth=.5, metric="braycurtis" )
ax = cluster_map.ax_heatmap
#ax.plot(figsize=(10,10))
# Add x-axis and y-axis labels
ax.set_xlabel('Groups', fontsize= 15, labelpad=20)
ax.set_ylabel('Genus', fontsize =15)

# Add a title
ax.set_title('Distance Clustering (Bray Curtis)', fontsize= 20, y= 1.4 )
plt.subplots_adjust(bottom=0.1, top=0.82, right= 0.73)
# Show the plot
plt.show()
plt.savefig('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/clustered_distance_Genus_between_control_T2.pdf')
