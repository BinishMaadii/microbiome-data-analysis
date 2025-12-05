
################# Correct ############

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ranksums

# Prepare data for three groups (replace with your data)
data_group1 = [15, 18, 20, 21, 22, 23, 25, 26, 28]
data_group2 = [10, 14, 16, 17, 19, 20, 24, 27, 29]
data_group3 = [8, 12, 13, 15, 18, 22, 24, 26, 30]

# Create a DataFrame for the data
data = pd.DataFrame({'Group 1': data_group1, 'Group 2': data_group2, 'Group 3': data_group3})

# Create a box plot using Seaborn
plt.figure(figsize=(8, 6))
sns.boxplot(data=data)

# Perform the Wilcoxon rank-sum tests for all pairwise combinations
groups = [data_group1, data_group2, data_group3]
p_values = []

for i in range(len(groups)):
    for j in range(i + 1, len(groups)):
        statistic, p_value = ranksums(groups[i], groups[j])
        p_values.append(p_value)

# Display p-values on the plot
for i, p_value in enumerate(p_values):
    plt.text(i, plt.ylim()[0] + (plt.ylim()[1] - plt.ylim()[0]) * 0.1, f'p = {p_value:.4f}', ha='center', fontsize=10, color='red')

plt.title('Box Plot with Wilcoxon p-values')
plt.ylabel('Values')
plt.xticks([])
plt.show()
##############



################################################################################################
################################# Control ######################################################
################################################################################################

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

#control = pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt", delimiter = '\t')
control = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
control.head(2)
type(control)
sns.set(style='whitegrid')
plt.figure(figsize=(10,10))
sns.boxplot(data=control,width=0.5,palette='bright')
plt.xticks(rotation=45, ha='right',rotation_mode='anchor', fontsize=10)
plt.ylabel("Spread", fontsize=15,labelpad=15)
plt.xlabel("Metabolomic", fontsize = 15, labelpad=15)
plt.title("Control group", fontsize=25)
plt.tight_layout()
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/boxplot_of_metabolimc_control.pdf")

#################################################################################
#################################  Metabolome ###################################
#################################################################################

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

control = pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt", delimiter = '\t')
#control = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
control.head()

sns.set(style='whitegrid')
plt.figure(figsize=(12,12))
sns.boxplot(data=control,width=0.5, palette = 'gist_rainbow') #,palette='tab20b')
plt.xticks(rotation=45, ha='right',rotation_mode='anchor', fontsize=10)
plt.ylabel("Spread", fontsize=15,labelpad=15)
plt.xlabel("Taxanomic Profile", fontsize = 15, labelpad=15)
plt.title("Control group", fontsize=25)
plt.tight_layout()
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/boxplot_of_taxanomic_control.pdf")

################################################################################################
############################      Patient T1                           #########################
################################################################################################
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

#control = pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt", delimiter = '\t')
control = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T1_Metadata.txt',sep='\s+')
control.head()

sns.set(style='whitegrid')
plt.figure(figsize=(10,10))
sns.boxplot(data=control,width=0.5,palette='bright')
plt.xticks(rotation=45, ha='right',rotation_mode='anchor', fontsize=10)
plt.ylabel("Spread", fontsize=15,labelpad=15)
plt.xlabel("Metabolomic", fontsize = 15, labelpad=15)
plt.title("Patients group before therapy", fontsize=25)
plt.tight_layout()
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/boxplot_of_metabolimc_patient_T1.pdf")

#################################################################################
#################################  Metabolome ###################################
#################################################################################

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

control = pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T1.txt", delimiter = '\t')
#control = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
control.head()

sns.set(style='whitegrid')
plt.figure(figsize=(12,12))
sns.boxplot(data=control,width=0.5, palette = 'gist_rainbow') #,palette='tab20b')
plt.xticks(rotation=45, ha='right',rotation_mode='anchor', fontsize=10)
plt.ylabel("Spread", fontsize=15,labelpad=15)
plt.xlabel("Taxanomic Profile", fontsize = 15, labelpad=15)
plt.title("Patients group before therapy", fontsize=25)
plt.tight_layout()
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/boxplot_of_taxanomic_patient_T1.pdf")

################################################################################################
############################      Patient T2                           #########################
################################################################################################

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

#control = pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/transpose_with_column_names_intact_selected_mat_genus_high_prevelance_control.txt", delimiter = '\t')
control = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T2_Metadata.txt',sep='\s+')
control.head()

sns.set(style='whitegrid')
plt.figure(figsize=(10,10))
sns.boxplot(data=control,width=0.5,palette='bright')
plt.xticks(rotation=45, ha='right',rotation_mode='anchor', fontsize=10)
plt.ylabel("Spread", fontsize=15,labelpad=15)
plt.xlabel("Metabolomic", fontsize = 15, labelpad=15)
plt.title("Patients group after therapy", fontsize=25)
plt.tight_layout()
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/boxplot_of_metabolimc_patient_T2.pdf")

#################################################################################
#################################  Metabolome ###################################
#################################################################################

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

control = pd.read_csv("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T2.txt", delimiter = '\t')
#control = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/tab_separated_cleaned_controls_Metadata.txt',sep='\s+')
control.head()

sns.set(style='whitegrid')
plt.figure(figsize=(12,12))
sns.boxplot(data=control,width=0.5, palette = 'gist_rainbow') #,palette='tab20b')
plt.xticks(rotation=45, ha='right',rotation_mode='anchor', fontsize=10)
plt.ylabel("Spread", fontsize=15,labelpad=15)
plt.xlabel("Taxanomic Profile", fontsize = 15, labelpad=15)
plt.title("Patients group after therapy", fontsize=25)
plt.tight_layout()
plt.show()
plt.savefig("/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/boxplot_of_taxanomic_patient_T2.pdf")



