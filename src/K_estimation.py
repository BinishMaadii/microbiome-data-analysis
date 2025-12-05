from sklearn.metrics import mean_squared_error, explained_variance_score, r2_score, mean_absolute_error, median_absolute_error
from sklearn.preprocessing import PowerTransformer
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import ElasticNet
from skopt import BayesSearchCV
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/trasnpose_with_column_names_intact_selected_mat_genus_high_prevelance_patient_T2.txt',sep='\s+')
#data_group3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/relative_abundance_per_subject_patient_T2.txtt',sep='\s+')
feature_data_3 = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/cleaned_patient_T2_Metadata.txt',sep='\s+')
onecolumn = pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/one_column_patient2.csv', sep ='\s+')
#group4 = pd.concat([data_group3, feature_data_3], axis=0)
data2 = pd.concat([onecolumn, feature_data_3], axis='columns')
data11 = pd.concat([data2,  data_group3], axis= 'columns')
#data11.to_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Patients_after_therapy.txt', sep='\t', index=False)
selected_features= pd.read_csv('/Users/binishbatool/Downloads/kgmi_a_1902771_sm3349/backup/Model_Training/Patient_T2_MI_kfold.txt', sep ='\s+')
selected_predictors = pd.concat([data11[selected_features.iloc[:,0]], data11['BMI']], axis='columns')

constant = 0.0000009
from sklearn.experimental import enable_iterative_imputer
#from sklearn.impute import IterativeImputer
#imputer = IterativeImputer(random_state=0)
#data11_imputed = imputer.fit_transform(data11)
#data11_ = pd.DataFrame(data11_imputed, columns=data11.columns)
data11_ = selected_predictors.fillna(constant)
#data = np.log(data11_.replace(0,constant))
dataas = (data11_.replace(0,constant))
list_of_feature = []
X = dataas.drop(['BMI'], axis= 1)
k = dataas['BMI']
db_scores = []
for k in range(2, 15):
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X)
    score = davies_bouldin_score(X, kmeans.labels_)
    db_scores.append(score)

plt.plot(range(2, 15), db_scores, '-o')
plt.xlabel('Number of Clusters, k')
plt.ylabel('Davies-Bouldin Index')
plt.title('Davies-Bouldin Index For Optimal k')
plt.show()
