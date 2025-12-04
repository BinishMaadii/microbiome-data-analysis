# loading libraries
import pandas as pd
import numpy
import itertools
import seaborn as sns
import matplotlib.pyplot as plt

data=pd.read_csv("/Users/binishbatool/Downloads/breast-cancer.data")
print(data.shape)
data.head(3)

data.isna().sum()
data=data.dropna()

fig, axarr = plt.subplots(2, 2, figsize=(17,12), dpi=80, facecolor='w', edgecolor='k')
sns.set(style="white")
sns.countplot(x='Age', hue = 'Class',data = data, ax=axarr[0][0], palette="Accent_r")
axarr[0][0].set_title('Distribution of Age')
sns.countplot(x='Menopause', hue = 'Class',data = data, ax=axarr[0][1], palette="Accent_r")
axarr[0][1].set_title('Distribution of Menopause')
sns.countplot(x='Tumor_size', hue = 'Class',data = data,ax=axarr[1][0], palette="Accent_r")
axarr[1][0].set_title('Distribution of Tumor_size')
sns.countplot(x='breast', hue = 'Class',data = data, ax=axarr[1][1], palette="Accent_r")
axarr[1][1].set_title('Distribution of Breast')
fig.suptitle('Frequency Distribution of Different Categorical Variable', fontsize=16);





df2 = data.groupby('Age')['quad'].value_counts(normalize=True).unstack('quad').plot.bar(stacked=True)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.ylabel('Counts')
plt.title('Normalize stacked by quad and age', fontsize=22)
