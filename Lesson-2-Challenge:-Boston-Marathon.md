The exercise is to run clustering on a dataset of the Boston Marathon.

There are a variety of options here, but I opted to cluster the runner's numeric data rather than their categorical data.

So the first step was to get the data and then clean it of the categorical information.  This means dropping location data, gender division and so on.

![](https://github.com/alexanderlee08/data-science-unit-4/blob/master/Screen%20Shot%202018-08-31%20at%2019.46.34.png)

```python
import numpy as np
import pandas as pd
import scipy
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
from sklearn.decomposition import PCA
from sklearn.cluster import MiniBatchKMeans
%matplotlib inline

df = pd.read_csv("Google Drive/Python/boston_marathon_2013.csv", error_bad_lines=False)
```

One thing I noticed when playing with the data is that men and women have the same distribution, although the distribution curve is shifted.

![](https://github.com/alexanderlee08/data-science-unit-4/blob/master/download-1.png)

In order not to confuse the algorithms, I opted to split the data into two frames, one for men and one for women.

Following the exercise, I then will split each dataframe into 4 samples and then run kmeans and meanshift.  Between these two algorithms, I will compare them with the silhouette data and see which is the higher score.

Kmeans will run iteratively for a number of different clusters whereas Meanshift will run through N^2 combinations of quantiles and sample sizes.  When I find the highest silhouette score for each dataframe, I will chart that algorithm's clustering method using PCA with 2 components and see if the clustering collects the data into clearly defined groups.

Since I am doing the same for men and women I will only post the men's algorithm and results.

```python
X = df.drop(['name', 'division', 'bib', 'ctz', 'city', 'state', 'country', 'genderdiv'], axis=1).copy(deep=True)
M = X[X['gender'] == 'M']
F = X[X['gender'] == 'F']

M2 = M.drop(['gender'], axis=1).copy(deep=True)
F2 = F.drop(['gender'], axis=1).copy(deep=True)

M4 = M2.apply(pd.to_numeric, errors='coerce')
M4.replace([np.inf, -np.inf], np.nan)
M4.dropna(inplace=True)

F4 = F2.apply(pd.to_numeric, errors='coerce')
F4.replace([np.inf, -np.inf], np.nan)
F4.dropna(inplace=True)
```

Now the two dataframes are set to be split into samples.  I decided to run the algorithms both on the raw data and the normalized data to see which clustering method works better.  It turns out that the normalized data is better, so I am only going to show the code for that.

```python
from sklearn.model_selection import train_test_split

M3half1, M3half2 = train_test_split(
    M4,
    test_size=0.5,
    random_state=42)

# Then we halve the halves.
M31, M32 = train_test_split(
    M3half1,
    test_size=0.5,
    random_state=42)
M33, M34 = train_test_split(
    M3half2,
    test_size=0.5,
    random_state=42)

M31_norm = normalize(M31)
M32_norm = normalize(M32)
M33_norm = normalize(M33)
M34_norm = normalize(M34)

from sklearn import metrics
from sklearn.cluster import MeanShift, estimate_bandwidth
from sklearn.cluster import KMeans

Msplit = list()
for i in range(2, 40):
    temp4 = list()
    
    for sample in [M31_norm, M32_norm, M33_norm, M34_norm]:
        labels = KMeans(n_clusters=i, random_state=42).fit_predict(sample)
        temp4.append(metrics.silhouette_score(sample, labels, metric='euclidean'))

    Msplit.append(np.mean(temp4))
    print("Number of estimated clusters: " + str(i) + ", score: " + str(np.mean(temp4)))
```

The graph below shows that the silhouette score drops for Kmeans as the clusters increase in number.  It turns out the same is true for the normalized data for women.

![](https://github.com/alexanderlee08/data-science-unit-4/blob/master/download-3.png)

The score for the normalized men at 2 clusters was highest with 0.8577584882513452.  For the normalized women, at 2 clusters the score was highest with 0.9474281992924031.

For completeness sake, while meanshift did not perform as well, I show the code and the score below.

```python

nskewM3 = list() #how important one element is over the others.
nsizeM3 = list() #the number the algorithm uses to try and guage how many groups there may be
ndistM3 = list() #how the clusters clump in actual groups
nssM3 = list()
for i in range(10):
    q = (i + 1) * .05
    nskewM3.append(list())
    nsizeM3.append(list())
    ndistM3.append(list())
    nssM3.append(list())
    for j in range(5):
        #64 * 250 = 16000 so we can get a resolution on the entire dataframe.
        n = (j + 1) * 500
        
        temp3 = list()
        temp4 = list()
        for sample in [M31_norm, M32_norm, M33_norm, M34_norm]:
            bandwidth = estimate_bandwidth(sample, quantile=q, n_samples=n)
            ms = MeanShift(bandwidth=bandwidth, bin_seeding=True).fit(sample)
            labels = ms.labels_

            num = len(np.unique(labels))
            
            temp3.append(num)
            if (num == 1):
                temp4.append(1)
            else: 
                temp4.append(metrics.silhouette_score(sample, labels, metric='euclidean'))
            
        nskewM3[i].append(q)
        nsizeM3[i].append(n)
        ndistM3[i].append(np.mean(temp3))
        nssM3[i].append(np.mean(temp4))
        print("Number of estimated clusters: " + str(np.mean(temp3)) + ", quantile: " + str(q) + ", sample size: " + str(n) + ", score: " + str(np.mean(temp4)))
```

What's interesting here is that with smaller quantiles, mean shift creates more clusters.  As the quantiles increase, so the number of clusters drop.  But as the number of clusters drop, so the silhouette score goes up, even if it never reaches the accuracy that Kmeans offers right from the start.  The highest accuracy for men is 0.7970492335733451 with 2000 sample size and 0.5 quantile.  For women, it is 0.7731512481395976 with 1000 sample size and a 0.5 quantile.

![](https://github.com/alexanderlee08/data-science-unit-4/blob/master/download-4.png)
![](https://github.com/alexanderlee08/data-science-unit-4/blob/master/download-5.png)

What happens next is with the highest silhouette score, I run the algorithm and chart the result to see if it is indeed stable.  As it turns out, it is stable.  Interestingly, there is a huge gap between women who finished first and women who finished later.  This perhaps explains the 97% accuracy with 2 clusters and kmeans.

![](https://github.com/alexanderlee08/data-science-unit-4/blob/master/download-6.png)

Now that we have stable clusters for both dataset, we need to look at their original data.  So I re-apply the labels back onto the normalized data set and then chart the data to compare.  This involves inserting everything into a dataframe and then splitting it back out.

```python
def test(index):
    return flabels[index]

df_F4_norm = pd.DataFrame(F4_norm, columns = F4.columns)
df_F4_norm['label'] = df_F4_norm.apply(axis=1, func=lambda x: test(x.name))

def test(index):
    return mlabels[index]

df_M4_norm = pd.DataFrame(M4_norm, columns = F4.columns)
df_M4_norm['label'] = df_M4_norm.apply(axis=1, func=lambda x: test(x.name))

M_1 = df_M4_norm[df_M4_norm['label'] == 1]
M_0 = df_M4_norm[df_M4_norm['label'] == 0]
F_1 = df_F4_norm[df_F4_norm['label'] == 1]
F_0 = df_F4_norm[df_F4_norm['label'] == 0]
```

In order to chart the data, since we have two kinds of data, 