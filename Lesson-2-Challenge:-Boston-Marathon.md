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

Now that we have stable clusters for both dataset, we need to look at their original data.  So I re-apply the labels back onto the regular data set and then chart the data to compare.  This involves inserting everything into a dataframe and then splitting it back out.

```python
def test(index):
    return mlabels[index]

M6 = M4.copy(deep=True).reset_index(drop=True)
M6['label'] = M6.apply(axis=1, func=lambda x: test(x.name))

def test(index):
    return flabels[index]

F6 = F4.copy(deep=True).reset_index(drop=True)
F6['label'] = F6.apply(axis=1, func=lambda x: test(x.name))

uM_1 = M6[M6['label'] == 1]
uM_0 = M6[M6['label'] == 0]
uF_1 = F6[F6['label'] == 1]
uF_0 = F6[F6['label'] == 0]

uF_1.drop(['label'], axis=1, inplace=True)
uM_0.drop(['label'], axis=1, inplace=True)
uM_1.drop(['label'], axis=1, inplace=True)
uF_0.drop(['label'], axis=1, inplace=True)

#these frames will have done the processing we want.
uF_1_des = uF_1.describe()
uM_1_des = uM_1.describe()
uM_0_des = uM_0.describe()
uF_0_des = uF_0.describe()

#these two frames will be the basis for our analysis
uM0_s = uM_0_des[col]
uM1_s = uM_1_des[col]
uF1_s = uF_1_des[col]
uF0_s = uF_0_des[col]

uM0_c = uM_0_des[['pace', 'age']]
uM1_c = uM_1_des[['pace', 'age']]
uF0_c = uF_0_des[['pace', 'age']]
uF1_c = uF_1_des[['pace', 'age']]
```

In order to chart the data, since we have two kinds of data.  We have data about the runners (such as age and pace) and we have data about their performance (mainly their times and ranking).  Since both are different, I have ordered the performance by distance and set aside age and pace on a different plot.

```python
plt.plot(uM0_s.iloc[1], label='top male')
plt.plot(uF0_s.iloc[1], label='top female')
plt.plot(uM1_s.iloc[1], label='rest male')
plt.plot(uF1_s.iloc[1], label='rest female')
plt.xticks(rotation=70)
plt.legend()
plt.title('Distribution of runners')
plt.ylabel('Time spent')
plt.xlabel('Distance ran')
```
Here we see something interesting.  When I originally charted this with the normalized data, only the top runners were represented properly.  With the raw data we see that the same pattern of pace is taken, suggesting that people generally train to run in the same strategy, or have the same bodily impact at the same distances.  The main difference then, between runners, as a group is that they take different paces.

This would be significant to businesses looking to advertise, or organizations looking to help the runners.

![](https://github.com/alexanderlee08/data-science-unit-4/blob/master/download-7.png)

For the last two charts we can see the distribution of those who run.

We see some surprising information.  For the age of the participants, top runners tend to have a greater pace but the variance of women is greater than of men.  Non-top running women were older than non-top running men, although the standard deviation was slightly less for women than men.  For age the true is reverse.  Top runners tend to be younger but the variance of men is greater.  Older women tend to run slower than the top women yet older women tend to be both slower and younger than their male counterparts.  Older men tend to run slower than the top men while their variance is the similar to their female counterparts while they are faster.

With top runners, the men are faster (5.910401) than women (4.651111) by 27% while having less variation (0.602428) (0.844992) by 27.8%.  Women are younger (29.555556) than their male counterparts (32.284281) by 8.45% while having greater variation in age (8.472177) (7.165391) by 18%.

![](https://github.com/alexanderlee08/data-science-unit-4/blob/master/download-10.png)