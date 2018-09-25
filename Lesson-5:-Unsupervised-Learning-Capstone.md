For the data of several authors I choose to look at reviews of different product classifications on amazon.  I will collect 1000 reviews from 5 categories and then use TFIDF and kmeans in order to vectorize the language and then use unsupervised learning to attempt to find the clusters that best fit the ground truth of those product classifications.

Essentially I will build a model that predicts which product category a review belongs to.

I don't do much analysis of the raw data since I am fairly familiar with it.  These data sets are largely imbalanced since people tend not to write reviews of products they are unhappy with.  Since we are looking at the text per category, the imbalanced overall rating is not that relevant.

This project is essentially to demonstrate the overall methodology I would use.  At the end I will discuss some additional feature engineering and methods that could be used to improve this process.

# Data Engineering
The first step is to collect the data and create features from it.  The code below is what I used to collect the data.

```python
import pandas as pd
import gzip
import numpy as np
import matplotlib.pyplot as plt
get_ipython().run_line_magic('matplotlib', 'inline')
from sklearn import ensemble
from sklearn import datasets
from sklearn import linear_model
from sklearn.model_selection import cross_val_score
import re
import nltk
from nltk.corpus import stopwords
nltk.download('stopwords')
nltk.download('wordnet')

#function to read the file
def parse(path):
  g = gzip.open(path, 'rb')
  for l in g:
    yield eval(l)

#function to return a dataframe 
def getDF(path):
  i = 0
  df = {}
  for d in parse(path):
    df[i] = d
    i += 1
    if i == 999:
        break
  return pd.DataFrame.from_dict(df, orient='index')

df = list()
df.append(getDF('Google Drive/Python/U3/reviews_Musical_Instruments_5.json.gz'))
df.append(getDF('Google Drive/Python/U3/reviews_Amazon_Instant_Video_5.json.gz'))
df.append(getDF('Google Drive/Python/U3/reviews_Automotive_5.json.gz'))
df.append(getDF('Google Drive/Python/U3/reviews_Baby_5.json.gz'))
df.append(getDF('Google Drive/Python/U3/reviews_Patio_Lawn_and_Garden_5.json.gz'))
```

The next step is to clean the data of non-word related terms, such as numbers and punctuation.  I also remove the stop words.  From there, I rejoin the data into one long list.

```python
from stop_words import get_stop_words
from nltk.corpus import stopwords
import string
from nltk.stem.snowball import SnowballStemmer
stemmer = SnowballStemmer("english")
stop_words = get_stop_words('en')         #About 900 stopwords
nltk_stop = stopwords.words('english')    #About 150 stopwords
stop_words.extend(nltk_stop)

#now we remove the punctuation and line breaks.
def remove_punctuations(text):
    for punctuation in string.punctuation:
        text = text.replace(punctuation, '').replace('\n', ' ').replace('\r', '')
    return text

#since I am looking at 5 different dataframes, I made this function in order to be able to clean the data and then collect it together.
def clean(df_list):
    df_new = list()
    i = 0
    for df in df_list:
        df.fillna(0)
        df['reviewText'] = df['reviewText'].str.replace('\d+', '')
        df['reviewText'] = df['reviewText'].str.lower().str.split()
        df['reviewText'] = df['reviewText'].apply(lambda x: [item for item in x if item not in stop_words])
        #df['reviewText'] = df['reviewText'].apply(lambda x: [remove_punctuations(y) for y in x])
        df['reviewText_snowball'] = df['reviewText'].apply(lambda x: [stemmer.stem(y) for y in x])
        df['tfidf'] = df['reviewText_snowball'].apply(lambda x: ' '.join(x))
        df_list[i] = df[['tfidf']]
        i += 1
    return df_list
df = clean(df)

#one I have one dataframe with all the data.  It is read for feature engineering.
df2 = pd.concat(df)
```

## Generating the TFIDF
I am not sure what the best settings for TFIDF are.  What I discovered, playing around with TFIDF and Kmeans is that is that a minimum ngram usage greater than 2 results in a loss of accuracy (with the default Kmeans settings).  Additionally, word grams that are less than (1,6) also result in a loss of accuracy.  I left all the other settings the same for TFIDF.

## Generating SVD
Since I am not sure which settings for SVD are good I made an algorithm that will test features in steps of 500 for between 500 and 10500.

SVD however is fairly powerful, so I did not need as many as 10500 features.  TFIDF makes around 39813 features.  Since the reduction is so great, it turns out that SVD can sheer the TFIDF vectors even more without loss of information.

```python
acc6 = list()
for i in range(20):
    fea = (i + 1) * 500
    svd= TruncatedSVD(fea)
    lsa = make_pipeline(svd, Normalizer(copy=False))
    # Run SVD on the training data, then project the training data.
    tfidf6_lsa = lsa.fit_transform(tfidf6)

    variance_explained=svd.explained_variance_ratio_
    t = variance_explained.sum()
    acc6.append(t)
    if (i % 10 == 0):
        print(t)
```

I didn't need to run it longer than a range of 10 however, as I got this chart. 

![](https://github.com/alexanderlee08/data-science-unit-4/blob/master/download-19.png)

As it turns out having a SVD feature set that is around 4000 resulted in some crashes, so I reduced the number of features to 3500.  Even at 7 iterations, SVD captures somewhere around 90% of all the information for TFIDF, which is good enough for our purposes.

# Model
Now that we have the feature set, the trick is to find the right kmeans setting that will yield a high enough accuracy.  I first tried 4 clusters with an SVD setting at 4000 features.  Just to have a graph, I reduce the result with PCA into 2 dimensions and then show a scatter plot.  This is what is yielded.

```python
svd= TruncatedSVD(4000)
lsa = make_pipeline(svd, Normalizer(copy=False))
# Run SVD on the training data, then project the training data.
tfidf6_lsa = lsa.fit_transform(tfidf6)

from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
from sklearn.decomposition import PCA

df_norm = normalize(tfidf6_lsa)

# Reduce it to two components.
df_pca = PCA(2).fit_transform(df_norm)

# Calculate predicted values.
y_pred = KMeans(n_clusters=5).fit_predict(df_norm)

plt.scatter(df_pca[:, 0], df_pca[:, 1], c=y_pred)
plt.show()
```

![](https://github.com/alexanderlee08/data-science-unit-4/blob/master/download-19.png)

```python
from sklearn import metrics
    
metrics.adjusted_rand_score(y, y_pred)
```
This setting results in a score of 0.2654273640320924 which is fairly low.  Since we have 5 categories, how much was random?  Was there only one category correctly predicted?

```python
print(pd.crosstab(y_pred, yd))

col_0    0    1    2    3    4
row_0                         
0        8   15    2  605    2
1        0    0    0  162    0
2        0  839    0    0    0
3      958  145  888  232  997
4       33    0  109    0    0
```

This is not too bad although it looks like category 3 is not well.  Cluster 3 is also over predicting.  At first 
I thought that baby products were too general; that baby products include video and music.  So I changed that to clothes.  However when I run this algorithm over and over again, there seems to be one cluster that contains the majority of the data points.

So at this point I then create multiple clusters with kmeans to try and find if the subclusters can somehow be captured into one of the actual classes.

The problem I had with this is that I do not know of a metric that will count the membership of subclusters with ground truth.  The way I will do it is to generate an algorithm that will first produce the cross tabs, and then see for each sub-cluster where its membership lies with each class.  A sub-cluster will be considered to belong to a particular class when it has the largest membership in that class.  From there, I count the number of falsely categorized members and then divide that total by the total number of members to get the % inaccuracy.

I found that there is one class that is exceptionally low in inaccuracy.

```python
accuracy = list()
for result in results:
    predicted_clusters = list()
    ground_clusters = [] * len(result) #list of zeros in size of issues
    
    #collection
    for column in range(result.shape[1]):
        for row in range(len(result[column])):
            if (column == 0):
                predicted_clusters.append(list())
            predicted_clusters[row].append(result[column][row])
    
    #processing
    for row in range(len(predicted_clusters)):
        big = 0
        this = 0
        size = 0
        for c in range(len(predicted_clusters[row])):
            if (row == 0):
                ground_clusters.append(0)
            if (this < c):
                big = c
            this = predicted_clusters[row][c]
            if (c != row):
                size += this
        #if (big == row):
        ground_clusters[big] += size
    
    off = sum(ground_clusters)
    
    # % error
    print(off/4995)
    accuracy.append(off/4995)

#results
0.964964964964965
0.8660660660660661
0.8404404404404404
0.9997997997997998
0.8678678678678678
0.8998998998998999
0.9801801801801802
0.9991991991991992
0.8016016016016017
0.8898898898898899
0.9711711711711711
0.8408408408408409
0.9733733733733734
0.7499499499499499
0.9923923923923924
```

![](https://github.com/alexanderlee08/data-science-unit-4/blob/master/download-21.png)

It looks like 18 clusters is the most accurate out of these.

# Analysis and Method Addendum

When I look at the crosstab it becomes obvious that either Kmeans tends to use one of the categories as a "miscellaneous", OR TFIDF creates vectors that bunch together when it isn't sure what those vectors mean.  Without more testing, I cannot know.

For a deeper analysis I should look at the specific words that are in each cluster, which I am not sure how to uncover since I do not know how to decompose SVD values back into TFIDF and then correlate that result with particular rows (and then count the words in those rows).

At least when compared to this, if the problem is a clumping because of either TFIDF OR SVD then creating further subclusters should start to chip away at the miscellaneous clusters without, in general, influencing the accuracy for the other clusters.

This will tell us if we need to play with SVD or TFIDF further to increase the accuracy -- and if fiddling with Kmeans' settings can yield any better accuracy.

Other methods for better improvement might be to use cross-validation (which is not so important given the plethora of amazon reviews; just in the dataset alone I left out many tens of thousands of reviews), playing further with stop words, or stop words and combination of words.  
