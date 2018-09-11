I choose the second challenge.

Since my capstone 3 was on trying to make the best model for amazon review labels, I decided to extend that project into this one.

Since I had already made a model that predicted labels, I will just use the best model from there to compare with a neural network here.

This first part is all from the capstone, applied to another set of amazon reviews from the same page: http://jmcauley.ucsd.edu/data/amazon/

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

def parse(path):
  g = gzip.open(path, 'rb')
  for l in g:
    yield eval(l)

def getDF(path):
  i = 0
  df = {}
  for d in parse(path):
    df[i] = d
    i += 1
  return pd.DataFrame.from_dict(df, orient='index')

df = getDF('Google Drive/Python/reviews_Patio_Lawn_and_Garden_5.json.gz')
#df = getDF('Google Drive/Python/reviews_Automotive_5.json.gz')
df.fillna(0)

df['reviewText'] = df['reviewText'].str.replace('\d+', '')
df['reviewText'] = df['reviewText'].str.lower().str.split()

from stop_words import get_stop_words
from nltk.corpus import stopwords

stop_words = get_stop_words('en')         #About 900 stopwords
nltk_stop = stopwords.words('english')    #About 150 stopwords
stop_words.extend(nltk_stop)
df['reviewText'] = df['reviewText'].apply(lambda x: [item for item in x if item not in stop_words])

rating = list()
rating.append(len(df[df['overall'] == 1.0]))
rating.append(len(df[df['overall'] == 2.0]))
rating.append(len(df[df['overall'] == 3.0]))
rating.append(len(df[df['overall'] == 4.0]))
rating.append(len(df[df['overall'] == 5.0]))

```

At this point I stop in the processing to see what the load balancing was.  

![](https://github.com/alexanderlee08/data-science-unit-4/blob/master/download-14.png)

Since it was so imbalanced, I downloaded a library to do load balancing and used that, once I finished cleaning the dataset.

```python
import string

def remove_punctuations(text):
    for punctuation in string.punctuation:
        text = text.replace(punctuation, '').replace('\n', ' ').replace('\r', '')
    return text

df['reviewText'] = df['reviewText'].apply(lambda x: [remove_punctuations(y) for y in x])

from nltk.stem.snowball import SnowballStemmer
stemmer = SnowballStemmer("english")
df['reviewText_snowball'] = df['reviewText'].apply(lambda x: [stemmer.stem(y) for y in x])

from collections import Counter

words = list()

df['reviewText_snowball'].apply(lambda x: words.extend(x))

wordnumber = Counter(words)

filtered_wordnumber = dict()
#of words before stop and stemming and the # of words after
#of words frequency
for key, value in wordnumber.items():
    #if ((value < 4104) & (value > 2)):
        #nostop_goodnumber.update({key: value})
    if ((key != '') & (value > 2) & (value < 5308.8)):
        filtered_wordnumber.update({key: value})

wordlist = list(filtered_wordnumber.values())
plt.hist(wordlist, bins = 50)
plt.xlabel('Number of Words per Appearance')
plt.ylabel('Number of Appearances')
plt.axvline(np.mean(wordlist), color='r')
print(np.mean(wordlist))
print(np.std(wordlist))

wordfilter = list()

for key, value in filtered_wordnumber.items():
    if (key not in wordfilter):
        wordfilter.append(key)
        #print(key)

df2 = df.copy(deep=True)
#df2 = df.loc[df['helpful'].apply(lambda x: x[1] > 0)].copy(deep=True)
rawY = df2['overall'].apply(lambda x: x > 3.0)

for key in wordfilter:
    #df2[str(key)] = df2.reviewText.contains(str(key), case=False)
    df2[str(key)] = df2['reviewText_snowball'].apply(lambda x: (key in x))

df2 = df2.drop(['reviewText_snowball', 'reviewerID', 'asin', 'reviewerName', 'helpful', 'reviewText', 'overall', 'summary', 'unixReviewTime','reviewTime'], axis=1)

from imblearn.under_sampling import RandomUnderSampler

X_res, y_res = RandomUnderSampler(ratio=1.0, random_state=0).fit_sample(df2, rawY)

df_y = pd.DataFrame(np.array(y_res))
df_x = pd.DataFrame(np.array(X_res), columns=df2.columns)

t_X = df_x[df_x.index % 5 != 0].copy(deep=True)
t_Y = df_y[df_y.index % 5 != 0].copy(deep=True)

v_X = df_x[df_x.index % 5 == 0].copy(deep=True)
v_Y = df_y[df_y.index % 5 == 0].copy(deep=True)
```

At this point I made two balanced subsample loads.

Going back to unit 3 capstone, I run gradient booster at the top hyper parameters of 1750 trees and 12 levels deep:

```python
from xgboost import XGBClassifier
from sklearn.model_selection import KFold

xlf = XGBClassifier(max_depth=12,
   min_child_weight=1,
   learning_rate=0.1,
   n_estimators=1750,
   silent=True,
   objective='binary:logistic',
   gamma=0,
   max_delta_step=0,
   subsample=1,
   colsample_bytree=1,
   colsample_bylevel=1,
   reg_alpha=0,
   reg_lambda=0,
   scale_pos_weight=1,
   seed=1,
   missing=None)
        
kfold = KFold(n_splits=5, random_state=7)

score = cross_val_score(xlf, t_X, t_Y.values.ravel(), cv=kfold)
print(score)
#[0.48849945 0.48464912 0.68092105 0.59429825 0.54824561]
```

I also run a neural network, following the challenge, which was the highest scoring model there.  I will compare these two algorithms.

```python
from sklearn.neural_network import MLPClassifier

mlp = MLPClassifier(hidden_layer_sizes=(500,500,500), solver = 'adam', activation = 'relu')

score2 = cross_val_score(mlp, t_X, t_Y.values.ravel(), cv=5)
print(score2)
#[0.64950712 0.68969298 0.69188596 0.64802632 0.62719298]

mlp.fit(t_X, t_Y.values.ravel())

xlf.fit(t_X, t_Y.values.ravel())

m_pred = mlp.predict(v_X)
x_pred = xlf.predict(v_X)

#I am going to compare their confusion matrixes.

from sklearn.metrics import confusion_matrix

confusion_matrix(v_Y.values.ravel(), m_pred)
array([[401, 170],
       [169, 401]])

confusion_matrix(v_Y.values.ravel(), x_pred)
array([[391, 180],
       [164, 406]])
```

These are very similar looking with very similar errors.  Let's see if I can't make a better neural network.  I am going to follow the same kind of exploration to see what kind of neural network I can get.

```python
cross = list()

for i in range(0, 6):
    size = (i + 1) * 250
    cross.append(list())

    mlp = MLPClassifier(hidden_layer_sizes=(size,))
    score = cross_val_score(mlp, t_X, t_Y.values.ravel(), cv=5)
    cross[i].append(score)

    print(str(size) + str(' 1 ') + str(score) + " " + str(np.mean(score)))
    
    mlp = MLPClassifier(hidden_layer_sizes=(size,size,))
    score = cross_val_score(mlp, t_X, t_Y.values.ravel(), cv=5)
    cross[i].append(score)

    print(str(size) + str(' 2 ') + str(score) + " " + str(np.mean(score)))
    
    mlp = MLPClassifier(hidden_layer_sizes=(size,size,size))
    score = cross_val_score(mlp, t_X, t_Y.values.ravel(), cv=5)
    cross[i].append(score)

    print(str(size) + str(' 3 ') + str(score) + " " + str(np.mean(score)))

#result
250 1 [0.66484118 0.66885965 0.69407895 0.65570175 0.63157895] 0.6630120962318171
250 2 [0.6736035  0.67214912 0.70504386 0.66557018 0.63267544] 0.669808420284007
250 3 [0.6746988  0.6875     0.6875     0.64912281 0.625     ] 0.6647643204396534
500 1 [0.66703176 0.67982456 0.69736842 0.64912281 0.63596491] 0.6658624930343383
500 2 [0.68236583 0.68092105 0.70175439 0.65789474 0.63596491] 0.6717801829326876
500 3 [0.66703176 0.6875     0.68859649 0.65899123 0.65241228] 0.6709063526834611
750 1 [0.66593647 0.68201754 0.69736842 0.65460526 0.63596491] 0.6671785227032532
750 2 [0.66155531 0.6875     0.70394737 0.64583333 0.62171053] 0.6641093080455794
750 3 [0.66155531 0.69407895 0.70614035 0.64692982 0.63267544] 0.6682759747122461
1000 1 [0.6736035  0.67434211 0.70285088 0.6622807  0.62828947] 0.6682733325647087
1000 2 [0.6736035  0.68092105 0.70833333 0.65789474 0.62719298] 0.6695891220383928
1000 3 [0.6626506  0.69188596 0.69846491 0.63815789 0.63048246] 0.6643283660959628
1250 1 [0.67141292 0.68311404 0.70285088 0.66337719 0.63377193] 0.6709053919025385
1250 2 [0.66484118 0.68530702 0.70833333 0.65570175 0.625     ] 0.667836657635326
1250 3 [0.68346112 0.6995614  0.69298246 0.64583333 0.62171053] 0.6687097672988606
1500 1 [0.6736035  0.67214912 0.7127193  0.64802632 0.63925439] 0.6691505255471648
1500 2 [0.66155531 0.6754386  0.70065789 0.64692982 0.64035088] 0.6649865010280356
1500 3 [0.67031763 0.68311404 0.70614035 0.65679825 0.63048246] 0.6693705443784709
```

All these scores look very similar.  So a chart will help me compare their relative accuracies.

![](https://github.com/alexanderlee08/data-science-unit-4/blob/master/download-15.png)

As it appears two hidden layers of 500 looks the most accurate.  It also has an okay standard deviation size; not the lowest but also not the highest, even if it has the most accuracy.  2 layers also looks to be generally more stable than 3.  That's not a whole lot of data to go through, but in picking that size and layeredness, I went ahead and tried all the different types of activators and solvers.

```python
model_t = list()
cross_t = list()

solver = ['lbfgs', 'sgd', 'adam']
activation = ['identity', 'logistic', 'tanh', 'relu']

for i in range(len(solver)):
    for j in range(len(activation)):        
        mlp = MLPClassifier(hidden_layer_sizes=(500,500), solver = solver[i], activation = activation[j])
        model_t.append(mlp)

        score = cross_val_score(mlp, t_X, t_Y.values.ravel(), cv=5)
        cross_t.append(score)
        print(solver[i] + " " + activation[j] + " " + str(np.mean(score)))

#results
lbfgs identity 0.6533651351818758
lbfgs logistic 0.6634506927230454
lbfgs tanh 0.6533653753771065
lbfgs relu 0.6702460559943122
sgd identity 0.6704677561922331
sgd logistic 0.5001095290251917
sgd tanh 0.6735369708499068
sgd relu 0.6873493975903615
adam identity 0.6270541496128053
adam logistic 0.6568724659403162
adam tanh 0.6408629734247997
adam relu 0.6713432678080744
```

![](https://github.com/alexanderlee08/data-science-unit-4/blob/master/download-16.png)

From here it looks like solver sgd with activation relu works best.

So let's pull up a confusion matrix to compare.

```python
model_t[7].fit(t_X, t_Y.values.ravel())
m_pred2 = model_t[7].predict(v_X)

confusion_matrix(v_Y.values.ravel(), m_pred2)

#results
array([[394, 177],
       [166, 404]])

confusion_matrix(v_Y.values.ravel(), m_pred)
#results
array([[401, 170],
       [169, 401]])
```

That's not too statisfactory.  It did worse.  So let's extend the exploration farther, into deeper layers or deeper neural networks.

![](https://github.com/alexanderlee08/data-science-unit-4/blob/master/download-17.png)

We have some strange behavior around 1750, but it clearly looks like 2 layers of 2000 works best.

When we run 2000 by itself we get this confusion matrix:

```python
array([[405, 166],
       [165, 405]])

#When we run 2000 with the highest scoring pair of activator and solver we get this confusion matrix:
array([[395, 176],
       [175, 395]])
```

At this point I stop.  There doesn't seem to be a clear rule which settings do better.  two layers of 2000 out perform all the others.  I suppose I could run through each combination of activator and solver but I think at this point I have demonstrated enough methodology.
