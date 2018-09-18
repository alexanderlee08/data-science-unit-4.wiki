The exercise is to create two models, one using Bag of Words and the other using TFIDF and then to see if I can't improve on it.  For time's sake, I decide to utilize amazon reviews despite the load imbalacing problem.  I scrub it with spacy for stopwords and then run the different programs.

To save time I decide to fit with random forest and see what happens.

# TFIDF

TFIDF works pretty quickly.

```python
from stop_words import get_stop_words
from nltk.corpus import stopwords

stop_words = get_stop_words('en')         #About 900 stopwords
nltk_stop = stopwords.words('english')    #About 150 stopwords
stop_words.extend(nltk_stop)

vectorizer = TfidfVectorizer(max_df=0.5, # drop words that occur in more than half the paragraphs
                             min_df=2, # only use words that appear at least twice
                             stop_words=stop_words,
                             ngram_range=(1,3),
                             lowercase=True, 
                             use_idf=True,
                             norm=u'l2', 
                             smooth_idf=True 
                            )

#Applying the vectorizer
rev3_tfidf=vectorizer.fit_transform(rev3)

from sklearn.model_selection import cross_val_score
from sklearn import ensemble

rfc = ensemble.RandomForestClassifier()
#rfc.fit(t_X, t_Y.values.ravel())
rfc_score = cross_val_score(rfc, t_X, t_Y.values.ravel(), cv=5)
print(np.mean(rfc_score))

rfc.fit(t_X, t_Y.values.ravel())
pred3 = rfc.predict(t_X)

cm = pd.crosstab(pred3, t_Y.values.ravel())
print(cm)
#results
-4.073587445121263
col_0    1    2    3     4     5
row_0                           
1      155    0    0     0     0
2        0  186    0     0     0
3        0    0  593     0     0
4        0    0    3  1606     5
5       11   11   36    67  5535
```

The results are surprisingly good with 98% accuracy.

# Bag of Words

I ran BoW 3 times.  The first time I did so without any balancing.  Given that the dataset was highly imbalanced with products rated above average with the vast majority of the results. The result was that Random Forest claimed all the results were 5.

I tried undersampling and oversampling.  Both of these resulted in random results with random forest claiming that either all the results were of one class.  Running the algorithm again would yield a different class, so the results were essentially random.