The drill used TFIDF to create 1948 features.

We then used SVD to reduce the number of features to 130.

I tried running the same code but with 1-3 n-grams under TFIDF.

When the top 4 components were printed, they consisted of "Oh!" "Ah!" as the first two, things Mr. Knightly did, and things Emma did.

I then noticed that percentage of features created by TFIDF could be increased if the number of features limited by SVD were increased.  So I made this chart:

![](https://github.com/alexanderlee08/data-science-unit-4/blob/master/download-18.png)

I am not sure what else to do.  Since it is unsupervised there is no baseline for whether or not the first step, with TFIDF yields anything useful.  However, the number of features SVD creates is also arbitrary, as there is no business case.  But with the chart, I can see how useful that is, if there was a threshold as far as how much of the TFIDF information we want to capture.