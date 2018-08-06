
I generated a great many graphs.

# Mean shift
First thing I did was to vary the size of the standard deviation and the centers of the blobs.

From there I noticed that if the blobs for mean shift touched too much then the program seemed to think that the blobs were the same group.  Also, when I dropped the sample size or the quantile of the bandwidth, the program would think there were more groups than there were.  When I increased the quantile or the sample size then the program would think there were less groups.  The quantile seemed to be more sensitive than the sample size.

So I made a few loops inside each other.

```python
# The coordinates of the centers of our blobs.
centers = [[10, 10], [-10, -10], [10, -10], [-10, 10]]

for i in range(10):
    j = i + 1
    X, y = make_blobs(
        n_samples=10000,
        centers=centers,
        cluster_std=j,
        n_features=2,
        random_state=42)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.8, random_state=42)
    

    # Here we set the bandwidth. This function automatically derives a bandwidth
    # number based on an inspection of the distances among points in the data.
    bandwidth = estimate_bandwidth(X_train, quantile=0.2, n_samples=500)

    # Declare and fit the model.
    ms = MeanShift(bandwidth=bandwidth, bin_seeding=True)
    ms.fit(X_train)

    # Extract cluster assignments for each data point.
    labels = ms.labels_

    # Coordinates of the cluster centers.
    cluster_centers = ms.cluster_centers_

    # Count our clusters.
    n_clusters_ = len(np.unique(labels))

    print("STD: " + str(j))
    print("Number of estimated clusters: {}".format(n_clusters_))
    plt.scatter(X_train[:, 0], X_train[:, 1], c=labels)
    plt.show()
```

I am only going to show select graphs since are too many to present and many of the graphs do not add new information.

First I am going to compare how changing the quantile can impact how many groups there seem to be regardless of sample size.

Here is 

STD: 1
Quantile: 0.4
Samples: 250
Number of estimated clusters: 1
![](https://github.com/alexanderlee08/data-science-unit-4/blob/master/Other%20Drill%20Methods/output_2_21.png)

VS

STD: 1
Quantile: 0.2
Samples: 2500
Number of estimated clusters: 4
![](https://github.com/alexanderlee08/data-science-unit-4/blob/master/Other%20Drill%20Methods/output_2_19.png)

Even when I increase the same size to be 3000, it seems the threshold between seeing 2 groups vs 4 groups is at .25 to .26

STD: 2
Quantile: 0.26
Samples: 3000
Number of estimated clusters: 2
![](https://github.com/alexanderlee08/data-science-unit-4/blob/master/Other%20Drill%20Methods/1.png)

When I decrease the quantile to .25, mean shift thinks there are 4 groups.

STD: 2
Quantile: 0.25
Samples: 3000
Number of estimated clusters: 4
![](https://github.com/alexanderlee08/data-science-unit-4/blob/master/Other%20Drill%20Methods/2.png)

And then, of course, if the blobs overlap each other then mean shift will think there are less groups regardless of the other settings.

At 7 standard deviations, the groups start to merge to the point where even a smaller quantile and a smaller sample doesn't stop mean shift from thinking there are 3 groups.

STD: 7
Quantile: 0.2
Samples: 250
Number of estimated clusters: 3
![](https://github.com/alexanderlee08/data-science-unit-4/blob/master/Other%20Drill%20Methods/output_2_19.png)

Eventually the algorithm sees all data points as belonging to the same group.

STD: 7
Quantile: 0.4
Samples: 250
Number of estimated clusters: 1

![](https://github.com/alexanderlee08/data-science-unit-4/blob/master/Other%20Drill%20Methods/output_2_621.png)

There is, however, the curious activity when quantiles are too small.  Then we'll get estimations of multiple groups even when they have a small standard deviation and are far apart.

STD: 1
Quantile: 0.05
Samples: 250
Number of estimated clusters: 9

![](https://github.com/alexanderlee08/data-science-unit-4/blob/master/Other%20Drill%20Methods/output_4_1.png)

As it turns out when there is a tiny quartile, the algorithm thinks there are many clusters even when the data is close together.

STD: 10
Quantile: 0.05
Samples: 250
Number of estimated clusters: 16

![](https://github.com/alexanderlee08/data-science-unit-4/blob/master/Other%20Drill%20Methods/output_4_601.png)


# Affinity

Like the other algorithm, I ran this in a loop, testing for standard deviation and the number of features.  The operant conditon however turns out to be the damping.  Beyond that, the standard deviation of the groups seemed to effect the number of clusters more than anything else.

Estimated number of clusters: 32
STD: 5
damping: 0.98

![](https://github.com/alexanderlee08/data-science-unit-4/blob/master/Other%20Drill%20Methods/3.png)

VS

Estimated number of clusters: 171
STD: 5
damping: 0.5

![](https://github.com/alexanderlee08/data-science-unit-4/blob/master/Other%20Drill%20Methods/4.png)

From here you can see the number of clusters increase with less damping.

Interestingly, when we decrease the standard deviation to 0.5 but vary the damping, the algorithm becomes more accurate with higher damping but far less accurate.

Estimated number of clusters: 1495
STD: .5
damping: 0.5

![](https://github.com/alexanderlee08/data-science-unit-4/blob/master/Other%20Drill%20Methods/5.png)

VS

Estimated number of clusters: 4
STD: .5
damping: 0.8

![](https://github.com/alexanderlee08/data-science-unit-4/blob/master/Other%20Drill%20Methods/6.png)

I have no idea why this is.


# Spectral Clustering

This algorithm requires that we tell it how many clusters we think there are.  As expected when the data sets overlap, the algorithm seems to think there boundaries are oddly distributed, probably dependent on the random sampling it is using.


When using rbf, even with high standard deviations of 4, with a center at 5, we somewhat get the preservation of four clusters:

![](https://github.com/alexanderlee08/data-science-unit-4/blob/master/Other%20Drill%20Methods/7.png)

But at a standard deviation of 4.5, this fails and gives way to these eye shaped groupings:

![](https://github.com/alexanderlee08/data-science-unit-4/blob/master/Other%20Drill%20Methods/8.png)

We can do a little better with nearest neighbor.

![](https://github.com/alexanderlee08/data-science-unit-4/blob/master/Other%20Drill%20Methods/9.png)

But not that much better, unless we set the nearest neighbor high at 120, but then the groups become shifted with these hard boundaries going diagonally.

![](https://github.com/alexanderlee08/data-science-unit-4/blob/master/Other%20Drill%20Methods/10.png)


# Conclusion (last test)

Over all it seems like affinity, while the most complex, also overestimates how many clusters there are.  Perhaps it will do better with more blobs.

The other two algorithms do pretty well with spectral being the most robust (least sensitive) to settings.

When I try 12 blobs with 12 centers, I find that affinity still overestimates the number of clusters but arranges them nicely.  

Here is what it looks like without any algorithm: 

![](https://github.com/alexanderlee08/data-science-unit-4/blob/master/Other%20Drill%20Methods/11.png)

This is what affinity did:

![](https://github.com/alexanderlee08/data-science-unit-4/blob/master/Other%20Drill%20Methods/12.png)

Specter, being told how many blobs there are finds the 12 fairly straightforwardly if roughly.

![](https://github.com/alexanderlee08/data-science-unit-4/blob/master/Other%20Drill%20Methods/13.png)

Mean shift however has problems.  For this reason unless we understand the characteristics of the data well, mean shift is not the way to go.  Even at lower settings mean shift thought there were only 4 clusters.

![](https://github.com/alexanderlee08/data-science-unit-4/blob/master/Other%20Drill%20Methods/14.png)

So I think that unless you have an idea what the data characteristics should be you should not use mean shift.  Specter you need to know the clusters which is perhaps not always possible.  Affinity is the safest but it might be interesting to run it through another affinity test, if there was one to reduce the number of clusters.


I also add in k-means: https://github.com/alexanderlee08/data-science-unit-4/wiki/Lesson-2:-Drill-Other-Methods-P2