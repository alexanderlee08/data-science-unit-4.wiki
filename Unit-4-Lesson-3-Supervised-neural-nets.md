The data is given and cleaned up as part of the exercise.

The baseline to beat is given in the drill as well: a single hidden layer of 1000 perceptions.

```python
from sklearn.neural_network import MLPClassifier

# Establish and fit the model, with a single, 1000 perceptron layer.
mlp = MLPClassifier(hidden_layer_sizes=(1000,))
mlp.fit(t_X, t_Y)

from sklearn.model_selection import cross_val_score
score = cross_val_score(mlp, v_X, v_Y, cv=5)

print(score)
#[0.23537736 0.58018868 0.1543545  0.46706021 0.48382527]
#this has a modest mean of 0.384161204
```

I played a little bit with the number of layers and decided to run a loop to test layers with a step of 250 (starting with 250) for up to 5 hidden layers of the same size.

My intention is to compare the mean accuracy and the standard deviation.  My guess is that more layers could give rise to greater accuracy but it could also give rise to a narrowing of the standard deviation.

Towards the end the process was taking too long, so I cut it sort.  Below is the code and the result.  One error that I did was that I did cross validation the validation set instead of the training set.  So the training set is smaller.  So the results may be overfit.

```python
model = list()
cross = list()

for i in range(0, 6):
    size = (i + 1) * 250
    model.append(list())
    cross.append(list())

    mlp = MLPClassifier(hidden_layer_sizes=(size,))
    mlp.fit(t_X, t_Y)
    model[i].append(mlp)

    score = cross_val_score(mlp, v_X, v_Y, cv=5)
    cross[i].append(score)

    print(str(size) + str(' 1 ') + str(score))
    
    mlp = MLPClassifier(hidden_layer_sizes=(size,size,))
    mlp.fit(t_X, t_Y)
    model[i].append(mlp)

    score = cross_val_score(mlp, v_X, v_Y, cv=5)
    cross[i].append(score)

    print(str(size) + str(' 2 ') + str(score))
    
    mlp = MLPClassifier(hidden_layer_sizes=(size,size,size))
    mlp.fit(t_X, t_Y)
    model[i].append(mlp)

    score = cross_val_score(mlp, v_X, v_Y, cv=5)
    cross[i].append(score)

    print(str(size) + str(' 3 ') + str(score))
    
    mlp = MLPClassifier(hidden_layer_sizes=(size,size,size,size))
    mlp.fit(t_X, t_Y)
    model[i].append(mlp)

    score = cross_val_score(mlp, v_X, v_Y, cv=5)
    cross[i].append(score)

    print(str(size) + str(' 4 ') + str(score))
    
    mlp = MLPClassifier(hidden_layer_sizes=(size,size,size,size,size))
    mlp.fit(t_X, t_Y)
    model[i].append(mlp)

    score = cross_val_score(mlp, v_X, v_Y, cv=5)
    cross[i].append(score)

    print(str(size) + str(' 5 ') + str(score))

#results
250 1 [0.52240566 0.62735849 0.4146802  0.38323495 0.55206612]
250 2 [0.55377358 0.26674528 0.53292424 0.37190083 0.42904368]
250 3 [0.46061321 0.6504717  0.55416568 0.54474616 0.24085006]
250 4 [0.56226415 0.64433962 0.58295964 0.55395514 0.48642267]
250 5 [0.5875     0.67358491 0.52017937 0.56434475 0.51829988]
500 1 [0.15377358 0.61816038 0.29336795 0.56340024 0.33742621]
500 2 [0.48466981 0.64787736 0.55251357 0.18347107 0.55064935]
500 3 [0.58160377 0.55353774 0.48288884 0.53789847 0.51617473]
500 4 [0.57051887 0.64716981 0.48100071 0.56505313 0.5227863 ]
500 5 [0.58042453 0.66603774 0.52442766 0.53553719 0.47390791]
750 1 [0.55117925 0.55400943 0.41113996 0.5596222  0.48878394]
750 2 [0.56674528 0.64646226 0.5676186  0.51641086 0.4772137 ]
750 3 [0.54646226 0.53561321 0.50696247 0.52184179 0.5485242 ]
750 4 [0.58042453 0.53466981 0.49256549 0.49563164 0.54120425]
750 5 [0.58301887 0.65589623 0.5485013  0.57780401 0.45501771]
1000 1 [0.12877358 0.23349057 0.40453151 0.42337662 0.38583235]
1000 2 [0.56391509 0.57051887 0.5544017  0.47674144 0.51475797]
1000 3 [0.56037736 0.53608491 0.52702384 0.39504132 0.52231405]
1000 4 [0.54575472 0.56981132 0.50696247 0.52373081 0.5107438 ]
1000 5 [0.59245283 0.59575472 0.55605381 0.51027155 0.49728453]
1250 1 [0.54386792 0.55424528 0.529384   0.54002361 0.24675325]
1250 2 [0.58537736 0.61556604 0.529384   0.50672963 0.52987013]
1250 3 [0.52995283 0.54787736 0.52230352 0.5149941  0.5270366 ]
1250 4 [0.5870283  0.53136792 0.57021477 0.52491145 0.4961039 ]
1250 5 [0.52783019 0.53985849 0.5088506  0.47650531 0.51239669]
1500 1 [0.45400943 0.52216981 0.37715365 0.17567887 0.32184179]
1500 2 [0.59127358 0.54221698 0.50554638 0.57142857 0.53530106]
```

I stopped at 2 layers of 1500.  You can see in general that having one hidden layer seems to fluctuate more.  I chart the two aspects of standard deviation and mean from the point of view of the layer size and the number of layers


