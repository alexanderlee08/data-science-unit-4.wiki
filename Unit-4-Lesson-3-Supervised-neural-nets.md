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

Towards the end the process was taking too long, so I cut it sort.  Below is the code and the result performed with cross validation on the training set.

```python
for i in range(0, 5):
    size = (i + 1) * 250
    modelx.append(list())
    crossx.append(list())

    mlp = MLPClassifier(hidden_layer_sizes=(size,))
    #mlp.fit(t_X, t_Y)
    modelx[i].append(mlp)

    score = cross_val_score(mlp, t_X, t_Y, cv=5)
    crossx[i].append(score)

    print(str(size) + str(' 1 ') + str(score) + " "  + str(np.mean(score)))
    
    mlp = MLPClassifier(hidden_layer_sizes=(size,size,))
    #mlp.fit(t_X, t_Y)
    modelx[i].append(mlp)

    score = cross_val_score(mlp, t_X, t_Y, cv=5)
    crossx[i].append(score)

    print(str(size) + str(' 2 ') + str(score) + " "  + str(np.mean(score)))
    
    mlp = MLPClassifier(hidden_layer_sizes=(size,size,size))
    #mlp.fit(t_X, t_Y)
    modelx[i].append(mlp)

    score = cross_val_score(mlp, t_X, t_Y, cv=5)
    crossx[i].append(score)

    print(str(size) + str(' 3 ') + str(score) + " "  + str(np.mean(score)))
    
    mlp = MLPClassifier(hidden_layer_sizes=(size,size,size,size))
    #mlp.fit(t_X, t_Y)
    modelx[i].append(mlp)

    score = cross_val_score(mlp, t_X, t_Y, cv=5)
    crossx[i].append(score)

    print(str(size) + str(' 4 ')+ str(score) + " "  + str(np.mean(score)))
    
    mlp = MLPClassifier(hidden_layer_sizes=(size,size,size,size,size))
    #mlp.fit(t_X, t_Y)
    modelx[i].append(mlp)

    score = cross_val_score(mlp, t_X, t_Y, cv=5)
    crossx[i].append(score)

    print(str(size) + str(' 5 ') + str(score) + " "  + str(np.mean(score)))

#results
250 1 [0.50351509 0.61328056 0.42068884 0.47822747 0.53226188] 0.5095947686013845
250 2 [0.5843918  0.70786318 0.48413777 0.52555391 0.47128338] 0.5546460088377418
250 3 [0.61097655 0.71997401 0.55963845 0.5940325  0.47246514] 0.5914173268790384
250 4 [0.63608436 0.74200981 0.57251728 0.57548006 0.45450248] 0.5961187979862139
250 5 [0.62669109 0.70739056 0.58131978 0.61453471 0.46336563] 0.5986603552469749
500 1 [0.43728954 0.66509127 0.46381521 0.55491876 0.4995273 ] 0.5241284151877356
500 2 [0.59833402 0.72529096 0.55579843 0.59870015 0.50886315] 0.5973973414043148
500 3 [0.59862941 0.67271223 0.561588   0.58174298 0.49249586] 0.5814336973304082
500 4 [0.625096   0.71335736 0.59029952 0.59574594 0.4592295 ] 0.5967456629097375
500 5 [0.61475749 0.68104212 0.53145862 0.60254062 0.46779721] 0.5795192115894601
750 1 [0.60170142 0.65823832 0.53015892 0.45276219 0.53125739] 0.5548236462046449
750 2 [0.61251255 0.70939918 0.49335381 0.60602659 0.50567242] 0.585392911566484
750 3 [0.58002009 0.68352337 0.51627577 0.57423929 0.50395887] 0.5716034779371051
750 4 [0.63868376 0.69516158 0.53464879 0.59432792 0.49875916] 0.5923162395381383
750 5 [0.60441898 0.69852898 0.52064749 0.58889217 0.49095958] 0.5806894389211882
1000 1 [0.57978378 0.63360312 0.48939564 0.30918759 0.49078232] 0.5005504900117863
```

I stopped at 2 layers of 1000.  You can see in general that having one hidden layer seems to fluctuate more with three layers having less standard deviation.  The size of the layers don't seem to matter all that much although it looks like there is more interesting behavior with sizes of 1000.  I don't know why that accuracy would drop so much.

![](https://github.com/alexanderlee08/data-science-unit-4/blob/master/download-12.png)

I choose to investigate 3 layers of 500.  I try a variety of different activation and solver methods and then select the best one.

```python 
model_x = list()
cross_x = list()

solver = ['lbfgs', 'sgd', 'adam']
activation = ['identity', 'logistic', 'tanh', 'relu']

for i in range(len(solver)):
    for j in range(len(activation)):        
        mlp = MLPClassifier(hidden_layer_sizes=(500,500,500), solver = solver[i], activation = activation[j])
        model_x.append(mlp)

        score = cross_val_score(mlp, t_X, t_Y, cv=5)
        cross_x.append(score)
        print(solver[i] + " " + activation[j] + " " + str(score))

#results
lbfgs identity [0.52117918 0.52117918 0.52117918 0.52118168 0.52121248]
lbfgs logistic [0.53618479 0.53139954 0.50912743 0.51952733 0.52180336]
lbfgs tanh [0.55633012 0.53411709 0.50180186 0.49388479 0.52274876]
lbfgs relu [0.51462161 0.52117918 0.51249483 0.52118168 0.52393051]
sgd identity [0.11295563 0.11295563 0.11295563 0.11296898 0.11297566]
sgd logistic [0.52117918 0.52117918 0.51556685 0.5214771  0.51240841]
sgd tanh [0.52117918 0.52117918 0.5211201  0.52118168 0.52127157]
sgd relu [0.52117918 0.52117918 0.52117918 0.11296898 0.52121248]
adam identity [0.57541206 0.59597093 0.51367638 0.58469719 0.44055779]
adam logistic [0.58226502 0.64819519 0.50788681 0.59036928 0.47010163]
adam tanh [0.56613694 0.51887517 0.55928398 0.56892171 0.47530135]
adam relu [0.61593903 0.66083771 0.52661428 0.54387001 0.47128338]
```

It appears that adam with relu performs the best.

![](https://github.com/alexanderlee08/data-science-unit-4/blob/master/download-11.png)

The mean for that is 0.563708866, which is an improvement from the baseline.
