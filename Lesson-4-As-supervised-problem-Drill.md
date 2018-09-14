Following the two challenges, the exercise has given us a baseline of comparison.

With random forest:
Training set score: 0.990822320117
Test set score: 0.910792951542

With logistic regression:
Training set score: 0.963656387665
Test set score: 0.935572687225

and with gradient boosting:
Training set score: 0.919970631424
Test set score: 0.907488986784

When tried on Emma:
Test set score: 0.6976137211036539
col_0	Austen	Carroll
row_0		
Austen	1564	105
Carroll	706	307

The first feature I added was to count the number of prepositions.

The result is:

with logistic regression:
Training set score: 0.9570532915360501
Test set score: 0.9191729323308271

with random forest:
Training set score: 0.9855799373040752
Test set score: 0.875

So it seems like we have a drop over all.  When I tried this with emma as well, I got
Test set score: 0.697986577181208

col_0	Austen	Carroll
row_0		
Austen	1564	105
Carroll	705	308

I am assuming that the word choices are pretty divergent between authors. I thought about removing the names but that isn't part of the exercise.

So in continuing, I also added a feature that counts the number of words in each sentence.  Here is the code for the new feature creation:

```python
def bow_features3(sentences, common_words):
    
    # Scaffold the data frame and initialize counts to zero.
    df = pd.DataFrame(columns=common_words)
    df['text_sentence'] = sentences[0]
    df['text_source'] = sentences[1]
    df.loc[:, common_words] = 0
    
    # Process each row, counting the occurrence of words in each sentence.
    for i, sentence in enumerate(df['text_sentence']):
        
        # Convert the sentence to lemmas, then filter out punctuation,
        # stop words, and uncommon words.
        words = [token.lemma_
                 for token in sentence
                 if (
                     not token.is_punct
                     and not token.is_stop
                     and token.lemma_ in common_words
                 )]
        
        # Populate the row with word counts.
        for word in words:
            df.loc[i, word] += 1
            
        for token in sentence:
            if token.dep_ == 'prep':
                df.loc[i, 'prepos'] += 1
        
        # This counter is just to make sure the kernel didn't hang.
        if i % 500 == 0:
            print("Processing row {}".format(i))
            
        df.loc[i, 'sent_length'] = len(sentence)
            
    return df
```

With these I got:

with Random forest:
Training set score: 0.984012539184953
Test set score: 0.881109022556391

(better than the prepositions only but worse than the original)

with logistic regression:
Training set score: 0.9586206896551724
Test set score: 0.918703007518797

(about the same with the prepositions only but also worse than the original)

with gradient boosting:
Training set score: 0.8862068965517241
Test set score: 0.8707706766917294

(worse over all)

with Emma:
Test set score: 0.6994780014914244

col_0	Austen	Carroll
row_0		
Austen	1564	105
Carroll	701	312

So it looks like the model is performing about the same with many errors predicting carroll where its actually austen.  When Austen is clearly Austen, the algorithms get that right.  There are situations however, where Carroll looks like Austen.  Given that Carroll's writing is kind of strange, that may be due to the models inability to properly model Carroll... that it thinks Austen is the norm.

When I look at the set of words that overlap, we have 827 words.  I thought that perhaps adding features like preposition count or the length of sentences would provide even more overlap -- that might confuse the model.  If anything when looking at features we want to provide greater separation of type.

Additionally, if Austen is the norm, and as the exercise says, Emma is much longer, might Persuasion be too long?  In fact it is, 1669 vs 3649.  Persuasion is over twice the size of Carroll.  Might this be a load imbalancing problem?  A hypothesis: When Emma and Carroll are both the same size, then a score in the 60% shows how poorly Carroll was being modeled.  Carroll was about 105/312 correct, which is about 60% accurately.  (This would suggest that Austen is somehow = to Austen)

If this is true then running a non-victorian author who might have the same amount of lines as Carroll should yield also, about a 60% accuracy.

When I tried it with shakespeare, this borne out, with 

Test set score: 0.6614466815809098
col_0	Shakes	Carroll
row_0		
Shakes	1462	207
Carroll	701	312

with Carroll being so elusive. So I wonder if I balance the load between Austen and Carroll.  When I do so, limiting the number of sentences we can get from Persuasion, we get a very high, comporable to the first logistic regression.  This is mysterious.  What features do Austen and Carroll have that make them so predictable from each other?  And Carroll not predictable when compared to other books?

Training set score: 0.968031968031968
Test set score: 0.9034431137724551

col_0	Austen	Carroll
text_source		
Austen	597	50
Carroll	79	610

Emma has the same author, so it couldn't be the number of lines, due to the fact that we just tried limiting the number of lines above.  I am baffled.