# Arabic Sentiment Analysis on Hotel Reviews

Classifies Arabic hotel reviews as positive or negative.

## Data
[HARD (Hotel Arabic-Reviews Dataset), balanced subset](https://github.com/elnagara/HARD-Arabic-Dataset) by Elnagar et al.
Ratings 1-2 are negative and 4-5 are positive.

## Method
1. Text cleaning: remove diacritics and non-Arabic characters, normalize letters.
2. Features: TF-IDF with unigrams and bigrams.
3. Model: Logistic Regression, 80/20 stratified split.

## Results
| Metric | Test score |
| --- | --- |
| Accuracy | 0.939 |
| Macro F1 | 0.939 |

## Run
```
pip install -r requirements.txt
python train.py
```

## Limitations and next steps
- Trained on hotel reviews only, so it may not work well on other domains.
- Next: error analysis and comparison with AraBERT.
