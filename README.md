# Ethiopian destination recommender

Describe a trip in a sentence and get places in Ethiopia, best first.

```bash
pip install -r requirements.txt
uvicorn app:app
```

```bash
curl "http://localhost:8000/predict?query=i%20like%20swimming%20and%20fishing"
```

The answer is a list of up to ten `[name, [latitude, longitude]]` pairs. A place whose position is unknown has an empty list, and a query that matches nothing gives `[]`.

## How it works

The first version was a naive Bayes classifier that learned one label for each short description. The data does not fit that: "Exploring local art galleries" describes both Bahir Dar and Hawassa, and birds can be watched in many places.

This version searches instead. All the descriptions of a place form one document, and the query is compared with each by TF-IDF over pieces of words, 3 to 5 letters long. The pieces match "fishing" with "fish" and forgive typos.

## Results

`eval/queries.csv` holds 48 questions a traveller might ask, each with every place that answers it well. The approach was chosen on the 24 `dev` questions. The 24 `test` questions were kept for the final score.

| Test questions | First version | This version |
| --- | --- | --- |
| A good answer comes first (hit@1) | 62% | 83% |
| A good answer is in the first three (hit@3) | 83% | 96% |
| Good answers found in the first five (recall@5) | 78% | 86% |

`python evaluate.py` prints these numbers.

A hybrid with MiniLM sentence embeddings scored 96% hit@1 on `dev`, against 92% for this version. That is one question, which did not justify a model download of over 80 MB.

## Limits

1. The test set is small: one question moves a score by 4 points.
2. The questions and their answers were written for this project, not collected from travellers. They need a check by someone who knows the places, and real travellers' questions would be better.
3. It matches words, not meaning. "Capital city" ranks Addis Ababa sixth, since no description of it says "capital".
4. The descriptions are short and uneven, about 470 for 22 places.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```
