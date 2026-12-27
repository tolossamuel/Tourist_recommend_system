"""Scores the recommender against the first version of this project, on eval/queries.csv.

Each question lists every place that is a good answer. The approach was chosen on the `dev` questions only; `test` was
kept for the final score. Run it with `python evaluate.py`.
"""

import csv
import re
import warnings
from pathlib import Path

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.model_selection import GridSearchCV
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

from places import load_descriptions
from recommender import Recommender

QUERIES = Path(__file__).with_name("eval") / "queries.csv"


def load_queries(split):
    with open(QUERIES, encoding="utf-8", newline="") as file:
        return [(row["query"], set(row["relevant"].split("|")))
                for row in csv.DictReader(file) if row["split"] == split]


def first_version(descriptions):
    """The original model: naive Bayes over single descriptions, each labelled with one place."""
    pairs = [(text, place) for place, texts in descriptions.items() for text in texts]
    texts, labels = zip(*pairs)
    search = GridSearchCV(make_pipeline(TfidfVectorizer(), MultinomialNB()), {
        "tfidfvectorizer__ngram_range": [(1, 1), (1, 2)],
        "multinomialnb__alpha": [0.1, 0.5, 1.0, 2.0],
    }, cv=5).fit(texts, labels)

    def rank(query):
        words = [word for word in re.findall(r"\w+|[^\w\s]", query) if word.lower() not in ENGLISH_STOP_WORDS]
        scores = search.predict_proba([" ".join(words)])[0]
        return [place for _, place in sorted(zip(-scores, search.classes_))]
    return rank


def score(rank, queries):
    """hit@k: a good answer is in the first k. recall@5: the share of the good answers in the first five."""
    first = top3 = recall = 0
    for query, relevant in queries:
        ranked = rank(query)
        first += ranked[:1] != [] and ranked[0] in relevant
        top3 += bool(relevant & set(ranked[:3]))
        recall += len(relevant & set(ranked[:5])) / min(5, len(relevant))
    count = len(queries)
    return {"hit@1": first / count, "hit@3": top3 / count, "recall@5": recall / count}


def main():
    warnings.filterwarnings("ignore")
    descriptions = load_descriptions()
    recommender = Recommender(descriptions)
    systems = {
        "first version": first_version(descriptions),
        "this version": lambda query: [place for place, _ in recommender.rank(query)],
    }
    for split in ("dev", "test"):
        queries = load_queries(split)
        print(f"{split}, {len(queries)} questions")
        for name, rank in systems.items():
            print(f"  {name:14}", "  ".join(f"{key} {value:.0%}" for key, value in score(rank, queries).items()))


if __name__ == "__main__":
    main()
