"""Ranks places for a traveller's sentence.

Many places can be right for one wish: birds can be watched in ten of them. So this is a search over places, not a
classifier that must pick one label. All the descriptions of a place form one document, and a query is compared with
each document by TF-IDF over pieces of words, 3 to 5 letters long. The pieces let "fishing" meet "fish" and forgive
typos such as "temrature", which the data also holds.
"""

from sklearn.feature_extraction.text import TfidfVectorizer


class Recommender:
    def __init__(self, descriptions):
        self.places = list(descriptions)
        documents = [f"{place.replace('-', ' ')}. {'. '.join(texts)}" for place, texts in descriptions.items()]
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(documents)

    def rank(self, query, limit=10):
        """Returns up to `limit` (place, score) pairs, best first. A place that shares nothing is left out."""
        scores = (self.matrix @ self.vectorizer.transform([query]).T).toarray().ravel()
        ranked = sorted(zip(self.places, scores.tolist()), key=lambda pair: -pair[1])
        return [pair for pair in ranked[:limit] if pair[1] > 0]
