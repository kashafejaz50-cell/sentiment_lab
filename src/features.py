"""
Feature extraction utilities.
"""

from sklearn.feature_extraction.text import (
    CountVectorizer,
    TfidfVectorizer,
)


def get_bow(max_features=5000):
    """
    Bag of Words vectorizer.
    """
    return CountVectorizer(max_features=max_features)


def get_tfidf(max_features=5000):
    """
    TF-IDF vectorizer.
    """
    return TfidfVectorizer(
        max_features=max_features,
        sublinear_tf=True
    )