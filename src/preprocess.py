"""
Text preprocessing utilities.
"""

import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

stemmer = PorterStemmer()
stop_words = set(stopwords.words("english"))


def preprocess_text(text):
    """
    Clean and preprocess text.
    """

    text = re.sub(r"<.*?>", " ", str(text))

    text = text.lower()

    text = re.sub(r"[^a-zA-Z ]", " ", text)

    tokens = text.split()

    tokens = [w for w in tokens if w not in stop_words]

    tokens = [stemmer.stem(w) for w in tokens]

    return " ".join(tokens)