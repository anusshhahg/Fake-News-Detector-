"""
utils.py
--------
Shared text-preprocessing and sentiment-analysis helpers built on NLTK.
Used by both train_model.py (offline training) and app.py (live inference).
"""

import re
import string
import nltk

REQUIRED_NLTK_DATA = [
    ("corpora/stopwords", "stopwords"),
    ("tokenizers/punkt", "punkt"),
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("corpora/wordnet", "wordnet"),
    ("sentiment/vader_lexicon", "vader_lexicon"),
]


def ensure_nltk_data():
    """Download required NLTK corpora/models if they aren't already present."""
    for path, package in REQUIRED_NLTK_DATA:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(package, quiet=True)


ensure_nltk_data()

from nltk.corpus import stopwords  # noqa: E402
from nltk.tokenize import word_tokenize  # noqa: E402
from nltk.stem import WordNetLemmatizer  # noqa: E402
from nltk.sentiment import SentimentIntensityAnalyzer  # noqa: E402

STOPWORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()
SIA = SentimentIntensityAnalyzer()

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
NON_ALPHA_PATTERN = re.compile(r"[^a-zA-Z\s]")


def clean_text(text: str) -> str:
    """Lowercase, strip URLs/punctuation/numbers, tokenize, remove stopwords,
    and lemmatize. Returns a cleaned, space-joined string ready for
    vectorization (e.g. TF-IDF)."""
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = URL_PATTERN.sub(" ", text)
    text = NON_ALPHA_PATTERN.sub(" ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))

    tokens = word_tokenize(text)
    tokens = [
        LEMMATIZER.lemmatize(tok)
        for tok in tokens
        if tok not in STOPWORDS and len(tok) > 2
    ]
    return " ".join(tokens)


def get_sentiment(text: str) -> dict:
    """Return VADER sentiment scores (neg, neu, pos, compound) for raw text.
    Sentiment is computed on the ORIGINAL text (not the cleaned/stopword-
    removed version) since punctuation and stopwords carry sentiment cues."""
    if not isinstance(text, str) or not text.strip():
        return {"neg": 0.0, "neu": 0.0, "pos": 0.0, "compound": 0.0}
    return SIA.polarity_scores(text)


def sentiment_label(compound_score: float) -> str:
    """Map a VADER compound score to a human-readable label."""
    if compound_score >= 0.05:
        return "Positive"
    elif compound_score <= -0.05:
        return "Negative"
    return "Neutral"
