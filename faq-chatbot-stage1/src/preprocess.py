import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

_RESOURCES_READY = False
_LEMMATIZER = None
_EFFECTIVE_STOPWORDS = None

# Keep key domain/negation words while filtering generic question words ("what", "is", "does", etc.)
# that can otherwise inflate similarity on unrelated out-of-scope queries.
_KEEP_WORDS = {
    "not", "no", "nor", "after", "before", "without", "refund", "return", "cancel", "order"
}


def ensure_nltk_resources() -> None:
    """Ensure required NLTK corpora and tokenizers are available locally."""
    global _RESOURCES_READY, _LEMMATIZER, _EFFECTIVE_STOPWORDS
    if _RESOURCES_READY and _LEMMATIZER is not None and _EFFECTIVE_STOPWORDS is not None:
        return

    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]
    for resource_path, package_name in resources:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(package_name, quiet=True)

    _LEMMATIZER = WordNetLemmatizer()
    base_stopwords = set(stopwords.words("english"))
    _EFFECTIVE_STOPWORDS = base_stopwords - _KEEP_WORDS
    _RESOURCES_READY = True


def preprocess_text(text: str) -> str:
    """Lowercase, remove punctuation/symbols, tokenize, filter stopwords, and lemmatize."""
    if not text or not isinstance(text, str):
        return ""

    ensure_nltk_resources()

    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return ""

    tokens = word_tokenize(cleaned)
    filtered = [
        _LEMMATIZER.lemmatize(tok)
        for tok in tokens
        if tok not in _EFFECTIVE_STOPWORDS and len(tok) > 1
    ]

    if not filtered:
        filtered = [tok for tok in tokens if len(tok) > 1] or tokens

    return " ".join(filtered)
