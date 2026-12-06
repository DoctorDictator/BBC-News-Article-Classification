"""Reusable text preprocessing for the BBC news project."""
import string


def text_process(mess, stop_words):
    """Remove punctuation, lowercase, and return non-stopword tokens."""
    nopunc = ''.join(char for char in mess if char not in string.punctuation)
    return [word for word in nopunc.lower().split() if word not in stop_words]
