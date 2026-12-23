
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

VOCABULARY_SIZE = 10_000
MAX_SEQUENCE_LENGTH = 500
START_TOKEN = 1
OOV_TOKEN = 2
INDEX_FROM = 3

_FILTERS = '!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n'
_TRANSLATION_TABLE = str.maketrans(_FILTERS, " " * len(_FILTERS))


@lru_cache(maxsize=1)
def _load_word_index() -> dict[str, int]:
    vocabulary_path = Path(__file__).with_name("word_index.json")

    with vocabulary_path.open("r", encoding="utf-8") as file:
        word_index = json.load(file)

    if not isinstance(word_index, dict):
        raise ValueError("The vocabulary JSON must contain a dictionary.")

    return word_index


def preprocess_review(review: str) -> np.ndarray:
    """Convert one raw review to a pre-padded (1, 500) IMDb token array."""

    if not isinstance(review, str):
        raise TypeError("review must be a string")

    word_index = _load_word_index()
    tokens = review.lower().translate(_TRANSLATION_TABLE).split(" ")

    sequence = [START_TOKEN]

    for token in tokens:
        if not token:
            continue

        index = word_index.get(token)

        if index is None:
            sequence.append(OOV_TOKEN)
            continue

        index += INDEX_FROM
        sequence.append(
            index if index < VOCABULARY_SIZE else OOV_TOKEN
        )

    sequence = sequence[-MAX_SEQUENCE_LENGTH:]

    result = np.zeros(
        (1, MAX_SEQUENCE_LENGTH),
        dtype=np.int32
    )

    result[0, -len(sequence):] = sequence

    return result
