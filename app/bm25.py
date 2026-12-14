"""Okapi BM25 keyword ranking used alongside dense vectors in hybrid retrieval."""

import math
import re
from collections import Counter
from typing import List


def tokenize(text: str) -> List[str]:
    """Lowercase alphanumeric tokens, keeping repeats so term frequency is preserved."""
    return re.findall(r"[a-zA-Z0-9_]+", text.lower())


class BM25Index:
    """In-memory Okapi BM25 index over a fixed list of documents."""

    def __init__(self, documents: List[str], k1: float = 1.5, b: float = 0.75) -> None:
        """Index the documents; k1 controls term-frequency saturation, b the length normalization."""
        self.k1 = k1
        self.b = b
        self.term_freqs = [Counter(tokenize(doc)) for doc in documents]
        self.doc_lens = [sum(tf.values()) for tf in self.term_freqs]
        self.avg_len = (sum(self.doc_lens) / len(documents)) if documents else 0.0

        doc_freq: Counter[str] = Counter()
        for tf in self.term_freqs:
            doc_freq.update(tf.keys())
        n = len(documents)
        self.idf = {
            term: math.log(1 + (n - df + 0.5) / (df + 0.5)) for term, df in doc_freq.items()
        }

    def score(self, query: str) -> List[float]:
        """BM25 score of the query against every indexed document, in index order."""
        terms = set(tokenize(query))
        scores = [0.0] * len(self.term_freqs)
        for i, tf in enumerate(self.term_freqs):
            norm = 1 - self.b + self.b * (self.doc_lens[i] / self.avg_len if self.avg_len else 0)
            for term in terms:
                freq = tf.get(term)
                if not freq:
                    continue
                scores[i] += self.idf[term] * (freq * (self.k1 + 1)) / (freq + self.k1 * norm)
        return scores
