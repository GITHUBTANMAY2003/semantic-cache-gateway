"""Grey-zone verifier. A cross-encoder reads both questions together, so it catches small but
important differences (password vs username) that separate embeddings blur. It is slower and
can't be precomputed, so it runs on one pair only, and only in the grey zone."""

from sentence_transformers import CrossEncoder


class Verifier:
    def __init__(self, model_name: str):
        self._model = CrossEncoder(model_name, device="cpu")

    def score(self, a: str, b: str) -> float:
        """Probability that a and b ask the same thing. This model already outputs [0, 1]
        (sentence-transformers applies the sigmoid for single-score models); checked by hand:
        0.994 for a paraphrase, 0.035 for password vs username."""
        return float(self._model.predict([(a, b)])[0])
