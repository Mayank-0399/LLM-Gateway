"""Optional local cross-encoder guard for borderline semantic-cache matches."""


class SemanticVerifier:
    def __init__(self, model_name: str):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as error:
            raise RuntimeError("Install semantic dependencies with `uv sync --extra semantic`. ") from error
        self.model = CrossEncoder(model_name)

    def score(self, query: str, cached_query: str) -> float:
        raw = float(self.model.predict([(query, cached_query)])[0])
        # STS-B models commonly return scores on a 0..5 scale; handle bounded 0..1 models too.
        return max(0.0, min(1.0, raw if raw <= 1 else raw / 5))
