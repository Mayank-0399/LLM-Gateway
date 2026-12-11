"""Load the TF-IDF/logistic router trained by `python -m eval.train_router`."""

from pathlib import Path


class LearnedRouter:
    def __init__(self, model_path: str):
        try:
            import joblib
        except ImportError as error:
            raise RuntimeError("Install learned-router dependencies with `uv sync --extra router`. ") from error
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"Learned router model not found: {path}; run eval.train_router first")
        self.model = joblib.load(path)

    def cheap_probability(self, prompt: str) -> float:
        probabilities = self.model.predict_proba([prompt])[0]
        classes = list(self.model.classes_)
        try:
            index = classes.index(1)
        except ValueError:
            return 0.0
        return float(probabilities[index])
