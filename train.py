from pathlib import Path

import joblib
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression


def main() -> None:
    X, y = make_classification(
        n_samples=200,
        n_features=4,
        random_state=42,
    )
    model = LogisticRegression()
    model.fit(X, y)

    model_dir = Path("model")
    model_dir.mkdir(exist_ok=True)
    joblib.dump(model, model_dir / "model.joblib")


if __name__ == "__main__":
    main()