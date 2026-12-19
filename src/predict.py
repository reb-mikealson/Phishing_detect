from functools import lru_cache
from pathlib import Path
import joblib
import pandas as pd

from src.features import FEATURE_COLUMNS, extract_features_df

MODEL_PATH = Path("models/phishing_model.joblib")


@lru_cache(maxsize=1)
def load_artifact(model_path: Path = MODEL_PATH) -> dict:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {model_path}. Run `python -m src.train` first."
        )
    return joblib.load(model_path)


def _risk_level(prob: float) -> str:
    if prob >= 0.75:
        return "High"
    if prob >= 0.40:
        return "Medium"
    return "Low"


def predict_url(url: str, threshold: float = 0.5) -> dict:
    cleaned_url = str(url).strip()
    if not cleaned_url:
        raise ValueError("URL must not be empty.")

    artifact = load_artifact()
    model = artifact["model"]
    columns = artifact.get("feature_columns", FEATURE_COLUMNS)

    features_df = extract_features_df([cleaned_url])[columns]
    prob = float(model.predict_proba(features_df)[0, 1])
    is_phishing = prob >= threshold

    return {
        "url": cleaned_url,
        "is_phishing": is_phishing,
        "phishing_probability": round(prob, 4),
        "risk_level": _risk_level(prob),
    }


def predict_batch(urls: list[str], threshold: float = 0.5) -> list[dict]:
    return [predict_url(u, threshold=threshold) for u in urls]