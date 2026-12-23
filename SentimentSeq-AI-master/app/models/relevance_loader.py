
from pathlib import Path
import joblib

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RELEVANCE_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "relevance"
    / "relevance_classifier.joblib"
)

relevance_model = None


def load_relevance_model():
    global relevance_model

    if not RELEVANCE_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Relevance model not found: {RELEVANCE_MODEL_PATH}"
        )

    print("Loading relevance classifier...")

    relevance_model = joblib.load(RELEVANCE_MODEL_PATH)

    print("Relevance classifier loaded successfully!")


def get_relevance_model():
    return relevance_model
