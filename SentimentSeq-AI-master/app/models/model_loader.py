
from pathlib import Path

from app.models.inference import SequenceModel


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Trained model paths
RNN_MODEL_PATH = PROJECT_ROOT / "models" / "rnn" / "rnn_best.npz"
LSTM_MODEL_PATH = PROJECT_ROOT / "models" / "lstm" / "lstm_best.npz"


# Model references
rnn_model = None
lstm_model = None


def load_models():
    """
    Load the trained RNN and LSTM models into memory.
    """

    global rnn_model, lstm_model

    if not RNN_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"RNN model not found: {RNN_MODEL_PATH}"
        )

    if not LSTM_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"LSTM model not found: {LSTM_MODEL_PATH}"
        )

    print("Loading RNN model...")
    rnn_model = SequenceModel(RNN_MODEL_PATH)

    print("Loading LSTM model...")
    lstm_model = SequenceModel(LSTM_MODEL_PATH)

    print("Both models loaded successfully!")


def get_rnn_model():
    return rnn_model


def get_lstm_model():
    return lstm_model
