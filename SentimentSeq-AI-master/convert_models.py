"""Run once after retraining (needs TensorFlow): .keras -> .npz"""
import numpy as np
from tensorflow.keras.models import load_model

for name in ("rnn", "lstm"):
    model = load_model(f"models/{name}/{name}_best.keras", compile=False)
    np.savez(f"models/{name}/{name}_best.npz", *model.get_weights())
