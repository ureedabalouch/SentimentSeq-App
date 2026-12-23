
from app.models.model_loader import (
    load_models,
    get_rnn_model,
    get_lstm_model,
)

print("\nStarting model loading test...\n")

# Load both trained models
load_models()

# Retrieve the loaded models
rnn = get_rnn_model()
lstm = get_lstm_model()

# Verify that both models loaded
assert rnn is not None, "RNN model was not loaded"
assert lstm is not None, "LSTM model was not loaded"

print("\nRNN model loaded successfully!")
print("RNN input shape:", rnn.input_shape)
print("RNN output shape:", rnn.output_shape)

print("\nLSTM model loaded successfully!")
print("LSTM input shape:", lstm.input_shape)
print("LSTM output shape:", lstm.output_shape)

print("\nBoth model loading tests passed!")
