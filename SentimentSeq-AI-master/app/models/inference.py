"""NumPy inference for the trained Simple RNN and LSTM (no TensorFlow needed)."""
import numpy as np


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class SequenceModel:
    input_shape = (None, 500)
    output_shape = (None, 1)

    def __init__(self, path):
        with np.load(path) as data:
            self.w = [data[f"arr_{i}"] for i in range(len(data.files))]
        self.embedding, self.kernel, self.recurrent, self.bias, self.out, self.out_bias = self.w
        self.is_lstm = self.kernel.shape[1] == 4 * self.recurrent.shape[0]

    def predict(self, batch, verbose=0):
        results = []
        for row in batch:
            h = np.zeros(self.recurrent.shape[0], dtype=np.float32)
            c = h.copy()
            # Token 0 is padding, which the trained model masks out.
            for x in self.embedding[row[row != 0]]:
                z = x @ self.kernel + h @ self.recurrent + self.bias
                if self.is_lstm:
                    i, f, g, o = np.split(z, 4)
                    c = _sigmoid(f) * c + _sigmoid(i) * np.tanh(g)
                    h = _sigmoid(o) * np.tanh(c)
                else:
                    h = np.tanh(z)
            results.append(_sigmoid(h @ self.out + self.out_bias))
        return np.array(results)
