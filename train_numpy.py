"""Train the class network (Classes 7-8 Colab notebook) in plain NumPy and export it for the web page.

The notebook builds, in Keras:
    Dense(64, relu, input 784) -> Dense(10, softmax)
    loss categorical_crossentropy, Adam() defaults, batch_size 128, epochs 20, validation_split 0.1
This script repeats exactly that recipe without TensorFlow:
    - same data (mnist.npz, the file keras.datasets.mnist.load_data() downloads)
    - same preprocessing (flatten to 784, divide by 255, one-hot labels)
    - Keras defaults: Glorot-uniform weights, zero biases, Adam lr 0.001 / 0.9 / 0.999 / eps 1e-7,
      validation = the LAST 10 % of the training set, training part shuffled every epoch

Outputs (in model/):
    weights.f32.gz   W1 (784x64), b1 (64), W2 (64x10), b2 (10) as little-endian float32, gzipped
    digits.u8.gz     1,000 test digits (100 per class), 784 uint8 pixels each, gzipped
    meta.json        accuracy, training history, digit labels, the 1,000-digit check value

Usage:  python train_numpy.py   (needs only numpy; about a minute on a laptop)
"""
import gzip
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "mnist.npz"
OUT = HERE / "model"
SEED = 42


def load():
    with np.load(DATA, allow_pickle=False) as f:
        return f["x_train"], f["y_train"], f["x_test"], f["y_test"]


def glorot(rng, fan_in, fan_out):
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-limit, limit, size=(fan_in, fan_out)).astype(np.float32)


def forward(params, x):
    W1, b1, W2, b2 = params
    h = np.maximum(0.0, x @ W1 + b1)
    z = h @ W2 + b2
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return h, e / e.sum(axis=1, keepdims=True)


def evaluate(params, x, y):
    _, p = forward(params, x)
    loss = float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-7, 1.0))))
    acc = float(np.mean(p.argmax(axis=1) == y))
    return loss, acc


def main():
    x_train, y_train, x_test, y_test = load()
    X = x_train.reshape(-1, 784).astype(np.float32) / 255.0
    Xt = x_test.reshape(-1, 784).astype(np.float32) / 255.0

    # validation_split=0.1: Keras takes the last 10 % before any shuffling
    n_val = int(len(X) * 0.1)
    X_tr, y_tr = X[:-n_val], y_train[:-n_val]
    X_val, y_val = X[-n_val:], y_train[-n_val:]
    onehot = np.eye(10, dtype=np.float32)

    rng = np.random.default_rng(SEED)
    params = [glorot(rng, 784, 64), np.zeros(64, np.float32), glorot(rng, 64, 10), np.zeros(10, np.float32)]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    lr, b1, b2, eps = 0.001, 0.9, 0.999, 1e-7
    t = 0
    batch, epochs = 128, 20
    history = {"accuracy": [], "loss": [], "val_accuracy": [], "val_loss": []}

    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(X_tr))
        seen_loss, seen_correct = 0.0, 0
        for start in range(0, len(order), batch):  # 422 updates per epoch, as the notebook says
            idx = order[start:start + batch]
            xb, yb = X_tr[idx], y_tr[idx]
            W1, _, W2, _ = params
            h, p = forward(params, xb)
            seen_loss += float(-np.sum(np.log(np.clip(p[np.arange(len(yb)), yb], 1e-7, 1.0))))
            seen_correct += int(np.sum(p.argmax(axis=1) == yb))
            dz = (p - onehot[yb]) / len(yb)          # softmax + cross-entropy
            dW2, db2 = h.T @ dz, dz.sum(axis=0)
            dh = (dz @ W2.T) * (h > 0)               # ReLU
            dW1, db1 = xb.T @ dh, dh.sum(axis=0)
            t += 1
            lr_t = lr * np.sqrt(1 - b2 ** t) / (1 - b1 ** t)
            for i, g in enumerate((dW1, db1, dW2, db2)):
                m[i] = b1 * m[i] + (1 - b1) * g
                v[i] = b2 * v[i] + (1 - b2) * g * g
                params[i] = (params[i] - lr_t * m[i] / (np.sqrt(v[i]) + eps)).astype(np.float32)
        val_loss, val_acc = evaluate(params, X_val, y_val)
        history["loss"].append(round(seen_loss / len(X_tr), 4))
        history["accuracy"].append(round(seen_correct / len(X_tr), 4))
        history["val_loss"].append(round(val_loss, 4))
        history["val_accuracy"].append(round(val_acc, 4))
        print(f"epoch {epoch:2d}  acc {history['accuracy'][-1]:.4f}  val_acc {val_acc:.4f}  val_loss {val_loss:.4f}")

    test_loss, test_acc = evaluate(params, Xt, y_test)
    print(f"Test Accuracy: {test_acc * 100:.2f}%  (loss {test_loss:.4f})")

    # 1,000 test digits for the page: the first 100 of each class
    pick = np.concatenate([np.flatnonzero(y_test == d)[:100] for d in range(10)])
    pick.sort()
    sub_loss, sub_acc = evaluate(params, Xt[pick], y_test[pick])

    OUT.mkdir(exist_ok=True)
    blob = b"".join(np.ascontiguousarray(p, dtype="<f4").tobytes() for p in params)
    (OUT / "weights.f32.gz").write_bytes(gzip.compress(blob, 9))
    (OUT / "digits.u8.gz").write_bytes(gzip.compress(x_test[pick].astype(np.uint8).tobytes(), 9))
    _, p0 = forward(params, Xt[:1])
    meta = {
        "architecture": "784 -> Dense(64, relu) -> Dense(10, softmax)",
        "trained_with": "NumPy replica of the class notebook (Adam 0.001, batch 128, 20 epochs, validation_split 0.1)",
        "seed": SEED,
        "test_accuracy": round(test_acc, 4),
        "test_loss": round(test_loss, 4),
        "history": history,
        "digits_index": pick.tolist(),
        "digits_labels": y_test[pick].tolist(),
        "digits_accuracy": round(sub_acc, 4),
        "first_test_digit_probs": [round(float(q), 6) for q in p0[0]],
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"1,000-digit subset accuracy: {sub_acc * 100:.1f}%")
    print("wrote", *(f.name for f in sorted(OUT.iterdir())))


if __name__ == "__main__":
    main()
