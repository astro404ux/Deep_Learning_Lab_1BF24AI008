"""A batched vanilla RNN with manual BPTT and Adam."""
import numpy as np


class RNN:
    def __init__(self, inputs=13, hidden=32, classes=10, seed=42, dtype=np.float32):
        rng = np.random.default_rng(seed)
        recurrent, _ = np.linalg.qr(rng.normal(size=(hidden, hidden)))
        self.params = {
            "Wxh": rng.normal(0, inputs ** -0.5, (inputs, hidden)).astype(dtype),
            "Whh": recurrent.astype(dtype),
            "Why": rng.normal(0, hidden ** -0.5, (hidden, classes)).astype(dtype),
            "bh": np.zeros(hidden, dtype=dtype),
            "by": np.zeros(classes, dtype=dtype),
        }

    def forward(self, x, lengths):
        # Time-major storage allows a contiguous batch at each time step.
        p = self.params
        steps = int(lengths.max())
        frames = np.ascontiguousarray(x[:, :steps].transpose(1, 0, 2))
        active = np.arange(steps)[:, None, None] < lengths[None, :, None]
        states = np.zeros((steps + 1, len(x), len(p["bh"])), dtype=p["bh"].dtype)
        projected = frames @ p["Wxh"] + p["bh"]
        for t in range(steps):
            candidate = np.tanh(projected[t] + states[t] @ p["Whh"])
            states[t + 1] = np.where(active[t], candidate, states[t])
        logits = states[-1] @ p["Why"] + p["by"]
        shifted = logits - logits.max(axis=1, keepdims=True)
        log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        return log_probs, (frames, active, states)

    def loss(self, x, lengths, labels, backward=False):
        log_probs, (frames, active, states) = self.forward(x, lengths)
        rows = np.arange(len(labels))
        loss = float(-log_probs[rows, labels].mean())
        prediction = log_probs.argmax(axis=1)
        if not backward:
            return loss, prediction

        p = self.params
        gradients = {name: np.zeros_like(value) for name, value in p.items()}
        # Softmax plus mean cross-entropy gives (probabilities - one_hot) / B.
        dz = np.exp(log_probs)
        dz[rows, labels] -= 1
        dz /= len(labels)
        gradients["Why"] = states[-1].T @ dz
        gradients["by"] = dz.sum(axis=0)
        dh = dz @ p["Why"].T

        for t in range(len(frames) - 1, -1, -1):
            # Active steps take the tanh path. Padded steps take the identity path.
            da = dh * active[t] * (1 - states[t + 1] ** 2)
            gradients["Wxh"] += frames[t].T @ da
            gradients["Whh"] += states[t].T @ da
            gradients["bh"] += da.sum(axis=0)
            dh = da @ p["Whh"].T + dh * ~active[t]
        return loss, prediction, gradients


class Adam:
    def __init__(self, params, rate=0.001, clip=5.0):
        self.params = params
        self.rate = rate
        self.clip = clip
        self.first = {key: np.zeros_like(value) for key, value in params.items()}
        self.second = {key: np.zeros_like(value) for key, value in params.items()}
        self.step = 0

    def update(self, gradients):
        norm = np.sqrt(sum(float(np.sum(grad ** 2, dtype=np.float64))
                           for grad in gradients.values()))
        scale = min(1.0, self.clip / max(norm, 1e-12))
        self.step += 1
        for key, parameter in self.params.items():
            grad = gradients[key] * scale
            self.first[key] = 0.9 * self.first[key] + 0.1 * grad
            self.second[key] = 0.999 * self.second[key] + 0.001 * grad ** 2
            first = self.first[key] / (1 - 0.9 ** self.step)
            second = self.second[key] / (1 - 0.999 ** self.step)
            parameter -= self.rate * first / (np.sqrt(second) + 1e-8)
