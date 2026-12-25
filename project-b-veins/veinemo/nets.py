"""Small networks for a pulse wave and for a hand video, and one training loop for all of them."""
import numpy as np
import torch
from torch import nn


def block(a, b, kernel, stride):
    return nn.Sequential(nn.Conv1d(a, b, kernel, stride, kernel // 2, bias=False), nn.BatchNorm1d(b), nn.ReLU())


class PulseCNN(nn.Module):
    """1-D convolutions over the wave, averaged over time."""

    def __init__(self, classes, channels=2):
        super().__init__()
        self.body = nn.Sequential(block(channels, 16, 9, 2), block(16, 32, 9, 2), block(32, 32, 9, 2), block(32, 48, 9, 2))
        self.head = nn.Sequential(nn.Dropout(0.4), nn.Linear(96, classes))

    def forward(self, x):
        h = self.body(x)
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], 1))


class PulseCNNGRU(nn.Module):
    """The same kind of convolutions, then a recurrent layer that keeps the order in time."""

    def __init__(self, classes, channels=2):
        super().__init__()
        self.body = nn.Sequential(block(channels, 16, 9, 2), block(16, 32, 9, 2), block(32, 32, 9, 2))
        self.gru = nn.GRU(32, 32, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(0.4), nn.Linear(64, classes))

    def forward(self, x):
        return self.head(self.gru(self.body(x).transpose(1, 2))[0].mean(1))


class VideoCNNGRU(nn.Module):
    """A 2-D convolution looks at each frame, 1-D convolutions and a recurrent layer follow the time."""

    def __init__(self, classes):
        super().__init__()
        self.frame = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.AvgPool2d(2), nn.Conv2d(8, 16, 4))
        self.time = PulseCNNGRU(classes, 16)

    def forward(self, x):  # (n, time, 8, 8)
        n, t = x.shape[:2]
        return self.time(self.frame(x.reshape(n * t, 1, 8, 8)).reshape(n, t, 16).transpose(1, 2))


class Video3D(nn.Module):
    """3-D convolutions over height, width and time together."""

    def __init__(self, classes):
        super().__init__()

        def conv(a, b, k, s, p):
            return [nn.Conv3d(a, b, k, s, p, bias=False), nn.BatchNorm3d(b), nn.ReLU()]
        self.body = nn.Sequential(*conv(1, 8, (9, 3, 3), (2, 1, 1), (4, 1, 1)), *conv(8, 16, (9, 3, 3), (2, 2, 2), (4, 1, 1)),
                                  *conv(16, 32, (9, 4, 4), (2, 1, 1), (4, 0, 0)), *conv(32, 48, (9, 1, 1), (2, 1, 1), (4, 0, 0)))
        self.head = nn.Sequential(nn.Dropout(0.4), nn.Linear(96, classes))

    def forward(self, x):
        h = self.body(x[:, None]).flatten(2)
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], 1))


def predict(net, X, rows):
    """Probabilities of the clips `rows`."""
    net.eval()
    with torch.no_grad():
        x = [torch.as_tensor(X[rows[i:i + 32]], dtype=torch.float32) for i in range(0, len(rows), 32)]
        return torch.cat([net(b).softmax(1) for b in x]).numpy()


def fit(make, X, y, train, test=None, epochs=40, lr=2e-3, batch=24, crop=0.8, seed=0):
    """Train for a fixed number of epochs and return the network and its learning curve.

    X is (n, channels, time) for waves or (n, time, 8, 8) for videos. Training uses random time crops.
    If `test` is given, its loss is written down every fourth epoch. It is only watched: nothing is chosen with it.
    """
    torch.manual_seed(seed)
    rng, classes = np.random.default_rng(seed), int(y.max()) + 1
    net, axis = make(classes), 2 if X.ndim == 3 else 1
    keep = int(X.shape[axis] * crop)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.02)
    steps = max(1, len(train) // batch)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * steps)
    data, target = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y)
    curve = []
    for epoch in range(1, epochs + 1):
        net.train()
        order, total = rng.permutation(train), 0.0
        for i in range(steps):
            rows = order[i * batch:(i + 1) * batch]
            x = data[rows].narrow(axis, int(rng.integers(X.shape[axis] - keep + 1)), keep)
            loss = nn.functional.cross_entropy(net(x), target[rows], label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            plan.step()
            total += loss.item()
        if test is not None and (epoch % 4 == 0 or epoch == 1):
            p = predict(net, X, test)
            curve.append([epoch, total / steps, float(-np.log(np.maximum(p[np.arange(len(test)), y[test]], 1e-9)).mean())])
    return net.eval(), curve


def fit_predict(make, X, y, train, test, **settings):
    """Train on some people and return the probabilities for others, with the learning curve."""
    net, curve = fit(make, X, y, train, test, **settings)
    return predict(net, X, test), curve


NETWORKS = {"pulse_cnn": PulseCNN, "pulse_cnn_gru": PulseCNNGRU, "video_cnn_gru": VideoCNNGRU, "video_3d_cnn": Video3D}


def load_network(folder, name, classes=4):
    """A network saved by scripts/05_learn.py."""
    net = NETWORKS[name](classes)
    net.load_state_dict(torch.load(f"{folder}/{name}.pt", map_location="cpu", weights_only=True))
    return net.eval()
