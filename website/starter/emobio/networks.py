"""Neural networks and one training loop shared by both projects."""
import copy

import numpy as np
import torch
from torch import nn

from .evaluate import balanced_accuracy


def face_network(n_classes, pretrained=True):
    """ResNet-18. With pretrained=True, weights learned on ImageNet are downloaded once."""
    from torchvision.models import ResNet18_Weights, resnet18
    net = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    net.fc = nn.Linear(net.fc.in_features, n_classes)
    return net


class SignalNetwork(nn.Module):
    """Small 1-D convolutional network over (batch, signals, time)."""

    def __init__(self, n_signals, n_classes, width=32):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv1d(i, o, 9, padding=4), nn.BatchNorm1d(o),
                                 nn.ReLU(), nn.MaxPool1d(2))
        self.body = nn.Sequential(block(n_signals, width), block(width, width), block(width, 2 * width))
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(4 * width, n_classes))

    def forward(self, x):
        h = self.body(x)
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], dim=1))


@torch.no_grad()
def predict(net, loader, device):
    net.eval()
    return np.concatenate([net(x.to(device)).argmax(1).cpu().numpy() for x, _ in loader])


def train(net, train_loader, val_loader, y_val, epochs, lr, device):
    """Keep the epoch that is best on validation people. Test data is never used here."""
    net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    best, best_state = -1.0, None
    for epoch in range(1, epochs + 1):
        net.train()
        total, seen = 0.0, 0
        for x, y in train_loader:
            opt.zero_grad()
            loss = loss_fn(net(x.to(device)), y.to(device))
            loss.backward()
            opt.step()
            total, seen = total + loss.item() * len(y), seen + len(y)
        schedule.step()
        score = balanced_accuracy(y_val, predict(net, val_loader, device))
        print(f"  epoch {epoch:>2}  loss {total / seen:.3f}  validation balanced accuracy {score:.3f}")
        if score > best:
            best, best_state = score, copy.deepcopy(net.state_dict())
    net.load_state_dict(best_state)
    return net
