"""The networks that are compared. All take 112x112 RGB faces and return six scores."""
import torch
from torch import nn
from torchvision import models as tv

INPUT = 112


class SmallCNN(nn.Module):
    """Four convolution blocks trained from random weights: the plain deep-learning baseline."""

    def __init__(self, classes=6, widths=(24, 48, 96, 192), dropout=0.3):
        super().__init__()
        layers, before = [], 3
        for w in widths:
            layers += [nn.Conv2d(before, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True),
                       nn.Conv2d(w, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True),
                       nn.MaxPool2d(2)]
            before = w
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(before, classes))

    def forward(self, x):
        return self.head(self.features(x))


def build(name, pretrained=True, classes=6):
    """A network by name. Pretrained means ImageNet weights with a new last layer."""
    if name == "small_cnn":
        return SmallCNN(classes)
    if name == "resnet18":
        net = tv.resnet18(weights=tv.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        net.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(net.fc.in_features, classes))
    elif name == "mobilenet_v3_large":
        net = tv.mobilenet_v3_large(weights=tv.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None)
        net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, classes)
    elif name == "efficientnet_b0":
        net = tv.efficientnet_b0(weights=tv.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, classes)
    else:
        raise ValueError(f"Unknown model {name!r}")
    return net


def last_conv(net, name):
    """The layer whose maps Grad-CAM uses."""
    return net.layer4[-1] if name == "resnet18" else net.features[-1] if name != "small_cnn" else net.features[-2]


def cost(net):
    """Parameters and multiply-add operations for one face."""
    from torch.utils.flop_counter import FlopCounterMode
    net = net.eval()
    with FlopCounterMode(display=False) as c, torch.no_grad():
        net(torch.zeros(1, 3, INPUT, INPUT))
    return sum(p.numel() for p in net.parameters()), c.get_total_flops() // 2
