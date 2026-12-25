"""Turn stored faces into network input, with random changes during training only."""
import math

import torch
import torch.nn.functional as F

from .models import INPUT

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)  # ImageNet statistics, as the pretrained weights expect
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_tensor(bgr):
    """(n, H, W, 3) BGR bytes -> (n, 3, H, W) RGB in 0..1."""
    return torch.as_tensor(bgr.copy()).flip(-1).permute(0, 3, 1, 2).float() / 255


def centre(x):
    s = (x.shape[-1] - INPUT) // 2
    return x[..., s:s + INPUT, s:s + INPUT]


def augment(x, g):
    """Per-image flip, small rotation, zoom and shift, light and contrast change, and one hidden patch."""
    n = len(x)

    def uniform(low, high, *shape):
        return torch.rand(n, *shape, generator=g) * (high - low) + low

    angle, zoom = uniform(-12, 12) * math.pi / 180, uniform(0.88, 1.08) * INPUT / x.shape[-1]
    flip = torch.where(torch.rand(n, generator=g) < 0.5, -1.0, 1.0)
    c, s = torch.cos(angle) * zoom, torch.sin(angle) * zoom
    theta = torch.stack([torch.stack([c * flip, -s, uniform(-0.08, 0.08)], 1),
                         torch.stack([s * flip, c, uniform(-0.08, 0.08)], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, (n, 3, INPUT, INPUT), align_corners=False),
                      padding_mode="border", align_corners=False)
    grey = x.mean(1, keepdim=True)
    x = grey + (x - grey) * uniform(0.4, 1.3, 1, 1, 1)  # colour strength
    level = x.mean((1, 2, 3), keepdim=True)
    x = ((x - level) * uniform(0.7, 1.3, 1, 1, 1) + level * uniform(0.7, 1.3, 1, 1, 1)).clamp(0, 1)
    for i in torch.nonzero(torch.rand(n, generator=g) < 0.25).flatten().tolist():
        h, w = torch.randint(INPUT // 8, INPUT // 3, (2,), generator=g).tolist()
        top, left = (int(torch.randint(0, INPUT - k, (1,), generator=g)) for k in (h, w))
        x[i, :, top:top + h, left:left + w] = level[i]
    return x


def normalise(x):
    return (x - MEAN) / STD
