"""Grad-CAM (Selvaraju et al., 2017): which parts of the picture raised the score of one expression."""
import torch
import torch.nn.functional as F

from .images import normalise
from .models import last_conv


def grad_cam(net, name, x, target=None):
    """x: (n, 3, 112, 112) in 0..1. Returns heat maps (n, 112, 112) in 0..1 and the probabilities."""
    kept = {}
    layer = last_conv(net, name)
    hook = layer.register_forward_hook(lambda _m, _i, out: kept.update(maps=out))
    try:
        with torch.enable_grad():
            scores = net.eval()(normalise(x).requires_grad_(True))
            target = scores.argmax(1) if target is None else torch.as_tensor(target)
            grads = torch.autograd.grad(scores.gather(1, target[:, None]).sum(), kept["maps"])[0]
    finally:
        hook.remove()
    weight = grads.mean((2, 3), keepdim=True)
    heat = F.relu((weight * kept["maps"]).sum(1, keepdim=True))
    heat = F.interpolate(heat, x.shape[-2:], mode="bilinear", align_corners=False)[:, 0].detach()
    heat = heat / heat.amax((1, 2), keepdim=True).clamp_min(1e-9)
    return heat.numpy(), scores.detach().softmax(1).numpy()
