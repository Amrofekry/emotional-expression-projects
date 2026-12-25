"""Semi-synthetic near-infrared hand videos: a REAL vein picture animated by a REAL pulse wave.

Everything between the two is assumed, and every assumption is a parameter here:
the strength of the pulse in the picture, sensor noise, hand movement and lighting drift.
"""
from dataclasses import asdict, dataclass

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

HZ = 60


@dataclass
class Camera:
    strength: float = 0.005  # beat height divided by skin brightness (0.005 = 0.5%)
    noise: float = 1.5  # sensor noise per pixel, in grey levels of 0..255
    movement: float = 1.0  # standard deviation of the hand's wandering over a clip, in pixels of the picture
    drift: float = 0.005  # the same for brightness: lamp changes and the hand tilting under the lamp
    size: int = 160  # picture height and width

    as_dict = asdict


# Three levels of difficulty for the recording situation
SITUATIONS = {"hand held still": dict(movement=0.3, drift=0.002), "small movements": dict(movement=1.0, drift=0.005),
              "restless hand": dict(movement=3.0, drift=0.015)}


def wander(rng, n):
    """Random walk with standard deviation 1: mostly slow, with some movement at every speed, also at pulse speed."""
    x = np.cumsum(rng.standard_normal(n))
    x = gaussian_filter1d(x, 3)  # nothing faster than about 8 times per second
    return (x - x.mean()) / max(x.std(), 1e-9)


def frames(picture, pulse, camera, rng):
    """Yield one 8-bit frame per pulse sample. `pulse` is in units of one typical beat height."""
    n, s = len(pulse), camera.size
    h, w = picture.shape
    base = cv2.resize(picture[:, (w - h) // 2:(w + h) // 2], (s, s), interpolation=cv2.INTER_AREA).astype(np.float32)
    skin = cv2.GaussianBlur((base > 40).astype(np.float32), (0, 0), 3)
    # Beats are not equally strong everywhere on real skin: a smooth random map around 1
    patch = cv2.resize(rng.normal(1, 0.35, (5, 5)).astype(np.float32), (s, s), interpolation=cv2.INTER_CUBIC)
    weight = skin * np.clip(patch, 0.1, 2)
    dx, dy = (camera.movement * wander(rng, n) for _ in range(2))
    turn = 0.3 * camera.movement * wander(rng, n)  # degrees
    start = rng.normal(0, 1, 3) * (0.02 * s, 0.02 * s, 2.0)  # the hand is put down slightly differently in every clip
    light = 1 + camera.drift * wander(rng, n)
    noise = rng.standard_normal((64, s, s)).astype(np.float32) * camera.noise
    for t in range(n):
        x = base * (1 - camera.strength * float(pulse[t]) * weight) * light[t]  # more blood absorbs more light
        m = cv2.getRotationMatrix2D((s / 2, s / 2), turn[t] + start[2], 1)
        m[:, 2] += dx[t] + start[0], dy[t] + start[1]
        x = cv2.warpAffine(x, m, (s, s), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        fresh = noise[rng.integers(64)]  # noise tiles are reused at random offsets, which is much faster
        x += np.roll(fresh, (int(rng.integers(s)), int(rng.integers(s))), (0, 1))
        yield np.clip(x + 0.5, 0, 255).astype(np.uint8)
