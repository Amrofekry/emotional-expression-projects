"""Histogram of oriented gradients: which edge directions occur where in the face."""
import cv2
import numpy as np

from .models import INPUT


def hog(face, size=96, cell=8, bins=9):
    """Feature vector of one BGR face, using the same central crop as the networks."""
    s = (face.shape[0] - INPUT) // 2
    grey = cv2.cvtColor(face[s:s + INPUT, s:s + INPUT], cv2.COLOR_BGR2GRAY)
    img = cv2.resize(grey, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    gy, gx = np.gradient(img)
    strength = np.hypot(gx, gy)
    direction = (np.arctan2(gy, gx) % np.pi / np.pi * bins).astype(int) % bins
    n = size // cell
    row, col = np.indices(img.shape) // cell
    cells = np.bincount((row * n * bins + col * bins + direction).ravel(), strength.ravel(), n * n * bins).reshape(n, n, bins)
    # Normalise each 2x2 block of cells, so that lighting matters less
    blocks = np.concatenate([cells[:-1, :-1], cells[:-1, 1:], cells[1:, :-1], cells[1:, 1:]], axis=2)
    return (blocks / np.sqrt((blocks ** 2).sum(axis=2, keepdims=True) + 1.0)).ravel().astype(np.float32)


def hog_table(faces):
    return np.stack([hog(np.asarray(f)) for f in faces])
