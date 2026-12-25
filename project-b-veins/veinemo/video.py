"""From a hand video to one pulse wave. Used unchanged for simulated and for real recordings."""
import cv2
import numpy as np

from .hand import SIZE, hand_mask, roi_transform
from .pulse import bandpass, rate_from_spectrum

GRID = 8

# In the simulated videos, 97% of the heart rates at or above this quality were right within 5 beats per minute
# (results/camera.json). On real video this limit must be checked again.
MIN_QUALITY = 0.40


def read_video(path):
    """Yield grey frames of a video file; returns the frame rate first."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video {path}")
    yield cap.get(cv2.CAP_PROP_FPS)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    cap.release()


class Tracker:
    """Position of the hand in each frame relative to the first one (shift and small rotation).

    Compares local contrast, so slow lighting changes do not disturb it. Works on a shrunken copy (160 pixels).
    """

    def __init__(self, first, mask):
        self.scale = min(1.0, 160 / max(first.shape))
        self.first = self._prepare(first)
        self.mask = cv2.resize(mask * 255, self.first.shape[::-1], interpolation=cv2.INTER_NEAREST)
        self.move = np.eye(2, 3, dtype=np.float32)
        self.stop = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 1e-3)
        self.lost = 0

    def _prepare(self, frame):
        x = cv2.resize(frame, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA).astype(np.float32)
        return cv2.GaussianBlur(x, (0, 0), 1) / (cv2.GaussianBlur(x, (0, 0), 8) + 5)

    def __call__(self, frame):
        """2 x 3 matrix that takes a point of the first frame to the same point of the hand in this frame."""
        try:
            _, move = cv2.findTransformECC(self.first, self._prepare(frame), self.move.copy(), cv2.MOTION_EUCLIDEAN, self.stop, self.mask, 1)
            self.move = move
        except cv2.error:
            self.lost += 1  # no match: keep the last known position
        m = self.move.astype(np.float64).copy()
        m[:, 2] /= self.scale
        return m


def tiles(frames, stabilise=True, every=2):
    """Mean brightness (frames, GRID, GRID) of the hand region, following small hand movements.

    The position is updated on every second frame, which is enough at 60 frames per second (use every=1 at 30).
    Also returns how far the hand was from its first position, in pixels of the 128 x 128 region.
    """
    out, moved, base, track = [], [], None, None
    for i, frame in enumerate(frames):
        if base is None:
            mask = hand_mask(frame)
            base = np.vstack([roi_transform(mask), [0, 0, 1]]).astype(np.float64)
            centre = np.linalg.inv(base) @ [SIZE / 2, SIZE / 2, 1]
            track = Tracker(frame, mask) if stabilise else None
            move = np.eye(3)
        elif stabilise and i % every == 0:
            move = np.vstack([track(frame), [0, 0, 1]])
        m = base @ np.linalg.inv(move)
        roi = cv2.warpAffine(frame, m[:2], (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out.append(cv2.resize(roi.astype(np.float32), (GRID, GRID), interpolation=cv2.INTER_AREA))
        moved.append(np.hypot(*(move @ centre - centre)[:2]) * np.hypot(base[0, 0], base[0, 1]))
    if len(out) < 2:
        raise ValueError("The video has fewer than two readable frames")
    return np.array(out), np.array(moved)


def pulse_wave(t, hz):
    """Combine the tiles into one wave: tiles with a clear rhythm count more. Darker skin = more blood = up."""
    x = t.reshape(len(t), -1).astype(float)
    x = -(x / x.mean(0) - 1)
    f = np.column_stack([bandpass(c, hz, 0.5, min(8.0, 0.45 * hz)) for c in x.T])
    narrow = np.column_stack([bandpass(c, hz, 0.7, 3.0) for c in x.T])
    freq = np.fft.rfftfreq(len(narrow), 1 / hz)
    power = np.abs(np.fft.rfft(narrow * np.hanning(len(narrow))[:, None], axis=0)) ** 2
    rate = rate_from_spectrum(np.median(narrow, axis=1), hz)
    near = np.abs(freq - rate) < 0.12
    band = (freq > 0.7) & (freq < 3.0)
    quality = power[near].sum(0) / np.maximum(power[band].sum(0), 1e-30)
    weight = np.where(quality >= np.median(quality), quality, 0)
    return f @ (weight / weight.sum()), float(np.median(quality))
