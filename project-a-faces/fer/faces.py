"""Find the face, turn it upright and crop it, so the model sees only the expression."""
import cv2
import numpy as np
import torch

from .mtcnn import ONet, PNet, RNet, detect_face

SIZE = 128
EYES = np.float32([[0.33, 0.38], [0.67, 0.38]]) * SIZE  # where the two eyes go in every crop
POSITIONS = np.linspace(0.1, 0.9, 5)  # five moments of each clip


class FaceCropper:
    def __init__(self, min_face=60, device="cpu"):
        self.nets = [n().to(device).eval() for n in (PNet, RNet, ONet)]
        self.min_face, self.device = min_face, device

    @torch.no_grad()
    def eyes(self, frames):
        """Eye centres in each BGR frame, or None where no face is found."""
        rgb = np.stack([f[..., ::-1] for f in frames])
        boxes, points = detect_face(rgb, self.min_face, *self.nets, [0.6, 0.7, 0.7], 0.709, self.device)
        found = []
        for b, p in zip(boxes, points):
            if len(b) == 0:
                found.append(None)
            else:  # keep the largest confident face
                area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) * b[:, 4]
                found.append(np.float32(p[int(np.argmax(area))][:2]))
        return found

    def crop(self, frame, eyes):
        """Rotate, scale and shift so that both eyes land on EYES."""
        (x1, y1), (x2, y2) = eyes
        a = (EYES[1, 0] - EYES[0, 0]) / max(np.hypot(x2 - x1, y2 - y1), 1e-3)
        angle = np.arctan2(y2 - y1, x2 - x1)
        c, s = a * np.cos(angle), a * np.sin(angle)
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        tx, ty = EYES.mean(axis=0)
        m = np.float32([[c, s, tx - c * mx - s * my], [-s, c, ty + s * mx - c * my]])
        return cv2.warpAffine(frame, m, (SIZE, SIZE), flags=cv2.INTER_AREA if a < 1 else cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)

    def __call__(self, frames):
        """Aligned crops (n, SIZE, SIZE, 3) and how many frames had a detected face.

        A frame without a detection borrows the eye position of the nearest frame that has one.
        """
        eyes = self.eyes(frames)
        good = [i for i, e in enumerate(eyes) if e is not None]
        if not good:
            return None, 0
        used = [eyes[min(good, key=lambda g: abs(g - i))] for i in range(len(frames))]
        return np.stack([self.crop(f, e) for f, e in zip(frames, used)]), len(good)


def sample_frames(path, positions=POSITIONS):
    """Frames at the given fractions of a video's length."""
    cap, frames = cv2.VideoCapture(str(path)), []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise IOError(f"No readable frame in {path}")
    return [frames[int(round(p * (len(frames) - 1)))] for p in positions]
