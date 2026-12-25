"""The finished classifier: any photo in, six probabilities out."""
from pathlib import Path

import cv2
import numpy as np

from .data import EMOTIONS
from .explain import grad_cam
from .faces import FaceCropper
from .images import centre, to_tensor
from .training import load

MODEL = Path(__file__).resolve().parents[1] / "model"


class Classifier:
    def __init__(self, folder=MODEL):
        self.net, self.config = load(folder)
        self.cropper = FaceCropper(min_face=30)

    def __call__(self, photo):
        """photo: BGR picture. Returns {expression: probability}, the aligned face and its Grad-CAM map."""
        if photo is None or photo.ndim != 3 or min(photo.shape[:2]) < 40:
            raise ValueError("The picture is empty or too small.")
        scale = 800 / max(photo.shape[:2])
        if scale < 1:
            photo = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        faces, found = self.cropper([photo])
        if not found:
            raise ValueError("No face was found. Use a bright, frontal picture of one person.")
        x = centre(to_tensor(faces))
        heat, prob = grad_cam(self.net, self.config["model"], x)
        face = (x[0].permute(1, 2, 0).numpy()[..., ::-1] * 255).round().astype(np.uint8)
        return dict(zip(EMOTIONS, map(float, prob[0]))), face, heat[0]


def overlay(face, heat):
    """The face with warm colours where the model looked."""
    colour = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    strength = heat[..., None] * 0.6
    return (face * (1 - strength) + colour * strength).astype(np.uint8)
