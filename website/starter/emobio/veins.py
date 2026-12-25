"""Turn a dorsal-hand NIR video into three signals over time, then features."""
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import butter, detrend, periodogram, sosfiltfilt

SIGNALS = ["brightness", "vein_contrast", "motion"]
PULSE_BAND = (0.7, 3.0)  # Hz, i.e. 42-180 beats per minute


def read_video(path, fps=20.0, size=128, max_seconds=None):
    """Grayscale frames (T, size, size) and the frame rate actually obtained."""
    cap = cv2.VideoCapture(str(path))
    native = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or not native or native <= 0:
        raise IOError(f"Cannot read video or its frame rate: {path}")
    step = max(1, round(native / fps))
    frames, i = [], 0
    while max_seconds is None or i < max_seconds * native:
        if not cap.grab():
            break
        if i % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            frames.append(cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA))
        i += 1
    cap.release()
    if len(frames) < 2:
        raise IOError(f"Fewer than two readable frames: {path}")
    return np.stack(frames), native / step


def hand_mask(frames):
    """The hand is brighter than the background under NIR light."""
    mean = frames.mean(axis=0).astype(np.uint8)
    _, mask = cv2.threshold(mean, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.erode(mask, np.ones((5, 5), np.uint8)).astype(bool)


def extract_signals(frames):
    """(T, 3) array: see SIGNALS."""
    mask = hand_mask(frames)
    if mask.sum() < 50:
        raise ValueError("No hand found in the video")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    out = np.zeros((len(frames), 3), np.float32)
    previous = frames[0].astype(np.float32)
    for t, frame in enumerate(frames):
        f = frame.astype(np.float32)
        out[t, 0] = f[mask].mean()
        # Black-hat keeps thin dark lines, which is how veins look under NIR.
        dark_lines = cv2.morphologyEx(frame, cv2.MORPH_BLACKHAT, kernel)
        out[t, 1] = dark_lines[mask].mean()
        out[t, 2] = np.abs(f - previous)[mask].mean()
        previous = f
    out[0, 2] = out[1, 2]
    return out


def pulse_features(brightness, fps):
    """Pulse rate (Hz), relative pulse strength, and share of power at the pulse peak."""
    low, high = PULSE_BAND
    if fps <= 2 * high or len(brightness) < 3 * fps:
        raise ValueError(f"Need over {2 * high:.0f} fps and at least 3 s of video for the pulse")
    x = detrend(brightness / brightness.mean())
    sos = butter(3, PULSE_BAND, btype="bandpass", fs=fps, output="sos")
    freq, power = periodogram(sosfiltfilt(sos, x), fs=fps, nfft=max(len(x), 2048))
    band = (freq >= low) & (freq <= high)
    freq, power = freq[band], power[band]
    peak = freq[power.argmax()]
    near = np.abs(freq - peak) <= 0.15
    return [peak, float(np.sqrt(power.mean())), float(power[near].sum() / (power.sum() + 1e-12))]


FEATURES = ["pulse_hz", "pulse_strength", "pulse_purity"] + [
    f"{s}_{k}" for s in SIGNALS for k in ("mean", "std", "slope")]


def temporal_features(signals, fps):
    """One row of FEATURES for one clip."""
    t = np.arange(len(signals)) / fps
    row = pulse_features(signals[:, 0], fps)
    for k in range(3):
        slope, intercept = np.polyfit(t, signals[:, k], 1)
        row += [signals[:, k].mean(), (signals[:, k] - slope * t - intercept).std(), slope]
    return np.array(row, np.float32)


def load_signals(manifest, df):
    """Read what scripts/extract_veins.py saved: (signals, fps, middle frames)."""
    path = Path(manifest).parent / "signals.npz"
    if not path.exists():
        raise SystemExit(f"{path} not found. Run scripts/extract_veins.py first.")
    data = np.load(path)
    if list(data["clip"]) != list(df["file"]):
        raise SystemExit(f"{path} does not match the manifest. Run scripts/extract_veins.py again.")
    return data["signals"], float(data["fps"]), data["middle"]
