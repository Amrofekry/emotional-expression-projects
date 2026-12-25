"""From a pulse wave to heart beats and a short list of features.

Works the same for a contact sensor and for the brightness of skin in a video.
"""
import numpy as np
from scipy.signal import butter, detrend, find_peaks, periodogram, sosfiltfilt

BAND = (0.7, 3.0)  # heart rates considered: 42 to 180 beats per minute
FEATURES = ["heart_rate", "sdnn", "rmssd", "amplitude", "amplitude_variation", "rise_time", "rate_trend"]


def bandpass(x, hz, low, high, order=3):
    return sosfiltfilt(butter(order, (low, high), btype="bandpass", fs=hz, output="sos"), x)


def rate_from_spectrum(x, hz):
    """Heart rate in Hz: the strongest frequency inside BAND."""
    f, p = periodogram(detrend(x), fs=hz, window="hann", nfft=max(len(x), int(hz * 120)))
    keep = (f >= BAND[0]) & (f <= BAND[1])
    return float(f[keep][np.argmax(p[keep])])


def beats(x, hz):
    """Sample positions of the pulse peaks, found near the dominant rate."""
    rate = rate_from_spectrum(bandpass(x, hz, *BAND), hz)
    smooth = bandpass(x, hz, 0.5, min(2.5 * rate, 0.45 * hz))
    peaks, _ = find_peaks(smooth, distance=max(1, int(0.6 * hz / rate)), prominence=0.4 * np.std(smooth))
    return peaks


def crests(x, peaks, hz, reach=0.15):
    """For drawings only: the highest point of the unsmoothed wave within `reach` seconds of every beat.

    `beats` works on a smoothed wave, so its positions lie a little beside the visible tips.
    """
    r = max(1, int(reach * hz))
    return np.array([max(0, p - r) + int(np.argmax(x[max(0, p - r):p + r + 1])) for p in peaks], int)


def intervals(peaks, hz):
    """Seconds between beats, dropping gaps that are not a plausible single beat."""
    ibi = np.diff(peaks) / hz
    if len(ibi) == 0:
        return ibi, np.zeros(0, bool)
    middle = np.median(ibi)
    return ibi, (np.abs(ibi - middle) < 0.3 * middle) & (ibi > 0.33) & (ibi < 1.5)


def features(x, hz):
    """One value per FEATURES, or NaN where the signal does not allow it."""
    x = np.asarray(x, float)
    peaks = beats(x, hz)
    ibi, ok = intervals(peaks, hz)
    out = dict.fromkeys(FEATURES, np.nan)
    if ok.sum() < 10:
        return np.array([out[f] for f in FEATURES])
    good = ibi[ok]
    pairs = ok[1:] & ok[:-1]
    wave = bandpass(x, hz, 0.5, min(8.0, 0.45 * hz))
    height, rise = [], []
    for a, b in zip(peaks[:-1], peaks[1:]):
        foot = a + int(np.argmin(wave[a:b + 1]))
        height.append(wave[b] - wave[foot])
        rise.append((b - foot) / hz)
    height, rise = np.array(height)[ok], np.array(rise)[ok]
    when = (peaks[1:][ok]) / hz
    out["heart_rate"] = 60 / good.mean()
    out["sdnn"] = np.log(good.std() * 1000 + 1)
    out["rmssd"] = np.log(np.sqrt(np.mean(np.diff(ibi)[pairs] ** 2)) * 1000 + 1) if pairs.sum() > 5 else np.nan
    out["amplitude"] = np.log(max(np.median(height), 1e-9))
    out["amplitude_variation"] = height.std() / max(height.mean(), 1e-9)
    out["rise_time"] = np.median(rise)
    out["rate_trend"] = np.polyfit(when, 60 / good, 1)[0]
    return np.array([out[f] for f in FEATURES])
