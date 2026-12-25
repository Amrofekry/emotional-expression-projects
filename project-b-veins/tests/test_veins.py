"""Known-answer tests. They need no downloads: every input is made here.   Run:  python -m pytest -q"""
import importlib
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from veinemo.evaluate import balanced_accuracy, person_interval, shuffle_within, summary
from veinemo.hand import SIZE, hand_mask, region, vein_map
from veinemo.nets import NETWORKS, fit_predict
from veinemo.pulse import FEATURES, beats, features
from veinemo.simulate import Camera, frames
from veinemo.video import pulse_wave, read_video, tiles

classic = importlib.import_module("scripts.03_pulse_emotion")
veins = importlib.import_module("scripts.02_vein_identity")
power = importlib.import_module("scripts.06_power")
HZ = 60


def pulse(rate, seconds=60, hz=HZ, jitter=0.0, seed=0):
    """A pulse-like wave with a known heart rate: a sharp rise and a slow fall."""
    rng = np.random.default_rng(seed)
    beat = np.cumsum(60 / rate * (1 + jitter * rng.standard_normal(int(seconds * rate / 60) + 5)))
    t = np.arange(int(seconds * hz)) / hz
    phase = np.interp(t, beat, np.arange(len(beat))) % 1
    return np.where(phase < 0.2, phase / 0.2, np.exp(-(phase - 0.2) * 4)) - 0.4


def picture(seed=0):
    """A bright hand shape with two dark vessels on a dark background."""
    img = np.zeros((560, 752), np.uint8)
    cv2.ellipse(img, (376, 300), (150, 200), 0, 0, 360, 180, -1)
    cv2.rectangle(img, (270, 0), (480, 300), 180, -1)
    cv2.line(img, (330 + 10 * seed, 100), (360, 420), 120, 12)
    cv2.line(img, (450, 120), (380 + 10 * seed, 400), 120, 12)
    return cv2.GaussianBlur(img, (0, 0), 4)


@pytest.mark.parametrize("rate", [48, 72, 110, 150])
def test_heart_rate_is_found(rate):
    noisy = pulse(rate) + np.random.default_rng(1).normal(0, 0.1, 60 * HZ)
    assert features(noisy, HZ)[0] == pytest.approx(rate, abs=1)


def test_variability_grows_with_irregular_beats():
    i = FEATURES.index("sdnn")
    assert features(pulse(70, jitter=0.06), HZ)[i] > features(pulse(70, jitter=0.01), HZ)[i] + 0.5


def test_amplitude_is_on_a_log_scale():
    i = FEATURES.index("amplitude")
    assert features(2 * pulse(70), HZ)[i] - features(pulse(70), HZ)[i] == pytest.approx(np.log(2), abs=0.01)


def test_noise_gives_no_crash():
    assert len(features(np.random.default_rng(0).normal(size=600), HZ)) == len(FEATURES)
    assert len(beats(pulse(60), HZ)) in range(58, 62)


def test_vein_map_marks_the_vessels():
    img = picture()
    assert 0.1 < hand_mask(img).mean() < 0.6
    roi = region(img)
    assert roi.shape == (SIZE, SIZE)
    m = vein_map(roi)[8:-8, 8:-8]
    dark = roi[8:-8, 8:-8] < 135
    assert m[dark].mean() > 3 * m[~dark].mean()


def test_empty_picture_is_refused():
    with pytest.raises(ValueError):
        hand_mask(np.zeros((100, 100), np.uint8))


def test_simulated_video_gives_back_its_heart_rate(tmp_path):
    truth = pulse(84, seconds=20)
    path = tmp_path / "hand.avi"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), HZ, (160, 160), isColor=False)
    for f in frames(picture(), truth, Camera(strength=0.005, movement=0.3, drift=0.002), np.random.default_rng(0)):
        out.write(f)
    out.release()
    stream = read_video(path)  # through a real video file, exactly like a recording
    hz = next(stream)
    assert hz == HZ
    wave, _ = pulse_wave(tiles(stream)[0], hz)
    assert features(wave, hz)[0] == pytest.approx(84, abs=2)
    assert np.corrcoef(wave, truth)[0, 1] > 0.8


def test_missing_video_is_reported():
    with pytest.raises(IOError):
        next(read_video("no_such_file.avi"))


def test_equal_error_rate():
    assert veins.equal_error_rate(np.array([0.8, 0.9]), np.array([0.1, 0.2]))[0] == 0
    rng = np.random.default_rng(0)
    same = rng.normal(size=4000)
    assert veins.equal_error_rate(same, rng.normal(size=4000))[0] == pytest.approx(0.5, abs=0.03)


def test_similarity_ignores_a_small_shift():
    m = np.random.default_rng(0).random((1, 64, 64)).astype(np.float32)
    m = cv2.GaussianBlur(m[0], (0, 0), 2)
    s = veins.similarity(np.stack([m, np.roll(m, 3, 1), np.random.default_rng(1).random((64, 64)).astype(np.float32)]))
    assert s[0, 1] > 0.8 > 0.3 > s[0, 2]


def test_no_person_is_in_training_and_test():
    """The label is a personal constant, so any leak between people would show as a high score."""
    person = np.repeat(np.arange(20), 6)
    X = np.random.default_rng(0).normal(size=(20, 5))[person]
    y = np.random.default_rng(1).integers(0, 3, 20)[person]
    assert balanced_accuracy(y, classic.leave_one_out(classic.logistic, X, y, person)) < 0.6


def test_shuffling_keeps_each_persons_labels():
    person, y = np.repeat([0, 1], 4), np.array([0, 0, 1, 2, 3, 3, 3, 1])
    z = shuffle_within(y, person, np.random.default_rng(0))
    assert sorted(z[:4]) == [0, 0, 1, 2] and sorted(z[4:]) == [1, 3, 3, 3]


def test_scores():
    y, pred = np.array([0, 0, 0, 1]), np.array([0, 0, 0, 0])
    assert balanced_accuracy(y, pred) == 0.5
    r = summary(y, pred, np.array([0, 1, 2, 3]), ["a", "b"])
    assert r["accuracy"] == 0.75 and r["confusion"] == [[3, 0], [1, 0]]
    low, high = person_interval(np.tile([0, 1], 50), np.tile([0, 1], 50), np.arange(100) // 2)
    assert low == high == 1


def test_power_calculation():
    assert power.power(1 / 7, 200) == pytest.approx(0.05, abs=0.02)
    assert power.power(0.25, 200) > 0.99


@pytest.mark.parametrize("name", list(NETWORKS))
def test_network_learns_a_known_rhythm(name):
    rng, y = np.random.default_rng(0), np.arange(40) % 2
    wave = np.sin(2 * np.pi * np.array([0.9, 1.8])[y][:, None] * np.arange(300) / 15) + rng.normal(0, 0.3, (40, 300))
    X = np.repeat(wave[:, None], 2, 1) if name.startswith("pulse") else np.broadcast_to(wave[..., None, None], (40, 300, 8, 8))
    prob, curve = fit_predict(NETWORKS[name], np.array(X, np.float32), y, np.arange(28), np.arange(28, 40), epochs=25)
    assert np.mean(prob.argmax(1) == y[28:]) > 0.9
