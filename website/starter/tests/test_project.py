import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from emobio.classical import center_by_subject, feature_model, out_of_fold
from emobio.evaluate import balanced_accuracy, evaluate, permutation_p
from emobio.manifest import encode_labels, load_manifest, subject_folds, subject_split
from emobio.synthetic import EMOTIONS, make_faces, make_veins
from emobio.veins import extract_signals, pulse_features, read_video, temporal_features


def table(n_subjects=20):
    return pd.DataFrame([(f"s{s}", e, k + 1) for s in range(n_subjects) for k, e in enumerate(EMOTIONS)],
                        columns=["subject_id", "emotion", "order"])


def run(script, *args):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, args)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_no_person_is_on_both_sides():
    df = table()
    seen = []
    for train, test in subject_folds(df):
        assert not set(df["subject_id"][train]) & set(df["subject_id"][test])
        seen += list(test)
    assert sorted(seen) == list(range(len(df)))
    parts = subject_split(df)
    people = [set(df["subject_id"][i]) for i in parts.values()]
    assert not (people[0] & people[1] or people[0] & people[2] or people[1] & people[2])
    assert sum(len(i) for i in parts.values()) == len(df)


def test_scores_match_hand_calculation():
    y, pred = np.array([0, 0, 0, 1]), np.array([0, 0, 1, 1])
    assert balanced_accuracy(y, pred) == pytest.approx((2 / 3 + 1) / 2)


def test_guessing_one_class_scores_chance():
    df = table()
    y, classes = encode_labels(df)
    r = evaluate(y, np.zeros_like(y), df["subject_id"], classes)
    assert r["balanced_accuracy"] == pytest.approx(1 / 7)
    assert r["permutation_p"] == 1.0


def test_random_guesses_rarely_look_significant():
    df = table()
    y, _ = encode_labels(df)
    rng = np.random.default_rng(0)
    p = [permutation_p(y, rng.integers(0, 7, len(y)), df["subject_id"].to_numpy(), n=200) for _ in range(100)]
    assert np.mean(np.array(p) < 0.05) <= 0.12


def test_noise_features_stay_at_chance():
    df = table(40)
    y, _ = encode_labels(df)
    rng = np.random.default_rng(1)
    identity = rng.normal(size=(40, 12)).repeat(7, axis=0) * 5
    X = identity + rng.normal(size=(len(df), 12))
    for features in (X, center_by_subject(X, df["subject_id"].to_numpy())):
        assert balanced_accuracy(y, out_of_fold(feature_model, features, y, df)) < 0.22


@pytest.mark.parametrize("hz", [0.9, 1.2, 1.8])
def test_pulse_rate_is_recovered(hz):
    t = np.arange(0, 20, 1 / 20)
    x = 150 * (1 + 0.01 * np.sin(2 * np.pi * hz * t)) + 0.5 * t + np.random.default_rng(0).normal(0, 0.3, len(t))
    assert pulse_features(x, 20)[0] == pytest.approx(hz, abs=0.05)


def test_too_slow_or_short_video_is_refused():
    with pytest.raises(ValueError):
        pulse_features(np.ones(500), fps=5)
    with pytest.raises(ValueError):
        pulse_features(np.ones(20), fps=20)


def test_video_is_reduced_to_requested_rate(tmp_path):
    df = load_manifest(make_veins(tmp_path, n_subjects=1, seconds=4, fps=60))
    frames, fps = read_video(df["path"][0], fps=20, size=64)
    assert fps == pytest.approx(20) and frames.shape == (80, 64, 64)
    assert np.isfinite(temporal_features(extract_signals(frames), fps)).all()


def test_manifest_problems_are_reported(tmp_path):
    (tmp_path / "m.csv").write_text("path,emotion\na.png,fear\n")
    with pytest.raises(ValueError, match="subject_id"):
        load_manifest(tmp_path / "m.csv")
    (tmp_path / "m.csv").write_text("path,subject_id,emotion\na.png,1,fear\n")
    with pytest.raises(FileNotFoundError):
        load_manifest(tmp_path / "m.csv")


def test_kdef_names():
    from make_kdef_manifest import parse
    assert parse("AF01ANS.JPG") == ("F01", "anger", "S")
    assert parse("BM35AFHL.JPG") == ("M35", "fear", "HL")
    assert parse("holiday.jpg") is None


def test_face_pipeline(tmp_path):
    m = make_faces(tmp_path, n_subjects=8, per_emotion=1)
    assert "face_baseline" in run("train_face.py", m, "--out", tmp_path / "r")
    assert "face_resnet" in run("train_face.py", m, "--model", "resnet", "--from-scratch", "--epochs", 1,
                                "--image-size", 64, "--workers", 0, "--out", tmp_path / "r")


def test_vein_pipeline(tmp_path):
    m = make_veins(tmp_path, "order", n_subjects=8, seconds=4)
    run("extract_veins.py", m, "--workers", 2)
    assert (tmp_path / "preview.png").exists()
    for model in ("frame --held-out", "temporal --held-out", "frame", "temporal", "network"):
        out = run("train_veins.py", m, "--model", *model.split(), "--epochs", 2, "--out", tmp_path / "r")
        assert f"veins_{model.split()[0]}" in out
    clips = {f.stem: json.loads(f.read_text())["confusion"] for f in (tmp_path / "r").glob("*.json")}
    true_counts = {k: np.sum(v, axis=1).tolist() for k, v in clips.items()}
    assert true_counts["veins_temporal_heldout"] == true_counts["veins_network"]
    assert sum(true_counts["veins_temporal"]) == 56
    assert "WARNING" in run("check_confounds.py", m)
