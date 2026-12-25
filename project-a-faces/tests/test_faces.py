"""Known-answer tests. They need no downloads: every input is made here.   Run:  python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fer.data import split_actors
from fer.evaluate import balanced_accuracy, paired_difference, report
from fer.explain import grad_cam
from fer.faces import EYES, SIZE, FaceCropper
from fer.hog import hog, hog_table
from fer.images import augment, centre, normalise, to_tensor
from fer.models import INPUT, build, cost
from fer.training import load, predict, train


def table(n=91):
    rng = np.random.default_rng(0)
    people = pd.DataFrame({"actor": np.arange(n), "sex": rng.choice(["Male", "Female"], n),
                           "race": rng.choice(["Caucasian", "African American", "Asian"], n, p=[0.6, 0.3, 0.1])})
    return people.loc[people.index.repeat(5)].reset_index(drop=True)


def test_actors_never_cross_sets():
    d = table()
    split = split_actors(d)
    assert (split.groupby(d["actor"]).nunique() == 1).all()
    size = d.groupby(split)["actor"].nunique()
    assert (size["test"], size["val"], size["train"]) == (18, 14, 59)
    share = d.assign(split=split).groupby("split")["sex"].apply(lambda s: (s == "Male").mean())
    assert share.max() - share.min() < 0.12
    assert split.equals(split_actors(d))  # the same seed gives the same split


def test_eyes_land_where_they_should():
    cropper = FaceCropper()
    frame = np.zeros((360, 480, 3), np.uint8)
    eyes = np.float32([[200, 150], [260, 170]])  # a tilted head
    for x, y in eyes.astype(int):
        frame[y - 4:y + 5, x - 4:x + 5] = 255
    out = cropper.crop(frame, eyes)
    assert out.shape == (SIZE, SIZE, 3)
    for x, y in EYES.round().astype(int):
        assert out[y, x].min() > 200
    assert out[SIZE - 10, SIZE // 2].max() == 0


def test_no_face_is_reported():
    faces, found = FaceCropper()([np.zeros((200, 200, 3), np.uint8)])
    assert faces is None and found == 0


def test_augmentation_keeps_shape_and_range():
    x = to_tensor(np.random.default_rng(0).integers(0, 256, (6, SIZE, SIZE, 3), dtype=np.uint8))
    a = augment(x, torch.Generator().manual_seed(1))
    assert a.shape == (6, 3, INPUT, INPUT) and 0 <= a.min() and a.max() <= 1
    assert torch.equal(a, augment(x, torch.Generator().manual_seed(1)))
    assert centre(x).shape == a.shape


def test_colours_are_in_the_right_order():
    blue = np.zeros((1, SIZE, SIZE, 3), np.uint8)
    blue[..., 0] = 255  # OpenCV stores blue first
    assert to_tensor(blue)[0, :, 0, 0].tolist() == [0, 0, 1]


def test_hog_sees_edge_direction():
    stripes = np.zeros((SIZE, SIZE), np.uint8)
    stripes[:, ::16] = 255
    a, b = (hog(np.repeat(s[..., None], 3, 2)) for s in (stripes, stripes.T))
    assert a.shape == hog_table(np.zeros((1, SIZE, SIZE, 3), np.uint8))[0].shape
    assert np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)) < 0.5


@pytest.mark.parametrize("name", ["small_cnn", "resnet18", "mobilenet_v3_large", "efficientnet_b0"])
def test_networks_and_grad_cam(name):
    net = build(name, pretrained=False).eval()
    x = torch.rand(2, 3, INPUT, INPUT)
    assert net(normalise(x)).shape == (2, 6)
    parameters, operations = cost(net)
    assert parameters > 5e5 and operations > 1e7
    heat, prob = grad_cam(net, name, x)
    assert heat.shape == (2, INPUT, INPUT) and 0 <= heat.min() and heat.max() <= 1
    assert prob.sum(1) == pytest.approx([1, 1], abs=1e-4)


def test_training_learns_and_reloads(tmp_path):
    """Six easy colour classes: the loop must learn them, save the network and give the same answers after loading."""
    rng, y = np.random.default_rng(0), np.arange(96) % 6
    colours = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0], [255, 0, 255], [0, 255, 255]])
    faces = (0.7 * colours[y][:, None, None, None] + rng.integers(0, 60, (96, 5, SIZE, SIZE, 3))).clip(0, 255).astype(np.uint8)
    best = train(faces, y, np.arange(72), np.arange(72, 96), tmp_path, "small_cnn", pretrained=False, lr=3e-3, epochs=6,
                 batch=12, log=lambda s: None)
    assert best > 0.8
    net, config = load(tmp_path)
    p = predict(net, faces, np.arange(72, 96))[:, 0]
    assert config["model"] == "small_cnn" and balanced_accuracy(y[72:], p.argmax(1)) == pytest.approx(best)


def test_scores():
    y = np.repeat(np.arange(6), 10)
    actor, prob = np.tile(np.arange(10), 6), np.eye(6)[y] * 0.9 + 0.1 / 6
    r = report(y, prob, actor)
    assert r["balanced_accuracy"] == r["macro_f1"] == r["macro_auc"] == 1 and r["interval"] == [1, 1]
    assert paired_difference(y, y, np.zeros(60, int), actor)["difference"] == pytest.approx(5 / 6)


def test_interrupted_training_gives_the_same_result(tmp_path):
    rng = np.random.default_rng(0)
    y = np.tile(np.arange(6), 20)
    faces = rng.integers(0, 256, (120, 5, SIZE, SIZE, 3), dtype=np.uint8)
    settings = dict(tr=np.arange(96), va=np.arange(96, 120), model="small_cnn", pretrained=False, epochs=3)
    train(faces, y, out=tmp_path / "whole", log=lambda s: None, **settings)

    def stop(text):
        if "epoch 2" in text:
            raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        train(faces, y, out=tmp_path / "broken", log=stop, **settings)
    train(faces, y, out=tmp_path / "broken", log=lambda s: None, **settings)
    a, b = (load(tmp_path / n)[0].state_dict() for n in ("whole", "broken"))
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert not (tmp_path / "broken/unfinished.pt").exists()
