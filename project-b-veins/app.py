"""Demo in the browser: upload a near-infrared video of the back of a hand and see what can be measured.

It shows the vein map, the pulse wave and the heart rate. It names no emotion, on purpose: this project
found no evidence that would justify such an output.   Start with:  python app.py
"""
import cv2
import gradio as gr
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from veinemo.hand import enhance, hand_mask, region, roi_transform, vein_map
from veinemo.pulse import beats, crests, features
from veinemo.video import MIN_QUALITY, pulse_wave, read_video, tiles


def analyse(path, limit=60):
    """Region, vein map, wave plot and a short text for one video file."""
    stream = read_video(path)
    hz, frames = next(stream), []
    for frame in stream:
        frames.append(frame)
        if len(frames) >= limit * hz:
            break
    if len(frames) < 10 * hz:
        raise ValueError("The video must be at least 10 seconds long.")
    first = frames[0]
    corner = cv2.invertAffineTransform(roi_transform(hand_mask(first)))
    box = cv2.transform(np.float32([[[0, 0], [128, 0], [128, 128], [0, 128]]]), corner)
    marked = cv2.cvtColor(first, cv2.COLOR_GRAY2RGB)
    cv2.polylines(marked, [box.astype(int)], True, (255, 200, 0), max(2, first.shape[0] // 150))
    roi = region(first)
    veins = np.hstack([enhance(roi), (255 * np.clip(vein_map(roi), 0, 1)).astype(np.uint8)])
    wave, quality = pulse_wave(tiles(frames, every=2 if hz >= 50 else 1)[0], hz)
    t, peaks = np.arange(len(wave)) / hz, crests(wave, beats(wave, hz), hz)
    fig, ax = plt.subplots(figsize=(8, 2.6), layout="constrained")
    ax.plot(t, 100 * wave, lw=1.2, color="#1f5f8b")
    ax.plot(t[peaks], 100 * wave[peaks], "o", ms=4, color="#c2410c")
    ax.set(xlabel="Time (s)", ylabel="Brightness change (%)", title="Pulse wave from skin brightness, beats marked", xlim=(0, t[-1]))
    ax.spines[["top", "right"]].set_visible(False)
    rate = features(wave, hz)[0]
    if quality < MIN_QUALITY or np.isnan(rate):
        text = "**The pulse is too weak or the hand moved too much for a reliable heart rate.**"
    else:
        text = f"**Heart rate: {rate:.0f} beats per minute** ({len(t) / hz:.0f} s of video, signal quality {quality:.2f} of 1)"
    return marked, veins, fig, text + "\n\nNo emotion is reported. Research demo only, not a medical device."


def shown(path):
    if not path:
        raise gr.Error("Choose a video first.")
    try:
        return analyse(path)
    except Exception as e:
        raise gr.Error(str(e))


with gr.Blocks(title="Hand-vein video demo") as demo:
    gr.Markdown("# Hand-vein video demo\nUpload a near-infrared video of the back of a fisted hand (bright hand, dark background).")
    video = gr.File(label="Video file", type="filepath")
    button = gr.Button("Analyse", variant="primary")
    result = gr.Markdown()
    with gr.Row():
        seen, veins = gr.Image(label="Hand region"), gr.Image(label="Contrast-enhanced region and vein map")
    plot = gr.Plot(label="Pulse")
    button.click(shown, video, [seen, veins, plot, result])

if __name__ == "__main__":
    demo.launch()
