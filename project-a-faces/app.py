"""Demo in the browser: a photo or the webcam in, the six expression probabilities out.   Start:  python app.py"""
import cv2
import gradio as gr

from fer.classifier import Classifier, overlay

model = Classifier()


def classify(photo):
    if photo is None:
        raise gr.Error("Choose or take a picture first.")
    try:
        prob, face, heat = model(cv2.cvtColor(photo, cv2.COLOR_RGB2BGR))
    except ValueError as e:
        raise gr.Error(str(e))
    big = [cv2.cvtColor(cv2.resize(x, (336, 336), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
           for x in (face, overlay(face, heat))]
    return prob, big[0], big[1]


with gr.Blocks(title="Facial expression demo") as demo:
    gr.Markdown("# Facial expression demo\nThe model names the expression a face **shows**. It cannot know what a person feels. "
                "It learned from acted studio clips and is often wrong. For teaching only.")
    with gr.Row():
        photo = gr.Image(label="Photo", sources=["upload", "webcam"], type="numpy")
        answer = gr.Label(label="Expression shown", num_top_classes=6)
    button = gr.Button("Classify", variant="primary")
    with gr.Row():
        face, heat = gr.Image(label="What the model sees"), gr.Image(label="Where it looked (Grad-CAM)")
    button.click(classify, photo, [answer, face, heat])

if __name__ == "__main__":
    demo.launch()
