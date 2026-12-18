---
title: Handwriting Recognizer
emoji: ✍️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---

# Handwritten Digit & Letter Recognizer (CNN)

Train a CNN on MNIST (digits) or EMNIST (digits + letters), then draw on a canvas in the browser
and get live predictions.

```
digit-recognizer/
├── model.py        # the CNN (read this first)
├── train.py        # training loop, saves model.pt
├── preprocess.py   # canvas drawing -> MNIST-style 28x28
├── app.py          # FastAPI server with /predict
├── static/index.html   # drawing canvas UI
└── requirements.txt
```

## Option A: VS Code (everything local)
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python train.py --dataset mnist --epochs 8      # ~99% accuracy, a few minutes on CPU
# python train.py --dataset emnist --epochs 12  # digits + letters (47 classes, bigger download)

uvicorn app:app --reload
```
Open http://127.0.0.1:8000 and draw.

## Option B: Colab for training (free GPU), VS Code for the app
1. Upload this folder (or zip) to Colab, then in a cell:
   ```python
   !pip install -q torch torchvision
   !python train.py --dataset emnist --epochs 12
   from google.colab import files
   files.download('model.pt')
   ```
2. Put the downloaded `model.pt` in the project folder locally and run `uvicorn app:app --reload`.

## How it works
1. **Data**: MNIST / EMNIST 28x28 grayscale images, white ink on black. Training uses small random
   rotations, shifts, and zooms so the model copes with messy hand-drawn input.
2. **CNN**: two blocks of (Conv-BN-ReLU x2, MaxPool, Dropout) extract strokes then shapes, followed by a
   small fully connected classifier.
3. **Preprocessing** (the part that makes the live demo work): crop to the drawing, scale to fit 20x20,
   and center by center of mass in 28x28, exactly like MNIST. Without it, accuracy on drawn input drops a lot.
4. **Serving**: the browser sends the canvas PNG to `/predict`; the server returns the top-5 classes
   and the 28x28 image the model saw.

## Troubleshooting
- "Model not loaded": run `train.py` first, or set `MODEL_PATH`.
- Poor results on letters: use `--dataset emnist`. Note EMNIST-balanced merges some upper/lowercase pairs
  (c/C, o/O, s/S...) so those show up as the uppercase letter.
- EMNIST download fails: it comes from a NIST server; retry, or train on MNIST.

## Ideas to extend
- Add a confusion matrix plot after training to see which characters get mixed up.
- Try a bigger augmentation range or a learning-rate schedule and compare test accuracy.
- Export to ONNX and run fully in the browser.

## Deploying
See [DEPLOY.md](DEPLOY.md) for Docker, Hugging Face Spaces, and Render instructions.
