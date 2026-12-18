"""Turn a drawn canvas image into a 28x28 input like MNIST's.

MNIST digits are cropped, scaled to fit a 20x20 box, then centered by
center of mass inside 28x28. Doing the same here matters a lot: a raw
downscale of a 280x280 canvas looks nothing like the training data.
"""
import numpy as np
from PIL import Image


def canvas_to_28x28(img: Image.Image):
    """img: white strokes on black background. Returns float array (28,28) in [0,1], or None if blank."""
    arr = np.array(img.convert("L"), dtype=np.uint8)
    ys, xs = np.where(arr > 20)
    if len(xs) == 0:
        return None
    crop = arr[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
    h, w = crop.shape
    scale = 20.0 / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    small = np.array(Image.fromarray(crop).resize((new_w, new_h), Image.LANCZOS), dtype=np.float32) / 255.0

    # Center of mass of the small image, in its own coordinates
    total = small.sum()
    yy, xx = np.indices(small.shape)
    cy = (yy * small).sum() / total
    cx = (xx * small).sum() / total

    top = int(round(np.clip(14 - cy, 0, 28 - new_h)))
    left = int(round(np.clip(14 - cx, 0, 28 - new_w)))
    out = np.zeros((28, 28), dtype=np.float32)
    out[top: top + new_h, left: left + new_w] = small
    return out
