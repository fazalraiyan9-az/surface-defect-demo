import cv2
import numpy as np
import torch
from PIL import Image

from model import build_deeplab, build_unet

HEIGHT, WIDTH = 128, 800
CLASSES = ["defect_a", "defect_b", "defect_c", "defect_d"]
COLORS = np.array([[230, 57, 70], [42, 157, 143], [69, 123, 255], [244, 162, 97]], dtype=np.float32)
W_DEEPLAB = 0.6      # blend weight from the notebook (U-Net gets 0.4)
TAU = 0.35           # final threshold
MIN_AREA = 100       # final minimum blob size in pixels


def load_models():
    deeplab = build_deeplab()
    deeplab.load_state_dict(torch.load("deeplab_weights.pt", map_location="cpu"))
    unet = build_unet()
    unet.load_state_dict(torch.load("unet_weights.pt", map_location="cpu"))
    return deeplab.eval(), unet.eval()


def prepare(image):
    """Any uploaded image -> grayscale PIL image of size 800 x 128."""
    gray = image.convert("L")
    if gray.size != (WIDTH, HEIGHT):
        gray = gray.resize((WIDTH, HEIGHT))
    return gray


def preprocess(gray):
    """Same as training: scale to 0-1, then standardise each image by its own mean/std."""
    x = np.asarray(gray, dtype=np.float32) / 255.0
    x = (x - x.mean()) / max(float(x.std()), 0.05)
    return torch.from_numpy(x)[None, None]            # (1, 1, 128, 800)


@torch.inference_mode()
def predict_probs(models, gray):
    """Blend of both models, averaged over 4 flipped views -> (4, 128, 800) probabilities."""
    deeplab, unet = models
    x = preprocess(gray)

    def blend(v):
        return W_DEEPLAB * deeplab(v).sigmoid() + (1 - W_DEEPLAB) * unet(v).sigmoid()

    p = blend(x)
    p = p + blend(x.flip(3)).flip(3)
    p = p + blend(x.flip(2)).flip(2)
    p = p + blend(x.flip(2).flip(3)).flip(2).flip(3)
    return (p / 4)[0].numpy()


def remove_small(mask, min_area):
    """Drop connected blobs smaller than min_area pixels (8-connectivity, as in the notebook)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False                                    # label 0 is the background
    return keep[labels]


def make_overlay(gray, probs, tau=TAU, min_area=MIN_AREA):
    canvas = np.stack([np.asarray(gray, dtype=np.float32)] * 3, axis=-1)
    found = {}
    for c, name in enumerate(CLASSES):
        mask = probs[c] >= tau
        if min_area > 0:
            mask = remove_small(mask, min_area)
        found[name] = int(mask.sum())
        canvas[mask] = 0.5 * canvas[mask] + 0.5 * COLORS[c]
    return Image.fromarray(canvas.astype(np.uint8)), found
