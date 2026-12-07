#!/usr/bin/env python3
"""
predict_my_digits.py  (CPSC 254 - Assignment 5, Part 1b)

Predict digit images using the CNN trained on MNIST (improved_digit_cnn.pth).
Every image is converted to look like an MNIST sample before prediction:
white digit on a black background, cropped to the digit, scaled so its longer
side is 20 px, centred by centre of mass in a 28x28 frame, and normalised with
the MNIST mean/std used during training.

Usage:
  python predict_my_digits.py                                   # the 4 provided digits
  python predict_my_digits.py --images my1.jpg my2.jpg
  python predict_my_digits.py --dir ../my_digits --save-preprocessed preprocessed/
"""

import argparse
import os
from typing import List

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from improved_digit_cnn import CNN

MNIST_MEAN, MNIST_STD = 0.1307, 0.3081
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".heic", ".webp")


def _largest_components_mask(binary: np.ndarray) -> np.ndarray:
    """Keep the digit strokes, drop small specks and blobs that touch the border (paper edges, shadows)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n <= 1:
        return binary
    h, w = binary.shape
    comps = []
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        touches_border = x == 0 or y == 0 or x + cw >= w or y + ch >= h
        comps.append((i, area, touches_border))
    inner = [c for c in comps if not c[2]] or comps   # fall back to everything if all touch the border
    biggest = max(a for _, a, _ in inner)
    keep = [i for i, a, _ in inner if a >= 0.10 * biggest]
    return np.where(np.isin(labels, keep), 255, 0).astype(np.uint8)


def _shift_to_center_of_mass(img28: np.ndarray) -> np.ndarray:
    """MNIST digits are centred by centre of mass, not by bounding box."""
    m = cv2.moments(img28)
    if m["m00"] == 0:
        return img28
    cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    M = np.float32([[1, 0, 14 - cx], [0, 1, 14 - cy]])
    return cv2.warpAffine(img28, M, (28, 28), flags=cv2.INTER_LINEAR, borderValue=0)


def preprocess_to_mnist_array(path: str) -> np.ndarray:
    """Return a 28x28 float32 array in [0,1] (white digit on black) for the image at `path`."""
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Could not read image: {path}")

    # 1) downscale very large phone photos so blur/morphology sizes are comparable
    max_side = max(gray.shape)
    if max_side > 800:
        s = 800 / max_side
        gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)

    # 2) invert if the background is light (pen on paper). The border is mostly background.
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    if np.median(border) > 127:
        gray = 255 - gray

    # 3) denoise + stretch contrast, then Otsu binarisation
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    binary = _largest_components_mask(binary)

    # 4) crop to the digit's bounding box (fallback: centre crop)
    pts = cv2.findNonZero(binary)
    if pts is not None:
        x, y, w, h = cv2.boundingRect(pts)
    else:
        h0, w0 = binary.shape
        side = min(h0, w0)
        x, y, w, h = (w0 - side) // 2, (h0 - side) // 2, side, side
    digit = binary[y:y + h, x:x + w]

    # 5) thicken thin pen strokes: MNIST strokes are ~10-15% of the digit height
    dist = cv2.distanceTransform(digit, cv2.DIST_L2, 3)
    stroke = 2.0 * float(np.percentile(dist[dist > 0], 90)) if np.any(dist > 0) else 0.0
    target = 0.12 * max(w, h)
    if 0 < stroke < target:
        k = int(round(target - stroke)) | 1
        digit = cv2.dilate(digit, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))

    # 6) pad to a square, resize longer side to 20 px (anti-aliased like MNIST), place in 28x28
    side = max(digit.shape)
    sq = np.zeros((side, side), np.uint8)
    oy, ox = (side - digit.shape[0]) // 2, (side - digit.shape[1]) // 2
    sq[oy:oy + digit.shape[0], ox:ox + digit.shape[1]] = digit
    small = cv2.resize(sq, (20, 20), interpolation=cv2.INTER_AREA)
    img28 = np.zeros((28, 28), np.uint8)
    img28[4:24, 4:24] = small
    img28 = _shift_to_center_of_mass(img28)

    return img28.astype(np.float32) / 255.0


def image_to_mnist_tensor(path: str, device: torch.device, show=False):
    """
    Convert a photo of a handwritten digit into an MNIST-style tensor of shape (1,1,28,28).
    Normalisation matches training: transforms.Normalize((0.1307,), (0.3081,))
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found: {path}")

    arr = preprocess_to_mnist_array(path)

    if show:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(2, 2))
        plt.imshow(arr, cmap="gray")
        plt.title(os.path.basename(path))
        plt.axis("off")
        plt.show()

    arr = (arr - MNIST_MEAN) / MNIST_STD
    return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)


def load_trained_model(model_path: str, device: torch.device):
    """Load state_dict into CNN. Tries a strict load first, then a non-strict one with a warning."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model = CNN()
    state = torch.load(model_path, map_location=device)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as e:
        result = model.load_state_dict(state, strict=False)
        print(f"WARNING: strict load failed ({e.__class__.__name__}); loaded non-strictly. "
              f"missing={list(result.missing_keys)} unexpected={list(result.unexpected_keys)}")
    model.to(device)
    model.eval()
    return model


def predict_images(model_path: str, image_paths: List[str], device_str: str = "cpu", show=False,
                   save_dir: str = None):
    """Return one line per image: 'Prediction for <basename>: <digit> (conf=<p>)'."""
    device = torch.device(device_str)
    model = load_trained_model(model_path, device)

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    lines = []
    with torch.no_grad():
        for p in image_paths:
            x = image_to_mnist_tensor(p, device, show=show)
            probs = F.softmax(model(x), dim=1)[0]      # model outputs log-probs; softmax recovers probs
            conf, pred = probs.max(dim=0)
            lines.append(f"Prediction for {os.path.basename(p)}: {int(pred)} (conf={float(conf):.4f})")
            if save_dir:
                arr = (x[0, 0].cpu().numpy() * MNIST_STD + MNIST_MEAN).clip(0, 1)
                big = cv2.resize((arr * 255).astype(np.uint8), (140, 140), interpolation=cv2.INTER_NEAREST)
                cv2.imwrite(os.path.join(save_dir, f"pre_{os.path.splitext(os.path.basename(p))[0]}.png"), big)
    return lines


def main():
    parser = argparse.ArgumentParser(description="Predict digit images using improved_digit_cnn.pth.")
    parser.add_argument("--model", type=str, default="improved_digit_cnn.pth", help="Path to model file")
    parser.add_argument(
        "--images",
        nargs="*",
        default=["../datasets/digits/digit2.jpg", "../datasets/digits/digit4.jpg",
                 "../datasets/digits/digit6.jpg", "../datasets/digits/digit8.jpg"],
        help="Image files to predict",
    )
    parser.add_argument("--dir", type=str, default=None, help="Predict every image in this folder instead")
    parser.add_argument("--device", type=str, default="cpu", help="Device to run on (cpu, cuda or mps)")
    parser.add_argument("--show", action="store_true", help="Show preprocessed images for debugging")
    parser.add_argument("--save-preprocessed", type=str, default=None,
                        help="Folder to save the 28x28 preprocessed inputs (enlarged) for the report")
    args = parser.parse_args()

    images = args.images
    if args.dir:
        images = sorted(os.path.join(args.dir, f) for f in os.listdir(args.dir)
                        if f.lower().endswith(IMG_EXTS))

    lines = predict_images(args.model, images, args.device, show=args.show, save_dir=args.save_preprocessed)
    for line in lines:
        print(line)


if __name__ == "__main__":
    main()
