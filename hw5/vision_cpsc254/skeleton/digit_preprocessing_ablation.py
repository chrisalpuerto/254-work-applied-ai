#!/usr/bin/env python3
"""
digit_preprocessing_ablation.py  (supporting experiment for Part 1b of the report)

Shows why MNIST-style preprocessing matters for real photos of handwriting.
Each test digit is evaluated in two forms:
  original    : the provided image (white digit on black, like MNIST)
  paper-photo : the same digit made to look like a phone photo of pen on paper
                (dark ink on a light grey, unevenly lit background with sensor noise)
and with two preprocessing pipelines:
  naive : grayscale -> resize whole image to 28x28 -> normalise (no inversion, no cropping)
  full  : predict_my_digits.preprocess_to_mnist_array (invert if light background,
          Otsu threshold, crop to digit, thicken, 20px box, centre of mass, normalise)

Usage:
  python digit_preprocessing_ablation.py [--images ...] [--save-dir ../results/ablation_digits]
"""

import argparse
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from predict_my_digits import load_trained_model, preprocess_to_mnist_array, MNIST_MEAN, MNIST_STD


def make_paper_photo(path, seed=0):
    """Render the digit as dark ink on uneven light paper with noise (simulated phone photo)."""
    rng = np.random.default_rng(seed)
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
    h, w = g.shape
    yy, xx = np.mgrid[0:h, 0:w]
    paper = 0.88 - 0.18 * (xx / w) * (yy / h)                       # lighting gradient / shadow
    img = paper * (1 - 0.8 * g)                                      # ink darkens the paper
    img += rng.normal(0, 0.03, img.shape)                            # sensor noise
    img = cv2.GaussianBlur(np.clip(img, 0, 1), (3, 3), 0)
    return (img * 255).astype(np.uint8)


def naive_array(gray):
    return cv2.resize(gray, (28, 28), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def predict(model, arr):
    x = torch.from_numpy((arr - MNIST_MEAN) / MNIST_STD).float()[None, None]
    with torch.no_grad():
        p = F.softmax(model(x), dim=1)[0]
    conf, pred = p.max(0)
    return int(pred), float(conf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="improved_digit_cnn.pth")
    ap.add_argument("--images", nargs="*", default=[f"../datasets/digits/digit{d}.jpg" for d in (2, 4, 6, 8)])
    ap.add_argument("--save-dir", default="../results/ablation_digits")
    args = ap.parse_args()

    model = load_trained_model(args.model, torch.device("cpu"))
    os.makedirs(args.save_dir, exist_ok=True)

    print(f"{'image':<12}{'variant':<13}{'naive pipeline':<20}{'full pipeline':<20}")
    score = {"naive": 0, "full": 0}
    n = 0
    for path in args.images:
        truth = int(''.join(c for c in os.path.basename(path) if c.isdigit())[0])
        base = os.path.splitext(os.path.basename(path))[0]
        variants = {"original": cv2.imread(path, cv2.IMREAD_GRAYSCALE), "paper-photo": make_paper_photo(path)}
        for vname, gray in variants.items():
            tmp = os.path.join(args.save_dir, f"{base}_{vname}.png")
            cv2.imwrite(tmp, gray)
            pn, cn = predict(model, naive_array(gray))
            pf, cf = predict(model, preprocess_to_mnist_array(tmp))
            score["naive"] += pn == truth
            score["full"] += pf == truth
            n += 1
            mark = lambda p: "ok " if p == truth else "BAD"
            print(f"{base:<12}{vname:<13}{mark(pn)} {pn} (p={cn:.2f})     {mark(pf)} {pf} (p={cf:.2f})")
    print(f"\nAccuracy  naive: {score['naive']}/{n}   full: {score['full']}/{n}")


if __name__ == "__main__":
    main()
