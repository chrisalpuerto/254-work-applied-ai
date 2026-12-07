#!/usr/bin/env python3
"""
animal_classifier.py  (CPSC 254 - Assignment 5, Part 3)

Classify the 90-class animal dataset (datasets/animals/<class>/*.jpg) with a ResNet
pretrained on ImageNet-1k, WITHOUT retraining: the network predicts one of the 1000
ImageNet classes and a prediction counts as correct when that ImageNet class belongs
to the folder's animal (e.g. folder "dog" <- any of the 118 ImageNet dog breeds).

Folder names are not ImageNet labels, so the program builds a folder -> ImageNet-index
mapping. Two mapping strategies are implemented so they can be compared in the report:
  naive   : the original string heuristics (exact / substring / token / fuzzy match)
            -> produces wrong matches like crow->'microwave', antelope->'ant', mouse->computer mouse
  curated : a hand-checked synonym table (CURATED_SYNONYMS) based on the ImageNet-1k class
            list, followed by whole-word matching only. Animals that ImageNet-1k does not
            contain (bat, deer, crow, octopus, ...) map to nothing and are reported as such.

Usage:
    python animal_classifier.py                         # resnet50, curated mapping, all images
    python animal_classifier.py --model resnet18 --mapping naive
    python animal_classifier.py --verbose --batch-size 64
"""

import os
import time
import argparse
import re
import json
from pathlib import Path
from collections import defaultdict, Counter

from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torchvision

# fallback fuzzy matcher
import difflib
from urllib import request as urllib_request

# Small utility: try to import Levenshtein (optional)
try:
    import Levenshtein  # type: ignore
    _have_lev = True
except Exception:
    _have_lev = False

IMAGENET_LABELS_URL = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"

# ImageNet-1k index ranges for big groups
DOG_RANGE = range(151, 269)          # 'Chihuahua' ... 'Mexican hairless' (118 breeds)
SNAKE_RANGE = range(52, 69)          # 'thunder snake' ... 'sidewinder'
DOMESTIC_CAT_RANGE = range(281, 286)  # tabby, tiger cat, Persian, Siamese, Egyptian cat

# Hand-checked folder -> ImageNet-1k label names (or index ranges). An empty list means the
# animal is not one of the 1000 ImageNet classes, so a pretrained ImageNet model cannot name it.
CURATED_SYNONYMS = {
    "antelope": ["impala", "gazelle", "hartebeest"],
    "badger": ["badger"],
    "bat": [],
    "bear": ["brown bear", "American black bear", "ice bear", "sloth bear"],
    "bee": ["bee"],
    "beetle": ["tiger beetle", "ground beetle", "long-horned beetle", "leaf beetle",
               "dung beetle", "rhinoceros beetle", "weevil"],
    "bison": ["bison"],
    "boar": ["wild boar", "hog", "warthog"],
    "butterfly": ["admiral", "ringlet", "monarch", "cabbage butterfly", "sulphur butterfly", "lycaenid"],
    "cat": list(DOMESTIC_CAT_RANGE),
    "caterpillar": [],
    "chimpanzee": ["chimpanzee"],
    "cockroach": ["cockroach"],
    "cow": ["ox"],
    "coyote": ["coyote"],
    "crab": ["Dungeness crab", "rock crab", "fiddler crab", "king crab", "hermit crab"],
    "crow": [],
    "deer": [],
    "dog": list(DOG_RANGE),
    "dolphin": [],
    "donkey": [],
    "dragonfly": ["dragonfly", "damselfly"],
    "duck": ["drake", "red-breasted merganser"],
    "eagle": ["bald eagle"],
    "elephant": ["Indian elephant", "African elephant", "tusker"],
    "flamingo": ["flamingo"],
    "fly": ["fly"],
    "fox": ["red fox", "kit fox", "Arctic fox", "grey fox"],
    "goat": ["ibex"],
    "goldfish": ["goldfish"],
    "goose": ["goose"],
    "gorilla": ["gorilla"],
    "grasshopper": ["grasshopper", "cricket"],
    "hamster": ["hamster"],
    "hare": ["hare", "wood rabbit"],
    "hedgehog": [],
    "hippopotamus": ["hippopotamus"],
    "hornbill": ["hornbill"],
    "horse": ["sorrel"],
    "hummingbird": ["hummingbird"],
    "hyena": ["hyena"],
    "jellyfish": ["jellyfish"],
    "kangaroo": ["wallaby"],
    "koala": ["koala"],
    "ladybug": ["ladybug"],
    "leopard": ["leopard", "snow leopard"],
    "lion": ["lion"],
    "lizard": ["banded gecko", "common iguana", "American chameleon", "whiptail", "agama",
               "frilled lizard", "alligator lizard", "Gila monster", "green lizard",
               "African chameleon", "Komodo dragon"],
    "lobster": ["American lobster", "spiny lobster", "crayfish"],
    "mosquito": [],
    "moth": [],
    "mouse": [],              # ImageNet 'mouse' (index 673) is the COMPUTER mouse
    "octopus": [],
    "okapi": [],
    "orangutan": ["orangutan"],
    "otter": ["otter"],
    "owl": ["great grey owl"],
    "ox": ["ox", "water buffalo"],
    "oyster": [],
    "panda": ["giant panda", "lesser panda"],
    "parrot": ["African grey", "macaw", "sulphur-crested cockatoo", "lorikeet"],
    "pelecaniformes": ["pelican", "spoonbill", "little blue heron", "American egret", "bittern"],
    "penguin": ["king penguin"],
    "pig": ["hog", "wild boar", "warthog"],
    "pigeon": [],
    "porcupine": ["porcupine"],
    "possum": [],
    "raccoon": [],
    "rat": [],
    "reindeer": [],
    "rhinoceros": [],
    "sandpiper": ["red-backed sandpiper", "redshank", "dowitcher", "ruddy turnstone"],
    "seahorse": [],
    "seal": ["sea lion"],     # no true seal in ImageNet-1k; sea lion is the closest pinniped
    "shark": ["great white shark", "tiger shark", "hammerhead"],
    "sheep": ["ram", "bighorn"],
    "snake": list(SNAKE_RANGE),
    "sparrow": [],
    "squid": [],
    "squirrel": ["fox squirrel"],
    "starfish": ["starfish"],
    "swan": ["black swan"],
    "tiger": ["tiger"],
    "turkey": [],
    "turtle": ["loggerhead", "leatherback turtle", "mud turtle", "terrapin", "box turtle"],
    "whale": ["grey whale", "killer whale"],
    "wolf": ["timber wolf", "white wolf", "red wolf"],
    "wombat": ["wombat"],
    "woodpecker": [],
    "zebra": ["zebra"],
}


def normalize_text(s: str) -> str:
    """
    Normalize a text string for comparisons: lower-case, remove non-alphanumeric,
    collapse whitespace and trim.
    """
    s = s.lower()
    s = re.sub(r'[^0-9a-z]+', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s


def fuzzy_similarity(a: str, b: str) -> float:
    """
    Return a normalized similarity score (0..1) between two strings.
    Uses python-Levenshtein if available, otherwise fallback to difflib.
    """
    if _have_lev:
        return Levenshtein.ratio(a, b)
    else:
        return difflib.SequenceMatcher(None, a, b).ratio()


def list_image_files(folder: Path):
    """
    Return a sorted list of image files in a folder (by filename).
    """
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
    return sorted([p for p in folder.iterdir() if p.suffix.lower() in exts and p.is_file()])


def simple_singular(word: str) -> str:
    """
    Very naive singularization helper for simple plural forms.
    """
    if word.endswith('ies'):
        return word[:-3] + 'y'
    if word.endswith('sses') or word.endswith('shes') or word.endswith('ches'):
        return word[:-2]
    if word.endswith('es') and len(word) > 3:
        return word[:-2]
    if word.endswith('s') and len(word) > 2:
        return word[:-1]
    return word


def load_imagenet_labels_from_torch(weights_enum):
    """Return the 1000 ImageNet label strings from a torchvision Weights enum, or None."""
    if weights_enum is None:
        return None
    try:
        cats = weights_enum.meta.get("categories")
    except Exception:
        return None
    if cats and len(cats) == 1000:
        return list(cats)
    return None


def download_imagenet_labels():
    """Download the canonical ImageNet label list used in PyTorch examples (1000 lines) or None."""
    try:
        with urllib_request.urlopen(IMAGENET_LABELS_URL, timeout=15) as resp:
            text = resp.read().decode("utf-8")
        labels = [l.strip() for l in text.splitlines() if l.strip()]
        return labels if len(labels) == 1000 else None
    except Exception:
        return None


_WEIGHTS_ENUM_NAMES = {
    "resnet18": "ResNet18_Weights", "resnet34": "ResNet34_Weights", "resnet50": "ResNet50_Weights",
    "resnet101": "ResNet101_Weights", "resnet152": "ResNet152_Weights",
}


def load_imagenet_labels(model_name="resnet50"):
    """
    Obtain the 1000 human-readable ImageNet labels:
      1) torchvision weights metadata (offline, no weight download needed)
      2) download of the canonical list
      3) None if both fail
    """
    try:
        enum_cls = getattr(torchvision.models, _WEIGHTS_ENUM_NAMES.get(model_name.lower(), "ResNet50_Weights"))
        labels = load_imagenet_labels_from_torch(enum_cls.DEFAULT)
        if labels:
            return labels
    except Exception:
        pass
    return download_imagenet_labels()


def load_pretrained_resnet(name: str = "resnet50", device='cpu'):
    """
    Instantiate a torchvision ResNet with ImageNet weights.
    Returns (model, preprocess, weights_enum). preprocess = the transforms that belong to the
    weights (resize 232/256 -> center crop 224 -> tensor -> ImageNet mean/std).
    Falls back to an untrained network + standard ImageNet preprocessing if weights cannot be loaded.
    """
    name = name.lower()
    if name not in ("resnet18", "resnet34", "resnet50", "resnet101", "resnet152"):
        raise ValueError(f"Unsupported model '{name}'. Choose one of resnet18/34/50/101/152")
    model_fn = getattr(torchvision.models, name)

    try:
        weights_cls = getattr(torchvision.models, _WEIGHTS_ENUM_NAMES[name])
        weights_enum = weights_cls.DEFAULT
        model = model_fn(weights=weights_enum).to(device)
        preprocess = weights_enum.transforms()
    except Exception as e:
        print(f"WARNING: could not load pretrained weights ({e}); using an untrained {name}.")
        model = model_fn(weights=None).to(device)
        preprocess = torchvision.transforms.Compose([
            torchvision.transforms.Resize(256),
            torchvision.transforms.CenterCrop(224),
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        weights_enum = None

    model.eval()
    return model, preprocess, weights_enum


def model_summary(model: nn.Module):
    """Dictionary of architecture statistics (layer counts, filters per stage, parameters)."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    convs = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Conv2d)]
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
    with_params = [m for m in model.modules()
                   if len(list(m.children())) == 0 and any(True for _ in m.parameters(recurse=False))]
    downsample_convs = [n for n, _ in convs if "downsample" in n]
    main_path_convs = [n for n, _ in convs if "downsample" not in n]

    # per-stage information (layer1..layer4)
    stages = {}
    for stage_name in ("layer1", "layer2", "layer3", "layer4"):
        stage = getattr(model, stage_name, None)
        if stage is None:
            continue
        blocks = list(stage.children())
        first = blocks[0]
        block_convs = [m for n, m in first.named_children() if isinstance(m, nn.Conv2d)]
        stages[stage_name] = {
            "blocks": len(blocks),
            "block_type": type(first).__name__,
            "conv_kernels": [f"{c.kernel_size[0]}x{c.kernel_size[1]}" for c in block_convs],
            "conv_filters": [c.out_channels for c in block_convs],
            "output_channels": block_convs[-1].out_channels,
            "first_block_stride": max(c.stride[0] for c in block_convs),
        }

    summary = {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "conv_layers_count": len(convs),
        "main_path_conv_count": len(main_path_convs),
        "downsample_conv_count": len(downsample_convs),
        "conv_out_channels": [m.out_channels for _, m in convs],
        "batchnorm_count": len(bns),
        "linear_layers_count": len(linears),
        "weighted_depth": len(main_path_convs) + len(linears),   # the "50" in ResNet-50
        "layers_with_params_count": len(with_params),
        "stem": {
            "conv1": f"{model.conv1.kernel_size[0]}x{model.conv1.kernel_size[1]}, "
                     f"{model.conv1.out_channels} filters, stride {model.conv1.stride[0]}",
            "maxpool": f"{model.maxpool.kernel_size}x{model.maxpool.kernel_size}, stride {model.maxpool.stride}",
        } if hasattr(model, "conv1") else {},
        "stages": stages,
        "pooling_head": type(getattr(model, "avgpool", nn.Identity())).__name__,
        "fc": f"{model.fc.in_features} -> {model.fc.out_features}" if hasattr(model, "fc") else "",
        "top_level_modules": [type(m).__name__ for m in model.children()],
    }
    return summary


def print_model_info(name: str, summary: dict, labels):
    """Print model architecture information and label availability."""
    print("=" * 80)
    print(f"Model: {name}  (torchvision ResNet, ImageNet-1k pretrained weights)")
    print(f"Top-level modules: {summary.get('top_level_modules')}")
    print(f"Depth (conv layers on the main path + fc): {summary.get('weighted_depth')}")
    print(f"All Conv2d layers: {summary.get('conv_layers_count')} "
          f"({summary.get('main_path_conv_count')} main path + {summary.get('downsample_conv_count')} "
          f"1x1 projection shortcuts)")
    print(f"BatchNorm2d layers: {summary.get('batchnorm_count')}   Linear layers: {summary.get('linear_layers_count')}")
    print(f"Layers with parameters (conv+bn+fc): {summary.get('layers_with_params_count')}")
    stem = summary.get("stem", {})
    if stem:
        print(f"Stem: conv1 {stem['conv1']} -> BN -> ReLU -> maxpool {stem['maxpool']}")
    for sname, s in summary.get("stages", {}).items():
        print(f"  {sname}: {s['blocks']} x {s['block_type']}  kernels={s['conv_kernels']}  "
              f"filters={s['conv_filters']}  out={s['output_channels']}  stride={s['first_block_stride']}")
    print(f"Head: {summary.get('pooling_head')} (global average pooling) -> fc {summary.get('fc')}")
    print(f"Total parameters: {summary.get('total_params'):,}")
    print(f"Trainable parameters: {summary.get('trainable_params'):,}")
    print("Components beyond a plain CNN:")
    print("  - residual (skip) connections: each block outputs F(x) + x, so gradients flow through the identity path")
    print("  - bottleneck blocks (1x1 reduce -> 3x3 -> 1x1 expand x4) in ResNet-50/101/152")
    print("  - 1x1 projection shortcuts (downsample) when the shape changes between stages")
    print("  - batch normalization after every convolution")
    print("  - downsampling with stride-2 convolutions instead of pooling inside the stages")
    print("  - global average pooling instead of large fully connected layers")
    if labels is not None:
        print(f"ImageNet label count available: {len(labels)}")
    else:
        print("No ImageNet label metadata available locally and download failed; predictions will be class indices.")
    print("=" * 80)


def resolve_label_strings_to_indices(labels_list, request):
    """
    Resolve a user-requested label (string or integer) to ImageNet indices using the provided labels_list.
    Returns a list of indices (possibly empty).
    """
    if labels_list is None:
        return []
    out = []
    if isinstance(request, int):
        if 0 <= request < len(labels_list):
            out.append(request)
        return out
    req_norm = normalize_text(str(request))
    for i, lab in enumerate(labels_list):
        lab_norm = normalize_text(lab)
        if lab_norm == req_norm:
            out.append(i)
    # substring fallback
    if not out:
        for i, lab in enumerate(labels_list):
            lab_norm = normalize_text(lab)
            if req_norm in lab_norm or lab_norm in req_norm:
                out.append(i)
    return out


def build_mapping_naive(folder_names, imagenet_labels, fuzzy_threshold=0.65, verbose=False):
    """
    The ORIGINAL string-matching heuristics from the skeleton (kept for comparison):
    normalized exact match -> substring/token match -> fuzzy match.
    Substring matching produces many false matches (see report).
    """
    mapping = {}
    label_norms = [normalize_text(l) for l in imagenet_labels] if imagenet_labels else []
    for folder in folder_names:
        candidates = set()
        f_norm = normalize_text(folder)
        f_sing = simple_singular(f_norm)
        if imagenet_labels:
            for idx, ln in enumerate(label_norms):
                if ln == f_norm or ln == f_sing:
                    candidates.add(idx)
            if not candidates:
                f_tokens = set(f_norm.split())
                for idx, ln in enumerate(label_norms):
                    ln_tokens = set(ln.split())
                    if f_norm in ln or ln in f_norm:
                        candidates.add(idx)
                    elif f_tokens & ln_tokens:
                        candidates.add(idx)
            if not candidates:
                best_score, best_idx = 0.0, None
                for idx, ln in enumerate(label_norms):
                    score = fuzzy_similarity(f_norm, ln)
                    if score > best_score:
                        best_score, best_idx = score, idx
                if best_score >= fuzzy_threshold and best_idx is not None:
                    candidates.add(best_idx)
        mapping[folder] = candidates
        if verbose:
            print(f"[naive] '{folder}': {[imagenet_labels[i] for i in sorted(candidates)][:6]}")
    return mapping


def build_mapping_from_folders_to_imagenet(folder_names, imagenet_labels, fuzzy_threshold=0.65, verbose=False):
    """
    Return dict: folder_name -> set(ImageNet indices).
      1) folders in CURATED_SYNONYMS use the hand-checked label list (empty set = not in ImageNet-1k)
      2) other folders: whole-word match of the (singularised) folder name against label words,
         e.g. 'eagle' -> 'bald eagle' but NOT 'beagle'; 'bat' does NOT match 'bathtub'
      3) last resort: fuzzy match, only for near-identical spellings (>= max(0.85, fuzzy_threshold))
    """
    mapping = {}
    if not imagenet_labels:
        return {f: set() for f in folder_names}
    label_norms = [normalize_text(l) for l in imagenet_labels]
    exact_index = {ln: i for i, ln in enumerate(label_norms)}
    for folder in folder_names:
        f_norm = normalize_text(folder)
        f_sing = simple_singular(f_norm)
        candidates = set()

        if f_norm in CURATED_SYNONYMS:
            for item in CURATED_SYNONYMS[f_norm]:
                if isinstance(item, int):
                    candidates.add(item)
                else:
                    idx = exact_index.get(normalize_text(item))
                    if idx is not None:
                        candidates.add(idx)
                    elif verbose:
                        print(f"  warning: curated label '{item}' for '{folder}' not found in label list")
        else:
            for idx, ln in enumerate(label_norms):
                words = ln.split()
                if ln in (f_norm, f_sing) or f_norm in words or f_sing in words:
                    candidates.add(idx)
            if not candidates:
                strict = max(0.85, fuzzy_threshold)
                best = max(range(len(label_norms)), key=lambda i: fuzzy_similarity(f_norm, label_norms[i]))
                if fuzzy_similarity(f_norm, label_norms[best]) >= strict:
                    candidates.add(best)

        mapping[folder] = candidates
        if verbose:
            print(f"Mapping for '{folder}': {len(candidates)} candidates "
                  f"(sample: {[imagenet_labels[i] for i in sorted(candidates)][:5]})")
    return mapping


def predict_image(model, preprocess, image_path: Path, device='cpu'):
    """Run a forward pass on one image and return (pred_idx, prob)."""
    img = Image.open(image_path).convert("RGB")
    inp = preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(inp)
        probs = torch.nn.functional.softmax(out, dim=1)
        top_prob, top_idx = torch.topk(probs, k=1, dim=1)
    return int(top_idx[0, 0].item()), float(top_prob[0, 0].item())


class _ImageListDataset(torch.utils.data.Dataset):
    def __init__(self, items, preprocess):
        self.items, self.preprocess = items, preprocess

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, _ = self.items[i]
        return self.preprocess(Image.open(path).convert("RGB")), i


def predict_batched(model, preprocess, items, device, batch_size=32, num_workers=0, k=5):
    """Batched inference over [(path, label)] -> list of (top-k indices, top-k probs)."""
    loader = torch.utils.data.DataLoader(_ImageListDataset(items, preprocess), batch_size=batch_size,
                                         shuffle=False, num_workers=num_workers)
    results = [None] * len(items)
    with torch.no_grad():
        for x, idx in tqdm(loader, desc="Classifying", unit="batch"):
            probs = torch.softmax(model(x.to(device)), dim=1)
            top_p, top_i = probs.topk(k, dim=1)
            for j, i in enumerate(idx.tolist()):
                results[i] = (top_i[j].tolist(), top_p[j].tolist())
    return results


def _text_match(true_label, pred_label):
    """Fallback for folders with no mapping: whole-word match of folder name in predicted label."""
    t, p = normalize_text(true_label), normalize_text(pred_label)
    return t == p or t in p.split() or simple_singular(t) in p.split()


def main(args):
    """
    Load model + labels, build the folder -> ImageNet mapping, classify every image, print
    accuracy / timing / per-class results, save the model state_dict and a results JSON.
    """
    data_dir = Path(args.data_dir).expanduser()
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory {data_dir} does not exist")

    if torch.cuda.is_available() and not args.force_cpu:
        device = 'cuda'
    elif torch.backends.mps.is_available() and not args.force_cpu:
        device = 'mps'
    else:
        device = 'cpu'
    print(f"Using device: {device}")

    model, preprocess, weights_enum = load_pretrained_resnet(args.model, device=device)
    print(f"Weights: {weights_enum}  |  preprocessing: {preprocess}")
    imagenet_labels = load_imagenet_labels_from_torch(weights_enum) or load_imagenet_labels(args.model)
    if imagenet_labels is None:
        print("Warning: Could not obtain ImageNet labels. Provide --label-map to map folders to indices or enable internet so labels can be downloaded.")
    summary = model_summary(model)
    print_model_info(args.model, summary, imagenet_labels)

    # gather classes
    class_folders = [p for p in sorted(data_dir.iterdir()) if p.is_dir()]
    if not class_folders:
        raise RuntimeError(f"No subfolders found in {data_dir}. Each class should be in its own folder with images.")
    folder_names = [p.name for p in class_folders]

    # Optional user-provided mapping file (JSON): {"folder": ["imagenet label", 123, ...]}
    user_map_indices = {}
    if args.label_map:
        lm_path = Path(args.label_map)
        if not lm_path.exists():
            raise FileNotFoundError(f"Label map file {lm_path} not found")
        with open(lm_path, "r", encoding="utf-8") as f:
            user_map = json.load(f)
        print(f"Loaded user label map with {len(user_map)} entries.")
        for k, v in user_map.items():
            vals = v if isinstance(v, list) else [v]
            idxs = set()
            for item in vals:
                if isinstance(item, int):
                    idxs.add(item)
                elif imagenet_labels:
                    idxs.update(resolve_label_strings_to_indices(imagenet_labels, item))
            user_map_indices[k] = idxs

    if imagenet_labels:
        if args.mapping == "naive":
            auto_map = build_mapping_naive(folder_names, imagenet_labels, args.fuzzy_threshold, args.verbose)
        else:
            auto_map = build_mapping_from_folders_to_imagenet(folder_names, imagenet_labels,
                                                              fuzzy_threshold=args.fuzzy_threshold,
                                                              verbose=args.verbose)
    else:
        auto_map = {}

    final_map = {f: (user_map_indices.get(f) or auto_map.get(f, set())) for f in folder_names}
    unmapped = [f for f in folder_names if not final_map[f]]

    print("=" * 80)
    print(f"Folder -> ImageNet label mapping ({args.mapping}); showing up to 4 labels per folder:")
    for f in folder_names:
        idxs = sorted(final_map.get(f, set()))
        sample = [imagenet_labels[i] for i in idxs[:4]] if imagenet_labels and idxs else []
        print(f"  {f:<15}: {len(idxs):3d} indices -> {sample}{' ...' if len(idxs) > 4 else ''}")
    print(f"Folders with NO ImageNet-1k class ({len(unmapped)}): {unmapped}")
    print("=" * 80)

    # collect all (image_path, true_label) pairs
    items, per_class_counts = [], {}
    for cf in class_folders:
        imgs = list_image_files(cf)
        items.extend((im, cf.name) for im in imgs)
        per_class_counts[cf.name] = len(imgs)
    total_images = len(items)
    if total_images == 0:
        raise RuntimeError("Found 0 images in dataset. Check that images are .jpg/.png etc.")

    print(f"Found {len(folder_names)} classes and {total_images} images.")
    print("Beginning classification...")

    t_start = time.time()
    preds = predict_batched(model, preprocess, items, device, batch_size=args.batch_size,
                            num_workers=args.workers)
    if device == "cuda":
        torch.cuda.synchronize()
    total_time = time.time() - t_start

    correct = top5_correct = 0
    correct_mappable = n_mappable = 0
    per_class_correct = defaultdict(int)
    confusions = defaultdict(Counter)
    for (img_path, true_label), (top_i, top_p) in zip(items, preds):
        pred_idx, prob = top_i[0], top_p[0]
        pred_label = imagenet_labels[pred_idx] if imagenet_labels else str(pred_idx)
        mapped = final_map.get(true_label, set())
        if mapped:
            matched = pred_idx in mapped
            matched5 = any(i in mapped for i in top_i)
            n_mappable += 1
            correct_mappable += matched
        else:
            matched = _text_match(true_label, pred_label)
            matched5 = any(_text_match(true_label, imagenet_labels[i]) for i in top_i) if imagenet_labels else matched
        correct += matched
        top5_correct += matched5
        if matched:
            per_class_correct[true_label] += 1
        else:
            confusions[true_label][pred_label] += 1
        if args.verbose:
            print(f"{true_label}/{img_path.name} -> '{pred_label}' p={prob:.3f} matched={matched}")

    accuracy = correct / total_images * 100.0
    print("\n" + "=" * 80)
    print(f"Model                    : {args.model}  (mapping: {args.mapping})")
    print(f"Total images classified  : {total_images}")
    print(f"Correct predictions      : {correct}")
    print(f"Overall top-1 accuracy   : {accuracy:.2f}%")
    print(f"Overall top-5 accuracy   : {top5_correct / total_images * 100:.2f}%")
    if n_mappable:
        print(f"Top-1 accuracy on the {len(folder_names) - len(unmapped)} classes that exist in ImageNet-1k "
              f"({n_mappable} images): {correct_mappable / n_mappable * 100:.2f}%")
    print(f"Total classification time: {total_time:.2f} seconds")
    print(f"Avg time / image         : {total_time / total_images * 1000:.2f} ms")
    print("=" * 80)
    print("Per-class summary (class : correct / total -> accuracy | most common wrong prediction):")
    per_class = {}
    for cls in sorted(per_class_counts):
        c, tot = per_class_correct.get(cls, 0), per_class_counts[cls]
        acc = c / tot * 100.0 if tot else 0.0
        top_wrong = confusions[cls].most_common(1)
        wrong = f"'{top_wrong[0][0]}' x{top_wrong[0][1]}" if top_wrong else "-"
        per_class[cls] = {"correct": c, "total": tot, "accuracy": round(acc, 2),
                          "in_imagenet": bool(final_map.get(cls)), "most_common_wrong": wrong}
        print(f"  {cls:<15}: {c:3d} / {tot:3d} -> {acc:6.2f}% | {wrong}")
    print("=" * 80)

    # save model weights (the configured pretrained network) for submission / unit tests
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(state, args.save)
    print(f"Saved model state_dict to {args.save}")

    if args.results_json:
        os.makedirs(os.path.dirname(args.results_json) or ".", exist_ok=True)
        with open(args.results_json, "w", encoding="utf-8") as fh:
            json.dump({
                "model": args.model, "mapping": args.mapping, "device": device,
                "total_images": total_images, "correct": correct,
                "top1_accuracy": round(accuracy, 2),
                "top5_accuracy": round(top5_correct / total_images * 100, 2),
                "top1_accuracy_imagenet_classes": round(correct_mappable / n_mappable * 100, 2) if n_mappable else None,
                "classification_time_s": round(total_time, 2),
                "unmapped_folders": unmapped,
                "label_mapping": {f: [imagenet_labels[i] for i in sorted(v)] for f, v in final_map.items()} if imagenet_labels else {},
                "per_class": per_class,
            }, fh, indent=2)
        print(f"Saved results to {args.results_json}")
    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classify images in folder structure using pretrained ResNet (ImageNet weights).")
    parser.add_argument("--data-dir", type=str, default="../datasets/animals", help="Path to dataset root (folders of classes)")
    parser.add_argument("--model", type=str, default="resnet50", help="ResNet variant: resnet18, resnet34, resnet50, resnet101, resnet152")
    parser.add_argument("--mapping", choices=["curated", "naive"], default="curated",
                        help="folder->ImageNet mapping strategy (curated synonyms vs. original string heuristics)")
    parser.add_argument("--fuzzy-threshold", type=float, default=0.65, help="Fuzzy match threshold (0-1).")
    parser.add_argument("--label-map", type=str, default="", help="Optional JSON file mapping folder names to ImageNet labels/indices.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0, help="DataLoader worker processes (use 2 on Colab)")
    parser.add_argument("--save", type=str, default="animal_classifier.pth")
    parser.add_argument("--results-json", type=str, default="", help="Optional path to write metrics as JSON")
    parser.add_argument("--verbose", action="store_true", help="Print each prediction (verbose).")
    parser.add_argument("--force-cpu", action="store_true", help="Force CPU even if CUDA/MPS available.")
    args = parser.parse_args()
    main(args)
