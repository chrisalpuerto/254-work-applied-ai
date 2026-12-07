"""
object_detection.py  (CPSC 254 - Assignment 5, Part 4)

Detect the objects in datasets/objects/objects.jpg with a pretrained YOLOv5 model
(COCO, 80 classes) loaded from PyTorch Hub, print the ground-truth labels, the predicted
labels with confidences, the bounding boxes, and save/show the image with boxes drawn.

Usage:
    python object_detection.py                              # yolov5s, conf 0.25
    python object_detection.py --model yolov5x --conf 0.4
    python object_detection.py --no-show --save ../results/objects_detected.jpg
"""

import argparse
import warnings
import torch
import cv2
from PIL import Image
import numpy as np
import os
import sys
import contextlib
import tempfile

# Ground truth for datasets/objects/objects.jpg (COCO class names): a woman holding a cat and a dog
GROUND_TRUTH = {"objects.jpg": ["cat", "person", "dog"]}

# ==============================================================
# Hard-silence context: captures even subprocess output
# ==============================================================

@contextlib.contextmanager
def hard_silence():
    """
    Suppress *all* output (stdout/stderr) including from subprocesses,
    torch.hub, and pip. Works on Windows, macOS, Linux.
    """
    # Save original file descriptors
    sys_stdout = sys.stdout
    sys_stderr = sys.stderr

    # Open a null device to redirect everything
    devnull = open(os.devnull, 'w')

    # Duplicate file descriptors for stdout and stderr
    fd_stdout = os.dup(1)
    fd_stderr = os.dup(2)

    try:
        # Redirect Python-level output
        sys.stdout = devnull
        sys.stderr = devnull

        # Redirect OS-level file descriptors (for subprocesses)
        os.dup2(devnull.fileno(), 1)
        os.dup2(devnull.fileno(), 2)

        # Suppress pip logging completely
        os.environ['PIP_DISABLE_PIP_VERSION_CHECK'] = '1'
        os.environ['PIP_NO_WARN_SCRIPT_LOCATION'] = '0'
        os.environ['PYTHONWARNINGS'] = 'ignore'

        yield
    finally:
        # Restore Python-level stdout/stderr
        sys.stdout = sys_stdout
        sys.stderr = sys_stderr

        # Restore OS-level file descriptors
        os.dup2(fd_stdout, 1)
        os.dup2(fd_stderr, 2)

        os.close(fd_stdout)
        os.close(fd_stderr)
        devnull.close()


# ==============================================================
# Model loading (now fully silent)
# ==============================================================

def load_model(model_name='yolov5s', force_reload=False):
    """
    Load a YOLOv5 model quietly from Ultralytics or local cache.
    No console noise at all (pip / torch suppressed).
    """
    try:
        with hard_silence():
            model = torch.hub.load(
                'ultralytics/yolov5',
                model_name,
                force_reload=force_reload,
                trust_repo=True,      # skip the interactive "trust this repo?" prompt (hidden by hard_silence)
                verbose=False
            )
    except Exception:
        with hard_silence():
            model = torch.hub.load(
                'ultralytics_yolov5_master',
                model_name,
                source='local',
                verbose=False
            )
    return model


# ==============================================================
# Core detection pipeline
# ==============================================================

def load_image(image_path):
    """Load an image using PIL."""
    return Image.open(image_path)


def perform_inference(model, image):
    """Run inference on the input image using the given YOLOv5 model."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model(image)


def extract_predictions(results):
    """
    Extract object detection results as a pandas DataFrame.
    Prints only object names and confidences (clean output).
    """
    df = results.pandas().xyxy[0]
    if not df.empty:
        print("\n✅ Objects detected:")
        for _, row in df.iterrows():
            print(f" - {row['name']}: {row['confidence']:.2f}")
    else:
        print("\n⚠️ No objects detected.")
    return df


def convert_to_opencv(image):
    """Convert a PIL Image to an OpenCV-compatible BGR numpy array."""
    img_cv = np.array(image)
    return cv2.cvtColor(img_cv, cv2.COLOR_RGB2BGR)


def draw_bounding_boxes(image_cv, predictions):
    """Draw bounding boxes and labels on the image using OpenCV."""
    if predictions.empty:
        return image_cv

    out = image_cv.copy()
    palette = [(0, 200, 0), (255, 128, 0), (0, 128, 255), (200, 0, 200), (0, 200, 200)]
    for i, (_, row) in enumerate(predictions.iterrows()):
        x1, y1, x2, y2 = (int(round(row[c])) for c in ('xmin', 'ymin', 'xmax', 'ymax'))
        color = palette[i % len(palette)]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"{row['name']} {row['confidence']:.2f}"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        ty = max(y1, th + base + 4)                      # keep the label inside the image
        cv2.rectangle(out, (x1, ty - th - base - 4), (x1 + tw + 4, ty), color, -1)
        cv2.putText(out, label, (x1 + 2, ty - base - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return out


def display_with_opencv(image_cv, window_name='Detected Objects'):
    """Display an image with OpenCV until a key is pressed (falls back gracefully when headless, e.g. Colab)."""
    try:
        from google.colab.patches import cv2_imshow  # type: ignore
        cv2_imshow(image_cv)
        return
    except ImportError:
        pass
    try:
        cv2.imshow(window_name, image_cv)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except cv2.error as e:
        print(f"(no display available: {e.__class__.__name__}; see the saved image instead)")


# ==============================================================
# New: print_bounding_boxes
# ==============================================================

def print_bounding_boxes(predictions):
    """
    Print bounding box coordinates for each detection.

    Expected input: a pandas DataFrame with columns ['xmin','ymin','xmax','ymax','name','confidence'].
    Output format (one line per detection):
      <label>: <xmin>,<ymin>,<xmax>,<ymax> (conf=<confidence>)
    """
    # If empty or None, still produce a clear message
    if predictions is None or getattr(predictions, "empty", True):
        print("\n⚠️ No bounding boxes to print.")
        return

    print("\n📦 Bounding boxes:")
    for _, row in predictions.iterrows():
        try:
            # TODO: Get the coordinates, label, and confidence from the row
            x1 = int(round(row['xmin']))
            y1 = int(round(row['ymin']))
            x2 = int(round(row['xmax']))
            y2 = int(round(row['ymax']))
            label = row['name']
            conf = float(row['confidence'])
            print(f"{label}: {x1},{y1},{x2},{y2} (conf={conf:.2f})")
        except Exception:
            # Fallback: print the raw row if formatting fails
            print(f"{row.to_dict()}")


# ==============================================================
# Main pipeline
# ==============================================================

def print_ground_truth_and_predictions(img_path, predictions):
    """Print the actual object names, the predicted names, and which ones were missed / extra."""
    truth = GROUND_TRUTH.get(os.path.basename(str(img_path)))
    predicted = list(predictions['name']) if predictions is not None and not predictions.empty else []
    print("\n🏷️ Ground-truth objects (actual):", truth if truth is not None else "unknown for this image")
    print("🤖 Predicted objects (YOLO):    ", predicted)
    if truth is not None:
        remaining = list(predicted)
        found = []
        for t in truth:
            if t in remaining:
                remaining.remove(t)
                found.append(t)
        missing = [t for t in truth if t not in found]
        print(f"📊 Correctly detected {len(found)}/{len(truth)}; missing: {missing or 'none'}; "
              f"extra detections: {remaining or 'none'}")


def run_object_detection(img_path='objects.jpg', model_name='yolov5s', conf=0.25, show=True, save_path=None):
    """Main pipeline to perform object detection."""
    print("🔍 Loading model...")
    model = load_model(model_name)
    if hasattr(model, 'conf'):
        model.conf = conf               # confidence threshold used by YOLOv5's NMS

    print("🖼️ Loading image...")
    img = load_image(img_path).convert("RGB")
    print(f"   {img_path}: {img.size[0]}x{img.size[1]} px")

    print("🚀 Performing object detection...")
    results = perform_inference(model, img)

    predictions = extract_predictions(results)

    print_ground_truth_and_predictions(img_path, predictions)

    # Print bounding boxes (newly added feature)
    print_bounding_boxes(predictions)

    img_cv = convert_to_opencv(img)
    img_with_boxes = draw_bounding_boxes(img_cv, predictions)
    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        cv2.imwrite(save_path, img_with_boxes)
        print(f"\n💾 Saved annotated image to {save_path}")
    if show:
        display_with_opencv(img_with_boxes)
    return predictions


# ==============================================================
# Entry point
# ==============================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="YOLOv5 object detection")
    parser.add_argument('--image', default='../datasets/objects/objects.jpg')
    parser.add_argument('--model', default='yolov5s', help='yolov5n/s/m/l/x')
    parser.add_argument('--conf', type=float, default=0.25, help='confidence threshold')
    parser.add_argument('--save', default='objects_detected.jpg', help='where to save the annotated image ("" = do not save)')
    parser.add_argument('--no-show', action='store_true', help='do not open a window')
    args = parser.parse_args()
    run_object_detection(args.image, args.model, conf=args.conf, show=not args.no_show, save_path=args.save or None)
