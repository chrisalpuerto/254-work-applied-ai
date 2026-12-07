# HW5 – Computer Vision

Assignment: `docs/Assignment5_ComputerVision.pdf` · Report draft: `docs/report.md` · Colab runner: `colab/hw5_colab.ipynb`

## Setup
```bash
cd hw5
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
brew install tesseract            # Part 2a
# Part 2b needs OPENAI_API_KEY (Nautilus token) in cpsc254/.env
```

## Run (always from `vision_cpsc254/skeleton/`)
```bash
cd vision_cpsc254/skeleton
PY=../../.venv/bin/python
$PY digit_cnn.py                         # 1a baseline (98.89 %)
$PY improved_digit_cnn.py                # 1a improved -> improved_digit_cnn.pth (99.62 %)
$PY predict_my_digits.py                 # 1b provided digits (4/4)
$PY predict_my_digits.py --dir ../my_digits --save-preprocessed ../results/preprocessed_my_digits
$PY digit_preprocessing_ablation.py      # 1b why preprocessing matters
$PY text_extraction.py                   # 2a -> shopping_summary.csv + extracted_receipt_contents.txt
$PY receipt_eval.py                      # 2a score vs. true_receipt_contents.txt
$PY llm_ocr_rag.py --extract [--mode rag|no-rag|leave-one-out]   # 2b
$PY llm_ocr_rag.py --ocr-receipt 5.jpg "List all purchased items with prices."
$PY animal_classifier.py --results-json ../results/animal_resnet50_curated.json   # 3 -> animal_classifier.pth
$PY object_detection.py --save ../results/objects_detected.jpg                    # 4
$PY -m pytest ../tests -q                # 22 tests
```
Logs / metrics / images of every run are in `vision_cpsc254/results/`.
