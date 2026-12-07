# CPSC 254 – Assignment 5: Computer Vision – Report

**Team member(s):** Christopher Alpuerto  <!-- TODO: add teammates if any -->
**Contribution:** <!-- TODO: "Individual submission" or "equal contribution" / percentages -->

All programs live in `vision_cpsc254/skeleton/` and are run from that folder (the provided unit
tests import them from there and expect the `.pth` files there). Every number in this report comes
from the logs in `vision_cpsc254/results/`. Hardware: Apple M5 laptop (PyTorch 2.15 on the MPS GPU;
Tesseract 5 via Homebrew). `colab/hw5_colab.ipynb` re-runs everything on a Colab GPU.

**Unit tests:** `python -m pytest ../tests -q` → **22 passed, 4 subtests passed** (all five test files).

> Screenshots to insert (marked 📷 below): take them of the terminal output of each command or
> copy the corresponding text files from `results/`.

---

## 1. Simple Deep Learning Exercise using CNNs (35 pts)

### (a) Improving image-classification performance

**Baseline (`digit_cnn.py`).** One convolution block and two fully connected layers:
`Conv2d(1→10, 5×5) → ReLU → MaxPool(2) → flatten (10·12·12 = 1440) → Linear(1440→128) → ReLU → Linear(128→10)`,
185,998 parameters, SGD (lr 0.01, momentum 0.9), batch 100, 10 epochs, inputs normalised with (0.5, 0.5).
**Test accuracy: 98.89 %** 📷 `results/digit_cnn_baseline.txt`

**Improved model (`improved_digit_cnn.py`).**

| | Baseline | Improved |
|---|---|---|
| Conv blocks | 1 (10 filters, 5×5) | 3 (32 → 64 → 128 filters, 3×3, padding 1) |
| Batch normalisation | no | after every convolution |
| Pooling | 1 × MaxPool | MaxPool after each block (28→14→7→3) |
| Classifier | 1440→128→10 | 1152→128 → **Dropout(0.3)** → 10 |
| Parameters | 185,998 | 241,994 |
| Optimiser | SGD lr 0.01, momentum 0.9 | **Adam** lr 1e-3, weight decay 1e-4, **cosine LR decay** |
| Normalisation | (0.5, 0.5) | MNIST mean/std (0.1307, 0.3081) |
| Augmentation | none | random rotation ±10°, shift ±10 %, scale 0.9–1.1 (training set only) |
| Epochs / batch | 10 / 100 | 15 / 128, best epoch saved |
| **Test accuracy** | **98.89 %** | **99.62 %** |

📷 `results/improved_digit_cnn_train.txt`. Weights saved as `skeleton/improved_digit_cnn.pth`.

Ablation (same improved network, augmentation switched off, `--no-augment`):
**99.51 %**, training loss 0.0013 vs 0.0236 with augmentation (`results/improved_digit_cnn_no_augment.txt`).

| Configuration | Test accuracy | Errors / 10,000 |
|---|---:|---:|
| Baseline CNN | 98.89 % | 111 |
| Improved architecture + optimiser, no augmentation | 99.51 % | 49 |
| Improved architecture + optimiser + augmentation (final) | **99.62 %** | **38** |

Why each change helps:
- **Deeper stack of small 3×3 convolutions.** Three blocks build a feature hierarchy (strokes →
  parts such as loops and corners → whole digits). Each output unit sees a larger receptive field
  than one 5×5 layer can, with few parameters. Going from 1 to 3 blocks cut the errors by more than half (111 → 49).
- **Batch normalisation** keeps activations in a stable range, which allows a higher learning rate
  and faster, smoother convergence (above 99 % after 3 epochs).
- **Dropout + weight decay** regularise the classifier. Without augmentation the training loss
  falls to 0.0013 while test accuracy stalls, which is the start of overfitting.
- **Data augmentation** shows the network slightly rotated, shifted, and scaled digits. That fixes
  the remaining errors (49 → 38) and makes the model more robust on real handwriting (Part 1b).
- **Adam + cosine decay**: fast progress early, small steps at the end for a stable final epoch.
  The test accuracy of the last epochs is 99.55–99.62 %, so the result is not a lucky epoch.

### (b) Handwritten digit recognition (`predict_my_digits.py`)

The program loads `improved_digit_cnn.pth` (strict load, non-strict fallback with a warning),
converts each photo into an MNIST-style input, and prints `Prediction for <file>: <digit> (conf=…)`.

Preprocessing pipeline (`preprocess_to_mnist_array`):
1. read as **grayscale** (MNIST has 1 channel; RGB photos have 3)
2. **invert** if the background is light: MNIST is a *white digit on a black background*, while
   pen on paper is the opposite (decided from the median of the image border)
3. Gaussian blur + contrast stretch + **Otsu threshold**; small specks and blobs touching the image
   border (paper edge, shadows) are removed with connected components
4. **crop** to the digit's bounding box
5. **thicken thin pen strokes** (MNIST strokes are about 12 % of the digit height)
6. pad to a square, resize so the longer side is **20 px**, and place it in a **28×28** frame centred
   by **centre of mass**, exactly how MNIST was built
7. scale to [0, 1] and **normalise** with the training mean/std (0.1307, 0.3081)

Results on the provided images 📷 `python predict_my_digits.py`:

```
Prediction for digit2.jpg: 2 (conf=1.0000)
Prediction for digit4.jpg: 4 (conf=1.0000)
Prediction for digit6.jpg: 6 (conf=1.0000)
Prediction for digit8.jpg: 8 (conf=1.0000)
```
All 4 are correct (the 28×28 inputs the network sees are saved in `results/preprocessed_digits/`).

**My own handwritten digits.** I wrote the same four digits (2, 4, 6, 8) and ran
📷 `python predict_my_digits.py --dir ../my_digits --save-preprocessed ../results/preprocessed_my_digits`
(output in `results/predict_my_digits_own.txt`; the 28×28 inputs are in `results/preprocessed_my_digits/`):

```
Prediction for my2.png: 2 (conf=1.0000)
Prediction for my4.webp: 4 (conf=0.9995)
Prediction for my6.png: 8 (conf=0.8781)
Prediction for my8.png: 8 (conf=1.0000)
```

| Photo | True digit | Prediction | Confidence | Top-3 probabilities |
|---|---|---|---|---|
| my2.png | 2 | 2 ✅ | 1.000 | 2: 1.000, 1: 0.000, 7: 0.000 |
| my4.webp | 4 | 4 ✅ | 0.9995 | 4: 0.999, 9: 0.001, 7: 0.000 |
| my6.png | 6 | **8 ❌** | 0.878 | 8: 0.878, **6: 0.105**, 0: 0.010 |
| my8.png | 8 | 8 ✅ | 1.000 | 8: 1.000, 9: 0.000, 2: 0.000 |

**3 of 4 are correct**, compared with 4/4 on the provided `datasets/digits` images. All four
preprocessed images look like clean MNIST digits, so the error is not a preprocessing failure. My 6 is tall
and narrow, with a thick stroke, a closed lower loop, and a top that curls back toward the body. After the
20×20 box is fitted to the tall digit it becomes very thin, and the curled top looks like the upper loop of an 8.
The correct class is second at 10.5%. The open-top 4, which is harder than the closed 4 in the provided set,
was still recognised. Even the wrong answer has 88% confidence, which shows again that a softmax score is not a
reliable measure of correctness.

**Were the predictions correct, and what affects performance?** To measure the effect of
preprocessing, `digit_preprocessing_ablation.py` turns each provided digit into a simulated phone
photo (dark ink on light, unevenly lit paper with sensor noise) and classifies it with
(a) a naive pipeline (grayscale → resize the whole image to 28×28 → normalise) and (b) the full pipeline:

| Input | Naive pipeline | Full pipeline |
|---|---|---|
| provided images (white on black) | 4/4 | 4/4 |
| paper-style photos (dark on light) | **1/4** (predicts "8" for every digit, p = 1.00) | **4/4** |

(`results/digit_preprocessing_ablation.txt`.) The model is only reliable on inputs that look like
its training data. The main factors are:
- **Polarity / background colour.** Without inversion a light page becomes a bright 28×28 square;
  the network has never seen that, and it confidently answers "8". High softmax confidence does
  not mean the input is in-distribution.
- **RGB vs. grayscale, image size, and pixel range.** Photos are 3-channel, thousands of pixels wide
  and 0–255; MNIST is 1-channel, 28×28, normalised with a specific mean/std. All three must match.
- **Framing.** MNIST digits fill a 20×20 box centred by centre of mass. A small digit in a big photo
  becomes a few pixels after resizing, and an off-centre digit is shifted.
- **Stroke width, lighting, shadows, paper texture, and handwriting style** (e.g. a crossed 7 or an open 4).

Improvements: the preprocessing above; stronger augmentation during training (elastic distortions,
stroke-width changes, noise, blur, random inversion); fine-tuning on a few labelled photos of my own
handwriting; or training on a more varied dataset such as EMNIST.

---

## 2. Text Extraction from Images (25 pts)

### (a) OCR with Tesseract (`text_extraction.py`)

Pipeline for each receipt in `datasets/receipts`:
1. **Preprocess:** grayscale → **crop to the receipt paper** (largest bright region; removes the
   wood table, hand, and orange background that otherwise produced garbage tokens) → resize to 1200 px
   width (small receipts are upscaled so characters are about 30 px tall) → **deskew** (Hough lines) →
   blur → **adaptive threshold combined with Otsu** (handles shadows while keeping the paper clean) →
   morphological closing (joins broken dot-matrix strokes).
2. **OCR:** `pytesseract.image_to_data` (`--oem 3 --psm 6`) gives each word with its position and confidence.
3. **Lines:** words are grouped into text lines (Tesseract line ids, or vertical position when those are missing).
4. **Parse:** store name (known-store matching on letters only, so `WAL*MART` and `Walmart >|<` both
   become "Walmart"); for each line, the rightmost price-like token (≥ confidence threshold) is the
   price and the text to its left, without UPC codes and tax flags, is the item. Quantity/weight lines
   (`0.41 lb @ 1 lb /0.49  0.20`) attach their extended price to the previous line. Discounts, coupons
   and voided items (`5.88-`) are negative. Subtotal/tax/total/tender/change/card lines are skipped.
   OCR fixes include O→0, `$38` + `.68` → `$38.68`, and removal of junk such as `=—s«1.76` → 1.76.
5. **Output:** `shopping_summary.csv` (`store,item,amount`; one **Total** row per receipt = sum of
   the extracted amounts, plus a `Receipt_Total` row with the total printed on the receipt for
   comparison) and the raw OCR text `extracted_receipt_contents.txt` (input for Part 2b).

📷 `python text_extraction.py` and the CSV (`results/text_extraction_run.txt`).

**Evaluation against the hand transcription** (`receipt_eval.py`; an item counts as correct
when its price matches and its name is similar to a ground-truth item):

| Receipt | Store | Items correct | Extracted sum | Printed subtotal |
|---|---|---:|---:|---:|
| 0 | Walmart | 3/3 | 5.11 | 5.11 ✔ |
| 1 | Trader Joe's | 18/18 | 38.68 | 38.68 ✔ |
| 2 | Walmart | 4/4 | 46.44 | 46.44 ✔ |
| 3 | Walmart | 15/28 | 152.34 | 139.44 |
| 4 | Walmart | 24/26 | 93.67 | 93.62 |
| 5 | Walmart | 3/5 | 18.66 | 32.82 |
| 6 | Trader Joe's | 25/25 | 64.04 | 64.04 ✔ |
| **All** | | **92/109 (precision 0.86, recall 0.84, F1 0.85)** | | 4/7 exact |

Item *names* are matched exactly (after normalisation) for 77 % of the correct items; the rest have
small OCR misspellings (`FASHIUNED`, `AVOCADUGS`, `HNYMUD`).

**Why is it hard to reproduce the receipt exactly?**
- Receipts are **photos, not scans**: perspective, curl, creases (receipt 5), shadows, uneven light,
  and a background (wood grain, orange paper, a hand) that Tesseract reads as text.
- **Thermal / dot-matrix fonts** are faint and made of dots. On receipt 3, 5↔6, 2↔7 and 1↔4 are
  confused (`5.88` → `6.88`, `4.56` → `4.66`). Even the hand transcription needed a zoomed crop to
  tell `5.44` from `6.44`.
- **Layout is not plain text:** two columns (description and price) separated by wide gaps, UPC codes
  and tax flags in between, quantity lines that belong to the previous item, voided entries,
  discounts, and multi-line headers. Tesseract outputs words and lines with no notion of "item" or "price".
- **Abbreviations** (`HRI CL CHS`, `STKOBRLPLABL`) cannot be checked against a dictionary, so a wrong
  letter looks as plausible as a right one.
- **Every store prints differently** (Walmart: UPC + flags; Trader Joe's: `$` totals and `@` lines),
  so rule-based parsing becomes a growing list of special cases.

**Additional preprocessing that could help:** perspective correction (find the receipt's four
corners → `warpPerspective`), dewarping of curled paper, illumination correction (divide by a
heavily blurred background / morphological top-hat), CLAHE contrast enhancement, denoising
(`fastNlMeansDenoising`), super-resolution or larger upscaling for small text, dilation tuned to
dot-matrix fonts, cropping the item column before OCR, multi-pass OCR with several thresholds/PSMs
keeping the result whose item sum matches the printed subtotal, and Tesseract options such as a
character whitelist for the price column.

**Would I recommend Tesseract alone for a client who needs high accuracy?** No. Even with careful
preprocessing it got 4 of 7 receipts exactly right; on the faded and crumpled receipts it got about
half the items. For a high-accuracy product I would use:
- a **document-AI / receipt-specific model** (Google Document AI, AWS Textract AnalyzeExpense, Azure
  AI Document Intelligence prebuilt-receipt) or **layout-aware deep models** (PaddleOCR, docTR,
  LayoutLMv3, Donut) that output fields (merchant, line items, totals) instead of raw text;
- a **vision-language model** that reads the image and returns structured JSON;
- **validation rules**: Σ items = subtotal, subtotal + tax = total, item count = "# ITEMS SOLD",
  price format checks, with failed receipts flagged for **human review**;
- **LLM post-correction with domain knowledge** (product catalogues, past receipts), which is Part 2b.

### (b) RAG application for OCR (`llm_ocr_rag.py`)

**Step 1** – `skeleton/true_receipt_contents.txt`: all 7 receipts transcribed by hand (zoomed crops
for the small print). Check: every receipt's item sum equals its printed subtotal (`receipt_eval.py`, 7/7 OK).

**Step 2 – RAG pipeline**
- **Knowledge source:** `true_receipt_contents.txt`, split per receipt into chunks of about 700
  characters (150 overlap, line boundaries). Each chunk is prefixed with `[Reference receipt N.jpg | store]` → 15 chunks.
- **Embeddings:** `qwen3-embedding` (Nautilus). **Vector DB:** persistent **Chroma** collection
  (cosine distance) in `skeleton/chroma_receipts/`, reused unless the source file changes.
- **LLM:** **`gpt-oss`** on the **Nautilus** cluster (OpenAI-compatible API, temperature 0).
- **Retrieval:** the noisy OCR text of a receipt is the query; the top-4 chunks are returned.
- **Prompt:** the model first decides whether a reference is the *same* receipt and, if so, uses it
  to correct names/prices and recover missed items. Otherwise it may only fix obvious character
  confusions, without copying items from other receipts. It returns JSON
  (`store, matched_reference, items[name, price], subtotal, total`).

**Step 3** – `text_extraction.py` writes `extracted_receipt_contents.txt`.
`python llm_ocr_rag.py --extract` sends each receipt to the RAG application and scores the item list.
Free-form queries are also supported, e.g.
`python llm_ocr_rag.py --ocr-receipt 5.jpg "Identify and list all purchased items and prices on this receipt…"`.
📷 Screenshots: `results/rag_extraction_rag.txt` and `results/rag_queries.txt` (queries + answers).

**Step 4 – Did RAG improve accuracy?** Three configurations of the same LLM on the same OCR text,
plus the Tesseract parser:

| Method (gpt-oss, same OCR input) | Items correct / 109 | Precision | Recall | F1 | Receipts whose sum = subtotal |
|---|---:|---:|---:|---:|---:|
| Tesseract + rule-based parser (Part 2a) | 92 | 0.86 | 0.84 | 0.85 | 4/7 |
| LLM without RAG, prompt v1 | 89 | 0.83 | 0.82 | 0.82 | 3/7 |
| LLM without RAG, prompt v2 | 87 | 0.80 | 0.80 | 0.80 | 4/7 |
| LLM + RAG, prompt v1 | 105 | 1.00 | 0.96 | 0.98 | 4/7 |
| **LLM + RAG, prompt v2 (final)** | **109** | **1.00** | **1.00** | **1.00** | **7/7** |
| LLM + RAG, leave-one-out (own reference excluded), prompt v1 | 88 | 0.83 | 0.81 | 0.82 | 3/7 |

(`results/rag_extraction_*.txt/json`. The leave-one-out run with prompt v2 could not be completed
because the Nautilus endpoint kept dropping connections; rerun with
`python llm_ocr_rag.py --extract --mode leave-one-out`.)

**Query experiments.** Prompt v1 ("list the purchased items") gave 105/109 with RAG. The four
misses were interpretation errors, not OCR errors: the model left out "DISCOUNT GIVEN", treated the
two "GROCERY NON TAXABLE" department lines as non-items, and dropped one of two identical
"TJ'S HONEY NUT O'S CEREAL" lines. It also reported the printed subtotal ($38.68) next to its own
list that summed to $36.32, so it never checked its work. Prompt v2 adds three general rules (keep
repeated lines, department lines and discounts are entries, and the item sum must equal the
printed subtotal or the list must be re-checked). With them RAG reached 109/109. Free-form
queries (`results/rag_queries.txt`) also work. For example, for receipt 3 the model lists each line
the OCR got wrong with the correct value (`HARD/PROV/DC 9.68 → 2.68`, `HRI 12 U SG 6.88 → 5.88`,
`PEANUT BUTTR 6.44 → 5.44`, `SUBTOTAL 439.44 → 139.44`, …).

**Did RAG improve accuracy?** Yes, from 92/109 (Tesseract) to 109/109, with every receipt now
summing to its printed subtotal. The improvement is entirely on the hard receipts: receipt 3
(faded dot-matrix, 15 → 28 items), receipt 4 (24 → 26) and receipt 5 (crumpled, 3 → 5, where the
OCR had lost two lines completely).

**Why, and what role did the reference play?**
- Retrieval works: with the noisy OCR text as the query, the matching reference receipt is always
  the top hit for all 7 receipts (cosine distance 0.05–0.19, while the closest *other* receipt is at
  0.20–0.35 in the leave-one-out run), even though the OCR text is
  full of errors. Store numbers, addresses, UPC-like codes, and item words survive OCR well enough
  for the embedding to match.
- Given the correct transcription, the LLM's job becomes alignment rather than recognition: it
  matches each noisy OCR line to a reference line (`ARF THINBRST oz24Bi7109t2 9,72` ↔ `ABF THINBRST
  … 9.72`) and copies the right values. It can also recover lines the OCR never produced.
- **Without the right reference, the LLM does not help.** With no RAG (87–89/109) or with the
  receipt's own reference excluded (88/109), it is no better, and on some receipts worse, than the
  rule-based parser. The LLM cannot know that `6.88` should be `5.88`; it can only guess from
  context. It sometimes "corrects" values that were right (receipt 4: 19 correct vs 24 for the parser),
  and name accuracy drops (exact-name rate 0.61 vs 0.77). References from *other* receipts teach it
  only the layout, not the facts.
- **Caveat:** in this exercise the knowledge base contains the ground truth of the very receipts
  being processed, so the 100 % result shows that RAG retrieves and applies the right document,
  not that it can read unseen receipts better. In a real system the useful reference data would be
  a product catalogue (item codes → names/prices), store information, and previous receipts. Those
  would let the LLM fix names and prices of known products, plus arithmetic checks (sum of items = subtotal).

---

## 3. Image Classification with a pretrained ResNet (25 pts)

`animal_classifier.py` loads **ResNet-50** with torchvision's `ResNet50_Weights.IMAGENET1K_V2`
(ImageNet-1k, 80.9 % top-1 on ImageNet) and the matching preprocessing from `weights.transforms()`:
resize to 232, center crop 224, ImageNet mean/std. There is no retraining: the network predicts one
of the 1000 ImageNet classes, and a prediction counts as correct when that class belongs to the
image's folder (e.g. folder `dog` ← any of the 118 ImageNet dog breeds). The configured network is
saved as `skeleton/animal_classifier.pth` (state_dict, 102.5 MB).

**Architecture information printed by the program** 📷 `results/animal_resnet50_curated.txt`:

| Item | ResNet-50 |
|---|---|
| Depth | **50** weighted layers = 49 convolutions on the main path + 1 fully connected |
| All Conv2d layers | 53 (49 + 4 1×1 projection shortcuts) |
| BatchNorm layers | 53 · layers with parameters: 107 |
| Stem | 7×7 conv, 64 filters, stride 2 → BN → ReLU → 3×3 max-pool, stride 2 |
| Stage 1 (layer1) | 3 bottleneck blocks, filters 64-64-256, output 56×56×256 |
| Stage 2 (layer2) | 4 blocks, filters 128-128-512, stride 2 → 28×28×512 |
| Stage 3 (layer3) | 6 blocks, filters 256-256-1024, stride 2 → 14×14×1024 |
| Stage 4 (layer4) | 3 blocks, filters 512-512-2048, stride 2 → 7×7×2048 |
| Head | global average pooling → fc 2048 → 1000 |
| Parameters | 25,557,032 |

Components not covered in class:
- **Residual (skip) connections:** each block computes `ReLU(F(x) + x)`. The identity path lets
  gradients flow through 50+ layers and lets a block learn only a residual correction, which solves
  the "deeper network trains worse" (degradation) problem.
- **Bottleneck blocks:** 1×1 conv reduces the channels, a 3×3 conv works on the small tensor, and a
  1×1 conv expands them ×4. This is much cheaper than two 3×3 convs on 256+ channels.
- **Projection shortcuts:** a 1×1 stride-2 convolution on the skip path when the shape changes between stages.
- **Batch normalisation** after every convolution, and **stride-2 convolutions** instead of pooling inside the stages.
- **Global average pooling** instead of large fully connected layers (only 2 M of the 25.6 M weights are in the fc layer).

**Results** (5,400 images, 90 folders × 60):

| Model / folder→label mapping | Top-1 (all 90 folders) | Top-5 | Top-1 on folders that exist in ImageNet-1k | Time (5,400 imgs) |
|---|---:|---:|---:|---:|
| **ResNet-50, curated mapping (final)** | **65.57 %** | 70.87 % | **89.42 %** (66 folders) | 48.1 s (8.9 ms/img, M5 GPU) |
| ResNet-50, original naive string mapping | 50.28 % | 59.28 % | 55.18 % | 47.2 s |
| ResNet-18, curated mapping | 60.65 % | 67.94 % | 82.70 % (66 folders) | 29.4 s (5.4 ms/img) |

8 folders are perfect (100 %) and most are above 90 %. The weakest folders that do exist in ImageNet
are goat (15 %, predicted *ram* — ImageNet has only the wild ibex, no domestic goat), swan (15 %,
predicted *goose* — ImageNet only has *black swan*, so white swans look like geese), duck and owl (52 %),
and coyote (67 %, confused with *red wolf*).

### Discussion

**Problems / challenges.**
- The skeleton's `main()` unpacked two values from `load_pretrained_resnet`, which returns three (fixed).
- The model must use **exactly the preprocessing of its weights** (V2 weights resize to 232, not 256).
  Using `weights.transforms()` avoids silently losing accuracy.
- **Speed:** classifying one image at a time is slow; a batched `DataLoader` on the GPU processes all 5,400 images in 48 s.
- The biggest problem was **label mapping** (below): ImageNet classes ≠ dataset folders.

**Was the pretrained ResNet accurate?** Yes, for animals it was trained on: **89.4 %** top-1 on the
66 folders that exist in ImageNet-1k, without any training on this dataset. The overall 65.6 % is
lower only because **24 of the 90 animals are not ImageNet-1k classes** (bat, caterpillar, crow,
deer, dolphin, donkey, hedgehog, mosquito, moth, mouse, octopus, okapi, oyster, pigeon, possum,
raccoon, rat, reindeer, rhinoceros, seahorse, sparrow, squid, turkey, woodpecker). A 1000-way
ImageNet classifier cannot output those names, so it predicts the closest class it knows, usually
a sensible one: hedgehog → porcupine (57/60 images), deer → gazelle, sparrow → brambling,
mouse/rat → hamster, crow → magpie, okapi → zebra, turkey → hen, rhinoceros → triceratops.
ResNet-50 beats ResNet-18 by 6.7 points (89.4 vs 82.7 %) at 1.6× the time.

**Issues using folder names as labels?** Yes, several:
1. **Names do not match ImageNet's vocabulary.** ImageNet labels are specific (118 dog breeds,
   5 domestic cat breeds, 17 snakes, 11 lizards) or use different words (*ox* for cow, *sorrel* for
   horse, *wallaby* for kangaroo, *ibex* for goat, *drake* for duck). A string match finds only a few
   of them: `dog` matched 10 of 118 breeds.
2. **Substring / fuzzy matching creates false labels:** antelope → *ant*, crow → *microwave*,
   cow → *cowboy boot*, bat → *bathtub*, boar → *computer keyboard*, kangaroo → *gar*,
   raccoon → *accordion*, woodpecker → *loudspeaker*, goat → *go-kart*, rat → *pirate*,
   eagle → *beagle*, seal → *Sealyham terrier*.
3. **Homonyms:** ImageNet's `mouse` (index 673) is the **computer** mouse.
4. **Non-standard folder names:** `pelecaniformes` is a bird *order* (pelicans, herons, spoonbills), not a species.
5. **Animals missing from ImageNet-1k** cannot be mapped at all.

The naive matching scores only **50.3 %** and its errors go both ways: it rejects correct predictions
(pig 0 % because it only accepts *guinea pig* / *piggy bank*, antelope 0 %, dog 3 %) and would accept
absurd ones (a picture classified as *microwave* would count as a crow). **Fix:** a hand-checked
synonym table `CURATED_SYNONYMS` built from the 1000-class list (index ranges for dog/cat/snake
breeds, real synonyms for the others, an explicit empty list for animals ImageNet does not contain),
plus whole-word matching for any folder not in the table. Accuracy is reported over all folders and
over the folders that ImageNet can name. This raised top-1 accuracy from 50.3 % to 65.6 %.

To classify all 90 animals correctly, the next step is **transfer learning**: replace `fc` with a
90-way layer and fine-tune on a training split of this dataset (expected > 90 % on all classes).
The labels then come directly from the folder names and no mapping is needed.

---

## 4. Object Detection with YOLO (15 pts)

`object_detection.py` loads **YOLOv5s** (COCO, 80 classes) from PyTorch Hub (`trust_repo=True` was
needed: newer PyTorch asks interactively whether to trust the repo, and the skeleton's
`hard_silence()` hid that prompt so the program seemed to hang). It runs inference on
`datasets/objects/objects.jpg` (600×400) and prints the ground-truth names, predicted names with
confidences, and bounding boxes. It also draws the boxes and saves/shows the image.

📷 Output (`results/object_detection_yolov5s.txt`) and image `results/objects_detected.jpg`:

```
✅ Objects detected:
 - cat: 0.65
 - dog: 0.50
 - person: 0.26
🏷️ Ground-truth objects (actual): ['cat', 'person', 'dog']
🤖 Predicted objects (YOLO):     ['cat', 'dog', 'person']
📊 Correctly detected 3/3; missing: none; extra detections: none
📦 Bounding boxes:
cat: 56,74,330,289 (conf=0.65)
dog: 288,101,570,389 (conf=0.50)
person: 8,17,555,400 (conf=0.26)
```

![YOLOv5s detections](../vision_cpsc254/results/objects_detected.jpg)

**Were all three objects detected and correctly classified?** Yes: cat, dog and person, with
correct boxes and no false positives. The confidences differ a lot. The cat (0.65) and dog (0.50)
are clear, but the **person is only 0.26**, barely above the default 0.25 threshold. The woman is
heavily occluded (the animals cover most of her body and her face is partly behind the cat), so
YOLO sees only parts of a person, and her box covers almost the whole image. The dog's box also
includes part of her arm. With a threshold of 0.3 the person would be missed.

**Modifications to improve detection.** A larger model: **YOLOv5x** finds all three with much higher
confidence (dog 0.83, cat 0.82, person 0.37) but adds a false *bed* (0.26) covering the white
background (`results/object_detection_yolov5x.txt`). Other options: a newer detector (YOLOv8/YOLO11),
tuning the confidence/NMS IoU thresholds (the overlapping person/cat/dog boxes make NMS matter),
test-time augmentation (`model(img, augment=True)`), or fine-tuning on occluded people holding pets.

**Additional preprocessing?** No. YOLOv5's AutoShape wrapper already letterbox-resizes to 640,
converts RGB, and normalises to [0, 1]. The photo is sharp and well lit. An experiment confirms it
(`results/object_detection_preprocessing_experiment.txt`, threshold 0.10):

| Input | Detections |
|---|---|
| original, size 640 | cat 0.65, dog 0.50, person 0.26 |
| inference size 1280 / 2× upscale | cat ≈0.35, dog ≈0.30, person 0.41–0.45 **plus duplicate person/dog boxes** |
| autocontrast | identical to original |
| contrast ×1.5 | similar, plus low-confidence duplicates |
| grayscale | dog 0.58, cat 0.52, person 0.36 |

Upscaling hurts: the objects become larger than the scales the model was trained on, and parts get
detected as separate objects. Contrast changes do almost nothing. So no preprocessing was applied.

---

## Files submitted

| File | Location |
|---|---|
| improved_digit_cnn.py, predict_my_digits.py | `vision_cpsc254/skeleton/` |
| text_extraction.py, llm_ocr_rag.py (+ nrp_llm.py, receipt_eval.py helpers) | `vision_cpsc254/skeleton/` |
| animal_classifier.py, object_detection.py | `vision_cpsc254/skeleton/` |
| improved_digit_cnn.pth, animal_classifier.pth | `vision_cpsc254/skeleton/` |
| shopping_summary.csv, true_receipt_contents.txt, extracted_receipt_contents.txt | `vision_cpsc254/skeleton/` |
| logs, JSON metrics, images | `vision_cpsc254/results/` |
