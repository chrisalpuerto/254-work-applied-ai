#!/usr/bin/env python3
# text_extraction.py  (CPSC 254 - Assignment 5, Part 2a)
"""
Receipt OCR extraction using Tesseract (pytesseract) with layout heuristics.

For every receipt image the program
  1. preprocesses the photo (grayscale, deskew, upscale, denoise, binarise),
  2. runs Tesseract (image_to_data -> words with positions and confidences),
  3. groups words into text lines,
  4. finds the store name and, line by line, item names with their prices,
  5. writes shopping_summary.csv (store,item,amount) with a "Total" row per receipt
     (= sum of the extracted item amounts) and a "Receipt_Total" row with the total
     printed on the receipt, so the two can be compared,
  6. writes the raw OCR text of every receipt to extracted_receipt_contents.txt
     (input for the RAG application in llm_ocr_rag.py, Part 2b).

Usage:
    python text_extraction.py                                   # ../datasets/receipts
    python text_extraction.py --folder ./receipts --conf 50 --max-item 150
    python text_extraction.py --zip receipts.zip --out shopping_summary.csv
"""

import argparse
import os
import re
import csv
import shutil
import zipfile
from pathlib import Path
from statistics import median

from PIL import Image
import cv2
import numpy as np
import pytesseract

# Tesseract executable: use the one on PATH (macOS Homebrew / Linux / Colab apt),
# otherwise the default Windows install location.
_tess = shutil.which("tesseract")
if _tess:
    pytesseract.pytesseract.tesseract_cmd = _tess
elif Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe").exists():
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# ---------- constants & regex ----------
PRICE_RE = re.compile(r'\$?\s*\d{1,3}(?:[.,]\d{1,2})?$')
ANY_NUM_RE = re.compile(r'[\d\.,]+')
PHONE_RE = re.compile(r'(\+?\d[\d\-\s().]{6,}\d)')
LONG_INT_ONLY_RE = re.compile(r'^\d{6,}$')
SURVEY_FOOTERS = ['survey', 'visit', 'www', 'http', 'feedback', 'give us', 'thank you', 'receipt id', 'ref', 'approval', 'terminal', 'tc#', 'trans id', 'merchant', 'card', 'visa', 'mastercard', 'amex', 'transaction']
TOTAL_KEYWORDS = ['total', 'amount due', 'grand total', 'subtotal', 'balance', 'amount']
COMMON_STORES = ['walmart', 'trader', 'trader joe', 'whole foods', 'safeway', 'target', 'cvs', 'walgreens', 'aldi', 'sprouts']

# canonical display names for known stores (key = letters only, lower case)
STORE_CANONICAL = {
    'walmart': 'Walmart', 'almart': 'Walmart', 'walmar': 'Walmart',
    'traderjoe': "Trader Joe's", 'raderjoe': "Trader Joe's", 'trader': "Trader Joe's",
    'wholefoods': 'Whole Foods', 'safeway': 'Safeway', 'target': 'Target', 'cvs': 'CVS',
    'walgreens': 'Walgreens', 'aldi': 'Aldi', 'sprouts': 'Sprouts',
}

# A real phone number layout: (515) 986-1783, 949-498-6669, 1-800-123-4567
STRICT_PHONE_RE = re.compile(r'(?:\+?1[\s.-])?\(?\s*\d{3}\s*\)?\s*[-.\s]\s*\d{3}\s*[-.]\s*\d{4}')
# Price token as printed on receipts: 1.99, $38.68, 5.88-, 2.44 (OCR may turn 0 into O)
STRICT_PRICE_RE = re.compile(r'^-?\$?[\dOo]{1,4}[.,][\dOo]{2,3}-?$')
# garbled product codes: '0z24Bi7109t2', 'ooTBolei2i6' (digits read as look-alike letters)
CODE_LOOKALIKE = set('0123456789oOlIizZsSbBtTgGqQdD')
# Lines that carry an amount but are not purchased items (payment, tax, change, ...)
NON_ITEM_RE = re.compile(
    r'\b(sub\s*-?\s*total|total|tax|tend|tender|change|cash|debit|credit|visa|card|balance|'
    r'items?\s+sold|saved|you\s+saved|was|approval|appr|ref|aid|aac|terminal|'
    r'trans|validation|payment|purchase|eft|store|open|mgr|manager|hours)\b|'
    r'\b(st|op|te|tr|tc)\s*#|\b(sth|oph|teh|trh|tch)\b',
    re.IGNORECASE)
DISCOUNT_RE = re.compile(r'\b(discount|coupon)\b', re.IGNORECASE)
QTY_AT_RE = re.compile(r'@')


# ---------- filesystem helpers ----------
def extract_zip_to_folder(zip_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, 'r') as z:
        z.extractall(out_dir)
    return out_dir


def list_images(folder):
    exts = ('.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp')
    files = [str(p) for p in Path(folder).rglob('*') if p.suffix.lower() in exts]
    return sorted(files)


# ---------- image preprocessing ----------
def _deskew(gray):
    """Rotate so text lines are horizontal (small angles only, from the dark-pixel cloud)."""
    inv = cv2.bitwise_not(gray)
    _, bw = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    pts = cv2.findNonZero(bw)
    if pts is None or len(pts) < 50:
        return gray
    lines = cv2.HoughLinesP(cv2.Canny(gray, 50, 150), 1, np.pi / 360, threshold=100,
                            minLineLength=gray.shape[1] // 6, maxLineGap=10)
    if lines is None:
        return gray
    angles = []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        a = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(a) < 10:                     # near-horizontal segments = text baselines / rules
            angles.append(a)
    if not angles:
        return gray
    angle = float(np.median(angles))
    if abs(angle) < 0.3:
        return gray
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _crop_to_receipt(gray):
    """
    Crop the photo to the receipt paper (largest bright region), so the table / wood / hand
    around it does not produce garbage OCR tokens. Returns the input unchanged if no clear
    paper region is found (e.g. the image is already a tight scan).
    """
    h, w = gray.shape[:2]
    s = 400.0 / max(h, w)
    small = cv2.resize(gray, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (5, 5), 0)
    _, bright = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))   # fill in the text
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return gray
    c = max(contours, key=cv2.contourArea)
    frac = cv2.contourArea(c) / float(small.shape[0] * small.shape[1])
    if not 0.15 < frac < 0.92:
        return gray
    x, y, cw, ch = cv2.boundingRect(c)
    m = 4                                         # small margin (in the 400px image)
    x0, y0 = max(0, int((x - m) / s)), max(0, int((y - m) / s))
    x1, y1 = min(w, int((x + cw + m) / s)), min(h, int((y + ch + m) / s))
    return gray[y0:y1, x0:x1]


def preprocess(img_bgr, target_w=1200):
    """
    Preprocess a BGR image (numpy array) into a binarised grayscale image suitable for OCR:
      - convert to grayscale
      - crop to the receipt paper (drop wood / table / hand background)
      - resize to target_w preserving aspect ratio (small receipts are upscaled, text gets ~30px tall)
      - deskew small rotations
      - blur + adaptive threshold (handles shadows / uneven lighting better than one global
        threshold), combined with Otsu so the paper background stays clean
      - small morphological closing to join broken thermal-print characters
    """
    if img_bgr is None:
        raise ValueError("preprocess: image is None (could not be read)")
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr.copy()
    gray = _crop_to_receipt(gray)

    h, w = gray.shape[:2]
    if target_w and w != target_w:
        scale = target_w / float(w)
        interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
        gray = cv2.resize(gray, (target_w, max(1, int(round(h * scale)))), interpolation=interp)

    gray = _deskew(gray)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)

    # local (adaptive) threshold: dark text vs. its own neighbourhood
    block = max(15, (gray.shape[1] // 40) | 1)
    adaptive = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, block, 15)
    # global Otsu threshold: removes texture (wood, paper grain) that adaptive picks up
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # text = dark in both maps; keeps characters, drops background noise
    combined = cv2.bitwise_or(adaptive, otsu)

    # closing on the dark text: join broken dot-matrix strokes
    kernel = np.ones((2, 2), np.uint8)
    closed = cv2.bitwise_not(cv2.morphologyEx(cv2.bitwise_not(combined), cv2.MORPH_CLOSE, kernel))
    return closed


# ---------- OCR wrapper ----------
def run_tesseract_image_to_data(img_gray, psm=6, oem=3):
    """Return pytesseract.image_to_data dict for the provided grayscale image (numpy array)."""
    pil_img = Image.fromarray(img_gray)
    cfg = f'--oem {oem} --psm {psm} -c preserve_interword_spaces=1'
    return pytesseract.image_to_data(pil_img, output_type=pytesseract.Output.DICT, config=cfg)


# ---------- utilities ----------
def normalize_price_token(tok):
    """
    Normalize a price-like token into a float rounded to 2 dp, or return None if invalid.
      - strip currency symbols / whitespace / trailing tax flags
      - fix common OCR confusions (O/o -> 0)
      - a trailing or leading '-' means a negative amount (voided item / refund)
      - comma used as decimal separator -> dot
    """
    if tok is None:
        return None
    t = str(tok).strip()
    if not t:
        return None
    negative = t.startswith('-') or t.endswith('-') or bool(re.search(r'\d-[A-Za-z]?$', t))
    t = t.replace('$', '').replace(' ', '')
    t = re.sub(r'[OoQD](?=[\d.,]|$)', '0', t) if re.search(r'\d', t) else t
    t = re.sub(r'(?<=\d)[Oo]', '0', t)
    t = re.sub(r'[^0-9.,]', '', t)
    if not t or not re.search(r'\d', t):
        return None
    # comma: decimal separator if followed by exactly 2 digits at the end, else thousands separator
    if re.search(r',\d{2}$', t) and '.' not in t:
        t = t.replace(',', '.')
    else:
        t = t.replace(',', '')
    # keep only the last '.' as decimal point
    if t.count('.') > 1:
        head, _, tail = t.rpartition('.')
        t = head.replace('.', '') + '.' + tail
    if re.fullmatch(r'\d+\.\d{3}', t):        # '1.448' -> '1.44' (an extra digit read from the tax flag)
        t = t[:-1]
    try:
        val = float(t)
    except ValueError:
        return None
    val = round(val, 2)
    return -val if negative else val


def token_looks_like_price(token):
    """Quick heuristic: does this token look like a price (e.g. 1.99, $3.79, 5.88-)?"""
    if token is None:
        return False
    t = str(token).strip()
    if not t or '/' in t or '@' in t:
        return False
    t = re.sub(r'[A-Za-z]$', '', t) if re.search(r'\d[A-Za-z]$', t) else t   # 2.98N -> 2.98
    if STRICT_PRICE_RE.match(t):
        return True
    # short groups with a $ sign, e.g. "$5" or "$12"
    return bool(re.match(r'^\$\d{1,3}$', t))


def is_footer_line(line_text):
    """Return True if line_text looks like a footer / non-item line (survey, website, phone, card info)."""
    if not line_text:
        return False
    low = line_text.lower()
    for kw in SURVEY_FOOTERS:
        if len(kw) <= 4 and kw.isalpha():
            if re.search(r'\b' + re.escape(kw) + r'\b', low):
                return True
        elif kw in low:
            return True
    return bool(STRICT_PHONE_RE.search(line_text))


def _letters_only(s):
    return re.sub(r'[^a-z]', '', s.lower())


def pick_store_name(top_lines):
    """
    Choose the most likely store name from the top lines of the receipt.
      - prefer known stores (COMMON_STORES) found anywhere in the lines (letters only,
        so 'WAL*MART' and 'Walmart >|<' both match 'walmart')
      - otherwise the first line with mostly letters that is not a generic word
      - fallback 'Unknown Store'
    """
    lines = [l for l in (top_lines or []) if l and l.strip()]
    for line in lines:
        letters = _letters_only(line)
        for key in sorted(STORE_CANONICAL, key=len, reverse=True):
            if key in letters:
                return STORE_CANONICAL[key]
    generic = {'receipt', 'invoice', 'customer copy', 'thank you', 'welcome', 'sale'}
    for line in lines:
        clean = line.strip()
        if any(g in clean.lower() for g in generic) or is_footer_line(clean):
            continue
        letters = sum(c.isalpha() for c in clean)
        digits = sum(c.isdigit() for c in clean)
        if letters >= 3 and letters > 2 * digits:
            return clean
    return lines[0].strip() if lines else 'Unknown Store'


# ---------- token -> lines clustering ----------
def _parse_tokens(data):
    tokens = []
    n = len(data.get('text', []))
    for i in range(n):
        text = str(data['text'][i]).strip()
        if not text:
            continue
        try:
            conf = float(data['conf'][i])
        except (TypeError, ValueError):
            conf = -1.0
        if conf < 0:
            continue
        tokens.append({
            'text': text,
            'left': int(data['left'][i]),
            'top': int(data['top'][i]),
            'width': int(data['width'][i]) if 'width' in data else 0,
            'height': int(data['height'][i]),
            'conf': conf,
            'key': (data.get('block_num', [0] * n)[i], data.get('par_num', [0] * n)[i],
                    data.get('line_num', [0] * n)[i]),
        })
    return tokens


def _merge_split_prices(tokens):
    """OCR sometimes splits '$38.68' into '$38' + '.68'; glue such pairs back together."""
    out = []
    for t in tokens:
        if out and re.fullmatch(r'-?\$?\d{1,4}', out[-1]['text']) and re.fullmatch(r'[.,]\d{2}\S?', t['text']):
            prev = dict(out[-1])
            prev['text'] = prev['text'] + t['text']
            prev['conf'] = min(prev['conf'], t['conf'])
            out[-1] = prev
        else:
            out.append(t)
    return out


def cluster_tokens_into_lines(data):
    """
    Cluster Tesseract tokens into text lines.
    Input: dict from pytesseract Output.DICT (keys 'text','left','top','height','conf', ...)
    Output: list of {'tokens': [...], 'line_text': '...'} sorted top -> bottom

    Tokens are bucketed by vertical position: a token joins the current line when its
    vertical centre is within ~60% of the line height of the line's centre. When Tesseract
    already split the page into several lines (block/par/line ids), those ids are used,
    since Tesseract's line finder copes better with slightly curved or tilted receipts.
    """
    tokens = _parse_tokens(data)
    if not tokens:
        return []

    groups = []
    if len({t['key'] for t in tokens}) > 1:
        by_key = {}
        for t in tokens:
            by_key.setdefault(t['key'], []).append(t)
        groups = list(by_key.values())
    else:
        tokens.sort(key=lambda t: (t['top'], t['left']))
        med_h = median(t['height'] for t in tokens) or 10
        for t in tokens:
            cy = t['top'] + t['height'] / 2.0
            if groups:
                g = groups[-1]
                gcy = median(x['top'] + x['height'] / 2.0 for x in g)
                if abs(cy - gcy) <= 0.6 * max(med_h, t['height']):
                    g.append(t)
                    continue
            groups.append([t])

    lines = []
    for g in groups:
        g.sort(key=lambda t: t['left'])
        g = _merge_split_prices(g)
        lines.append({
            'tokens': g,
            'line_text': ' '.join(t['text'] for t in g),
            'top': min(t['top'] for t in g),
        })
    lines.sort(key=lambda l: l['top'])
    return lines


# ---------- line parsing ----------
def _is_code_token(t):
    """UPC / product codes: 007874243408, 000000004011KF, or OCR-garbled 0z24Bi7109t2."""
    digits = sum(c.isdigit() for c in t)
    if digits >= 6 and sum(c.isalpha() for c in t) <= 2:
        return True
    return len(t) >= 8 and digits >= 2 and sum(c in CODE_LOOKALIKE for c in t) / len(t) >= 0.75


def _clean_item_name(name_tokens):
    """
    Build a clean item name from the tokens left of the price:
      - drop product codes and the short pieces of a code that OCR split ('002 310011802')
      - drop edge noise in front of the name (receipt border / table read as '4', '|', '~'):
        a short leading token that is far away from the next word or has low confidence
      - drop single-letter tax flags at the end (F, N, X, T, O)
    Accepts token dicts (with left/width/height/conf) or plain strings.
    """
    toks = [t if isinstance(t, dict) else {'text': str(t)} for t in name_tokens]
    toks = [dict(t, text=t['text'].strip()) for t in toks if str(t['text']).strip()]

    keep = []
    for i, t in enumerate(toks):
        txt = t['text']
        if _is_code_token(txt):
            # a short all-digit piece right before the code belongs to it
            if keep and re.fullmatch(r'\d{3,5}', keep[-1]['text']):
                keep.pop()
            t['_code'] = True
            keep.append(t)
            continue
        prev_code = keep and keep[-1].get('_code')
        if prev_code and re.fullmatch(r'\d{0,3}[A-Z]{0,2}', txt):
            t['_code'] = True                     # tail of a split code: '00000000401 1KF'
        keep.append(t)
    toks = [t for t in keep if not t.get('_code')]

    # leading edge noise: the receipt border / a fold read as '4', '+7', '|' ... Such tokens have a
    # height that does not match the printed text next to them (real prefixes like '3 ORANGES' do).
    while len(toks) > 1:
        first = toks[0]
        if not re.search(r'[A-Za-z0-9]', first['text']):
            toks.pop(0)
            continue
        if len(first['text']) > 3 or 'height' not in first:
            break
        rest_h = median(t.get('height', 0) for t in toks[1:]) or 1
        ratio = first['height'] / rest_h
        if ratio < 0.65 or ratio > 1.3:
            toks.pop(0)
        else:
            break

    words = [t['text'] for t in toks]
    while words and re.fullmatch(r'[A-Z0-9]', words[-1]) and len(words) > 1:
        words.pop()
    name = ' '.join(words)
    name = re.sub(r'^[^A-Za-z0-9]+|[^A-Za-z0-9\'.)]+$', '', name)   # stray punctuation at the ends
    name = re.sub(r'\s{2,}', ' ', name).strip()
    return name


def parse_line_for_item(line_obj, conf_threshold, max_item_price):
    """
    Parse one clustered line for an item / price / whether it is a total line.
    Returns: (item_name or None, price or None, is_total_flag)

      - quantity lines ('2 @ 0.49', '0.41 lb @ 1 lb /0.49  0.20') return a price only when an
        extended price follows the unit price; the caller attaches it to the previous line
      - price candidates are tokens that look like prices; the rightmost one with
        confidence >= conf_threshold is used (falls back to the rightmost well-formed one)
      - phone-like / long integer tokens (UPC codes) are never prices
      - the item name is the text left of the chosen price, cleaned of codes and tax flags
      - is_total is True when the line contains a TOTAL_KEYWORDS word
    """
    tokens = line_obj.get('tokens', [])
    text = line_obj.get('line_text') or ' '.join(t['text'] for t in tokens)
    low = text.lower()
    is_total = any(re.search(r'\b' + re.escape(k) + r'\b', low) or (k == 'total' and 'total' in low)
                   for k in TOTAL_KEYWORDS)

    # tokens like "5.88-0" / "5.88-O" (voided) or "2.98N" -> split off the flag
    cand = []
    for idx, t in enumerate(tokens):
        raw = t['text']
        m = re.search(r'-?\$?\d{1,4}[.,]\d{2,3}-?[A-Za-z]?$', raw)
        if m and m.start() > 0 and not re.search(r'\d', raw[:m.start()]):
            raw = raw[m.start():]
        core = re.sub(r'(?<=\d)[-]?[A-Za-z]$', lambda m: '-' if m.group(0).startswith('-') else '', raw)
        core = re.sub(r'-[0Oo]$', '-', core)
        if PHONE_RE.fullmatch(raw) and not token_looks_like_price(core):
            continue
        if LONG_INT_ONLY_RE.match(raw):
            continue
        if token_looks_like_price(core):
            cand.append((idx, core, t['conf']))

    # quantity / weight line
    if QTY_AT_RE.search(text):
        at_idx = next((i for i, t in enumerate(tokens) if '@' in t['text']), None)
        after = [c for c in cand if at_idx is not None and c[0] > at_idx + 1 and '/' not in tokens[c[0]]['text']]
        if after:
            price = normalize_price_token(after[-1][1])
            if price is not None and abs(price) <= max_item_price:
                return None, price, False
        return None, None, False

    if not cand:
        return None, None, is_total

    good = [c for c in cand if c[2] >= conf_threshold]
    idx, tok, _ = (good or cand)[-1]
    price = normalize_price_token(tok)
    if price is None:
        return None, None, is_total
    if not is_total and abs(price) > max_item_price:
        return None, None, False

    name = _clean_item_name(tokens[:idx])
    if not name or not re.search(r'[A-Za-z]{2,}', name):
        return None, price, is_total
    return name, price, is_total


# ---------- process a single file ----------
def ocr_lines_for_file(path, args):
    """Read + preprocess + OCR one image; return the clustered lines."""
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"cannot read image {path}")
    proc = preprocess(img, target_w=getattr(args, 'target_width', 1200))
    data = run_tesseract_image_to_data(proc, psm=getattr(args, 'psm', 6))
    return cluster_tokens_into_lines(data)


def extract_items_from_lines(lines, args):
    """Apply the line parser to clustered lines -> (store, items, computed_total, printed_total)."""
    conf_threshold = float(getattr(args, 'conf', 45.0))
    max_item = float(getattr(args, 'max_item', 200.0))

    texts = [l['line_text'] for l in lines]
    store = pick_store_name(texts[:8])
    if store == 'Unknown Store' or _letters_only(store) not in STORE_CANONICAL:
        whole = pick_store_name(texts)            # e.g. "THANK YOU FOR SHOPPING AT TRADER JOE'S"
        if _letters_only(whole) in STORE_CANONICAL or store == 'Unknown Store':
            store = whole

    items = []
    printed_total = None
    pending_name = None          # item line without a price (price is on the next '@' line)
    for line in lines:
        text = line['line_text']
        low = text.lower()
        if 'void' in low:            # '** VOIDED ENTRY **' banner; the voided amount itself ends in '-'
            continue
        name, price, is_total = parse_line_for_item(line, conf_threshold, max_item)

        if is_total:
            if re.search(r'\btotal\b', low) and not re.search(r'sub\s*-?\s*total', low) \
                    and price is not None and printed_total is None and price > 0:
                printed_total = abs(price)
            pending_name = None
            continue

        if name is None and price is not None and QTY_AT_RE.search(text):
            if pending_name:                       # 'BANANAS' / '0.41 lb @ 1 lb /0.49  0.20'
                items.append((pending_name, price))
            pending_name = None
            continue

        if name is None:
            # remember a priced-less product line so a following qty line can complete it
            cleaned = _clean_item_name(text.split())
            if price is None and cleaned and re.search(r'[A-Za-z]{3,}', cleaned) \
                    and not is_footer_line(text) and not NON_ITEM_RE.search(text) \
                    and not QTY_AT_RE.search(text):
                pending_name = cleaned
            continue

        if is_footer_line(text):
            pending_name = None
            continue
        if DISCOUNT_RE.search(name):
            items.append((name, -abs(price)))       # discounts reduce the bill
            pending_name = None
            continue
        if NON_ITEM_RE.search(name):
            pending_name = None
            continue

        items.append((name, price))
        pending_name = None

    computed_total = round(sum(p for _, p in items), 2)
    return store, items, computed_total, printed_total


def process_image_file(path, args):
    """
    Process a single image file path:
      - read image with cv2.imread, preprocess
      - run tesseract (run_tesseract_image_to_data)
      - cluster tokens into lines (cluster_tokens_into_lines)
      - pick store name (pick_store_name)
      - parse each line for items (parse_line_for_item)
      - computed_total = sum(items); printed_total = the TOTAL printed on the receipt (if found)
    Returns: (store, items_list, computed_total, printed_total)
    """
    lines = ocr_lines_for_file(path, args)
    return extract_items_from_lines(lines, args)


# ---------- CSV / text I/O ----------
def write_csv_rows(rows, out_path):
    """Write rows (list of dict with keys 'store','item','amount') to CSV file with header."""
    with open(out_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['store', 'item', 'amount'])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def _fmt_amount(v):
    return f'-${abs(v):.2f}' if v < 0 else f'${v:.2f}'


# ---------- CLI entry ----------
def main():
    parser = argparse.ArgumentParser(description='Receipt OCR extractor (Tesseract only) with robust heuristics.')
    parser.add_argument('--zip', type=str, default=None, help='zip file with images')
    parser.add_argument('--folder', type=str, default='../datasets/receipts', help='folder with images')
    parser.add_argument('--out', type=str, default='shopping_summary.csv', help='output CSV')
    parser.add_argument('--text-out', type=str, default='extracted_receipt_contents.txt',
                        help='raw OCR text of all receipts (input for llm_ocr_rag.py); "" to disable')
    parser.add_argument('--psm', type=int, default=6, help='tesseract PSM (page segmentation mode)')
    parser.add_argument('--conf', type=float, default=45.0, help='preferred min token confidence (0-100)')
    parser.add_argument('--max-item', type=float, default=200.0, help='max plausible per-item price (non-total)')
    parser.add_argument('--target-width', type=int, default=1200, help='preprocess resize width for OCR (higher = slower)')
    parser.add_argument('--verbose', action='store_true', help='print the OCR lines of every receipt')
    args = parser.parse_args()

    if not args.zip and not args.folder:
        raise SystemExit('Provide --zip or --folder containing receipt images.')

    if args.zip:
        img_folder = 'extracted_receipts'
        extract_zip_to_folder(args.zip, img_folder)
    else:
        img_folder = args.folder

    files = list_images(img_folder)
    if not files:
        raise SystemExit('No images found in folder.')

    rows, text_blocks = [], []
    for f in sorted(files):
        try:
            lines = ocr_lines_for_file(f, args)
            store, items, computed_total, printed_total = extract_items_from_lines(lines, args)
        except Exception as e:
            print(f"[ERROR] processing {f}: {e}")
            continue
        text_blocks.append(f"===== Receipt {Path(f).name} =====\n" + '\n'.join(l['line_text'] for l in lines))
        if args.verbose:
            print(text_blocks[-1])
        print(f"{Path(f).name}: {store:<14} {len(items):2d} items  sum=${computed_total:.2f}  "
              f"printed total={'$%.2f' % printed_total if printed_total is not None else 'not found'}")
        for i, (name, price) in enumerate(items):
            rows.append({'store': store if i == 0 else '', 'item': name, 'amount': _fmt_amount(price)})
        rows.append({'store': store if not items else '', 'item': 'Total', 'amount': _fmt_amount(computed_total)})
        if printed_total is not None:
            rows.append({'store': '', 'item': 'Receipt_Total', 'amount': _fmt_amount(printed_total)})

    write_csv_rows(rows, args.out)
    print(f"Wrote {len(rows)} rows to {args.out}")
    if args.text_out:
        with open(args.text_out, 'w', encoding='utf-8') as fh:
            fh.write('\n\n'.join(text_blocks) + '\n')
        print(f"Wrote raw OCR text of {len(text_blocks)} receipts to {args.text_out}")


if __name__ == '__main__':
    main()
