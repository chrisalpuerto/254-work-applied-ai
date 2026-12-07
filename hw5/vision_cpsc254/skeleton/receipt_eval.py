#!/usr/bin/env python3
"""
receipt_eval.py  (helper for Assignment 5, Part 2)

Scores extracted receipt items against the hand transcription (true_receipt_contents.txt).

  ground truth : items parsed from true_receipt_contents.txt (sums are checked against
                 the printed SUBTOTAL of every receipt)
  prediction   : a list of (name, price) per receipt, from Tesseract (shopping_summary.csv)
                 or from the LLM (llm_ocr_rag.py)

An extracted item counts as correct (true positive) when its price equals a ground-truth
item's price AND the names are similar (difflib ratio >= 0.5 after normalisation), each
ground-truth item can be matched once. Reported per receipt and overall:
  precision = TP / #extracted, recall = TP / #ground-truth items, F1,
  exact-name rate = matched items whose normalised name is identical,
  sum error = |sum(extracted) - printed subtotal|.

Usage:
    python receipt_eval.py                       # evaluate shopping_summary.csv
"""

import argparse
import csv
import difflib
import re
from collections import OrderedDict

import text_extraction as te

NAME_SIM_THRESHOLD = 0.5


def split_receipt_blocks(path):
    """Read a '===== Receipt X.jpg =====' delimited text file -> OrderedDict name -> text."""
    blocks = OrderedDict()
    current, buf = None, []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            m = re.match(r'^=+\s*Receipt\s+(.+?)\s*=+\s*$', line.strip())
            if m:
                if current is not None:
                    blocks[current] = "\n".join(buf).strip()
                current, buf = m.group(1), []
            elif current is not None:
                buf.append(line.rstrip("\n"))
    if current is not None:
        blocks[current] = "\n".join(buf).strip()
    return blocks


def text_to_lines(text):
    """Turn plain text into the line objects used by text_extraction (no OCR geometry)."""
    lines = []
    for raw in text.splitlines():
        words = raw.split()
        if not words:
            continue
        lines.append({"tokens": [{"text": w, "conf": 100.0} for w in words], "line_text": " ".join(words)})
    return lines


class _Args:
    conf = 0.0
    max_item = 1000.0


def parse_items_from_text(text):
    """(store, [(name, price)], subtotal) using the same line heuristics as text_extraction.py."""
    store, items, _, _ = te.extract_items_from_lines(text_to_lines(text), _Args)
    m = re.search(r'SUB\s*TOTAL\s+\$?\s*(\d+\.\d\d)', text, re.IGNORECASE)
    subtotal = float(m.group(1)) if m else None
    return store, items, subtotal


def load_ground_truth(path="true_receipt_contents.txt"):
    gt = OrderedDict()
    for name, text in split_receipt_blocks(path).items():
        store, items, subtotal = parse_items_from_text(text)
        gt[name] = {"store": store, "items": items, "subtotal": subtotal}
    return gt


def load_shopping_summary(path, receipt_names):
    """Group shopping_summary.csv rows into receipts (each receipt ends with a 'Total' row)."""
    receipts, current = [], []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            item = row["item"].strip()
            if item == "Total":
                receipts.append(current)
                current = []
            elif item == "Receipt_Total":
                continue
            else:
                amt = row["amount"].replace("$", "").replace(",", "")
                try:
                    current.append((item, float(amt)))
                except ValueError:
                    pass
    return OrderedDict(zip(receipt_names, receipts))


def norm_name(s):
    return re.sub(r'\s+', ' ', re.sub(r'[^a-z0-9]+', ' ', str(s).lower())).strip()


def score_receipt(pred, truth):
    """Greedy matching of predicted to ground-truth items (same price, similar name)."""
    used = set()
    tp = exact = 0
    for gname, gprice in truth:
        best, best_sim = None, 0.0
        for j, (pname, pprice) in enumerate(pred):
            if j in used or pprice is None or abs(float(pprice) - gprice) > 0.005:
                continue
            sim = difflib.SequenceMatcher(None, norm_name(gname), norm_name(pname)).ratio()
            if sim > best_sim:
                best, best_sim = j, sim
        if best is not None and best_sim >= NAME_SIM_THRESHOLD:
            used.add(best)
            tp += 1
            exact += norm_name(pred[best][0]) == norm_name(gname)
    return {"tp": tp, "n_pred": len(pred), "n_true": len(truth), "exact_names": exact}


def evaluate(predictions, gt):
    """predictions: {receipt: [(name, price)]} -> (per-receipt rows, overall dict)."""
    rows = []
    TP = NP = NT = EX = 0
    for name, g in gt.items():
        pred = predictions.get(name, [])
        s = score_receipt(pred, g["items"])
        psum = round(sum(p for _, p in pred if p is not None), 2)
        s.update({
            "receipt": name, "store": g["store"],
            "precision": s["tp"] / s["n_pred"] if s["n_pred"] else 0.0,
            "recall": s["tp"] / s["n_true"] if s["n_true"] else 0.0,
            "pred_sum": psum, "subtotal": g["subtotal"],
            "sum_error": round(abs(psum - g["subtotal"]), 2) if g["subtotal"] is not None else None,
        })
        rows.append(s)
        TP += s["tp"]; NP += s["n_pred"]; NT += s["n_true"]; EX += s["exact_names"]
    p = TP / NP if NP else 0.0
    r = TP / NT if NT else 0.0
    overall = {"tp": TP, "n_pred": NP, "n_true": NT, "precision": p, "recall": r,
               "f1": 2 * p * r / (p + r) if p + r else 0.0,
               "exact_name_rate": EX / TP if TP else 0.0,
               "receipts_sum_exact": sum(1 for x in rows if x["sum_error"] == 0)}
    return rows, overall


def print_report(title, rows, overall):
    print(f"\n{title}")
    print(f"{'receipt':<8}{'store':<14}{'TP':>4}{'pred':>6}{'true':>6}{'prec':>7}{'recall':>8}"
          f"{'sum':>10}{'subtotal':>10}{'|err|':>8}")
    for x in rows:
        print(f"{x['receipt']:<8}{x['store'][:13]:<14}{x['tp']:>4}{x['n_pred']:>6}{x['n_true']:>6}"
              f"{x['precision']:>7.2f}{x['recall']:>8.2f}{x['pred_sum']:>10.2f}"
              f"{x['subtotal'] if x['subtotal'] is not None else float('nan'):>10.2f}"
              f"{x['sum_error'] if x['sum_error'] is not None else float('nan'):>8.2f}")
    print(f"OVERALL  items correct {overall['tp']}/{overall['n_true']}  precision={overall['precision']:.3f}  "
          f"recall={overall['recall']:.3f}  F1={overall['f1']:.3f}  exact-name rate={overall['exact_name_rate']:.3f}  "
          f"receipts whose sum = subtotal: {overall['receipts_sum_exact']}/{len(rows)}")


def main():
    ap = argparse.ArgumentParser(description="Evaluate receipt item extraction against the hand transcription")
    ap.add_argument("--truth", default="true_receipt_contents.txt")
    ap.add_argument("--csv", default="shopping_summary.csv")
    args = ap.parse_args()

    gt = load_ground_truth(args.truth)
    print("Ground truth check (item sum vs printed subtotal):")
    for name, g in gt.items():
        s = round(sum(p for _, p in g["items"]), 2)
        print(f"  {name}: {g['store']:<13} {len(g['items']):2d} items  sum={s:7.2f}  subtotal={g['subtotal']}"
              f"  {'OK' if g['subtotal'] is not None and abs(s - g['subtotal']) < 0.005 else 'MISMATCH'}")

    pred = load_shopping_summary(args.csv, list(gt.keys()))
    rows, overall = evaluate(pred, gt)
    print_report(f"Tesseract + heuristic parser ({args.csv})", rows, overall)


if __name__ == "__main__":
    main()
