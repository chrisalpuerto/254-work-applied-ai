#!/usr/bin/env python3
"""
llm_ocr_rag.py  (CPSC 254 - Assignment 5, Part 2b)

Retrieval-Augmented Generation for receipt OCR:
  LLM          : gpt-oss on the NRP Nautilus cluster (OpenAI-compatible API, see nrp_llm.py)
  embeddings   : qwen3-embedding on Nautilus
  vector store : Chroma (persistent, ./chroma_receipts/)
  knowledge    : true_receipt_contents.txt (hand-transcribed receipts, Step 1)
  input        : extracted_receipt_contents.txt (Tesseract output from text_extraction.py, Step 3)

Pipeline per OCR receipt:
  1. the noisy OCR text of the receipt is used as the retrieval query
  2. Chroma returns the k most similar chunks of the reference receipts
  3. gpt-oss gets the OCR text + retrieved reference chunks and lists the purchased items
     (name + price) as JSON, using the references to correct OCR mistakes

Modes:
    python llm_ocr_rag.py --build                         # build / verify the vector index
    python llm_ocr_rag.py --extract                       # RAG item extraction for every receipt + evaluation
    python llm_ocr_rag.py --extract --mode no-rag         # same LLM, no retrieved context (baseline)
    python llm_ocr_rag.py --extract --mode leave-one-out  # RAG, but the receipt's own reference is excluded
    python llm_ocr_rag.py --extract --receipt 3.jpg       # a single receipt
    python llm_ocr_rag.py "Which items on the Trader Joe's receipts cost more than $3?"
    python llm_ocr_rag.py --ocr-receipt 5.jpg "List all purchased items with prices."
    python llm_ocr_rag.py                                 # interactive questions

Requires OPENAI_API_KEY (Nautilus token) in the environment or in a .env file.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone

from nrp_llm import CHAT_MODEL, EMBED_MODEL, get_chat_model, get_embeddings
import receipt_eval as rev

HERE = os.path.dirname(os.path.abspath(__file__))
TRUE_PATH = os.path.join(HERE, "true_receipt_contents.txt")
OCR_PATH = os.path.join(HERE, "extracted_receipt_contents.txt")
PERSIST_DIR = os.path.join(HERE, "chroma_receipts")
CONFIG_PATH = os.path.join(PERSIST_DIR, "rag_config.json")
RESULTS_DIR = os.path.join(HERE, "..", "results")
COLLECTION = "true_receipts"

CHUNK_SIZE = 700       # characters: about 15-20 receipt lines (header, or a block of items)
CHUNK_OVERLAP = 150
TOP_K = 4

EXTRACT_SYSTEM_RAG = """You extract the purchased items from the noisy OCR text of a shopping receipt.

You also receive REFERENCE excerpts: accurate, hand-typed receipt transcriptions retrieved from a
knowledge base. Use them like this:
- First decide whether one reference is the SAME receipt as the OCR text (same store, address,
  store/transaction numbers, date, or the same sequence of items/prices). If so, use it to correct
  OCR mistakes in item names and prices, and to recover items the OCR garbled or missed.
- If no reference is the same receipt, use the references only as examples of receipt layout and
  wording; take the items from the OCR text and correct only obvious OCR character errors
  (e.g. 0/O, 1/l, 5/6/S, 8/B). Never copy items from a different receipt.

Rules:
- List only purchased products, one entry per receipt line, in receipt order.
- Keep repeated lines: the same product printed twice is two entries.
- Department lines such as "GROCERY NON TAXABLE" or "PRODUCE" with a price ARE purchased items.
- Do NOT list subtotal, tax, total, payment/tender, change, card or reference numbers.
- Discounts ("DISCOUNT GIVEN"), coupons and voided entries ARE entries, with a NEGATIVE price.
- Quantity/weight lines (e.g. "2 @ 0.49") are not separate items; the extended price belongs
  to the product line it describes.
- Item names: as printed (upper case is fine), without product codes and tax flags.
- Before answering, add up your item prices. If the receipt shows a SUBTOTAL (or a TOTAL with
  no tax), your sum must equal it; if it does not, re-read the text for a missed, duplicated or
  misread line and fix your list.

Reply with JSON only, no markdown:
{"store": str, "matched_reference": "<receipt name like 3.jpg, or null>",
 "items": [{"name": str, "price": number}], "subtotal": number or null, "total": number or null}"""

EXTRACT_SYSTEM_NORAG = """You extract the purchased items from the noisy OCR text of a shopping receipt.
Correct obvious OCR character errors (e.g. 0/O, 1/l, 5/6/S, 8/B) using your knowledge of products
and receipt layouts, but do not invent items that are not supported by the OCR text.

Rules:
- List only purchased products, one entry per receipt line, in receipt order.
- Keep repeated lines: the same product printed twice is two entries.
- Department lines such as "GROCERY NON TAXABLE" or "PRODUCE" with a price ARE purchased items.
- Do NOT list subtotal, tax, total, payment/tender, change, card or reference numbers.
- Discounts ("DISCOUNT GIVEN"), coupons and voided entries ARE entries, with a NEGATIVE price.
- Quantity/weight lines (e.g. "2 @ 0.49") are not separate items; the extended price belongs
  to the product line it describes.
- Item names: as printed (upper case is fine), without product codes and tax flags.
- Before answering, add up your item prices. If the receipt shows a SUBTOTAL (or a TOTAL with
  no tax), your sum must equal it; if it does not, re-read the text for a missed, duplicated or
  misread line and fix your list.

Reply with JSON only, no markdown:
{"store": str, "matched_reference": null,
 "items": [{"name": str, "price": number}], "subtotal": number or null, "total": number or null}"""

EXTRACT_USER = """{context}OCR TEXT of receipt {name}:
\"\"\"
{ocr}
\"\"\"

Identify and list all purchased items with their prices."""

QA_SYSTEM = """You answer questions about shopping receipts. You get REFERENCE excerpts (accurate
receipt transcriptions retrieved from a knowledge base) and, optionally, the noisy OCR text of one
receipt. Base your answer on this material only; use the references to correct OCR errors. If the
material does not contain the answer, say so. When listing purchased items, include every priced
product line (also repeated lines and department lines such as "GROCERY NON TAXABLE"; discounts
are negative) and check the sum against the printed subtotal. Answer concisely in plain text
(a short list is fine)."""


# ---------------------------------------------------------------------------
# Index
# ---------------------------------------------------------------------------
def _sha256(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def current_settings():
    return {"source": os.path.basename(TRUE_PATH), "sha256": _sha256(TRUE_PATH),
            "chunk_size": CHUNK_SIZE, "chunk_overlap": CHUNK_OVERLAP,
            "embedding_model": EMBED_MODEL, "collection": COLLECTION}


def make_chunks():
    """One Document group per reference receipt, split into ~700-char chunks on line boundaries."""
    from langchain_core.documents import Document
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
                                              separators=["\n", " ", ""])
    chunks = []
    for name, text in rev.split_receipt_blocks(TRUE_PATH).items():
        store = rev.parse_items_from_text(text)[0]
        header = f"[Reference receipt {name} | {store}]\n"
        parts = splitter.split_text(text)
        for i, part in enumerate(parts):
            chunks.append(Document(page_content=header + part,
                                   metadata={"receipt": name, "store": store, "part": i, "n_parts": len(parts)}))
    return chunks


def build_index(verbose=True):
    import chromadb
    from langchain_chroma import Chroma

    t0 = time.perf_counter()
    chunks = make_chunks()
    os.makedirs(PERSIST_DIR, exist_ok=True)
    client = chromadb.PersistentClient(path=PERSIST_DIR)
    if COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    store = Chroma(client=client, collection_name=COLLECTION, embedding_function=get_embeddings(),
                   collection_metadata={"hnsw:space": "cosine"})
    store.add_documents(chunks, ids=[f"{c.metadata['receipt']}-{c.metadata['part']}" for c in chunks])
    cfg = {**current_settings(), "n_chunks": len(chunks), "built_at": datetime.now(timezone.utc).isoformat()}
    with open(CONFIG_PATH, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2)
    if verbose:
        print(f"Indexed {len(chunks)} chunks from {os.path.basename(TRUE_PATH)} with '{EMBED_MODEL}' "
              f"into {PERSIST_DIR}/ ({time.perf_counter() - t0:.1f}s)")
    return store


def load_index(rebuild=False, verbose=True):
    import chromadb
    from langchain_chroma import Chroma

    if not rebuild and os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, encoding="utf-8") as fh:
            saved = json.load(fh)
        if all(saved.get(k) == v for k, v in current_settings().items()):
            client = chromadb.PersistentClient(path=PERSIST_DIR)
            store = Chroma(client=client, collection_name=COLLECTION, embedding_function=get_embeddings())
            if store._collection.count() == saved["n_chunks"]:
                if verbose:
                    print(f"Reusing Chroma index {PERSIST_DIR}/ ({saved['n_chunks']} chunks)")
                return store
    return build_index(verbose)


# ---------------------------------------------------------------------------
# RAG application
# ---------------------------------------------------------------------------
def parse_json_reply(text):
    """Extract the first JSON object from the model reply."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < 0:
        raise ValueError(f"no JSON object in reply: {text[:200]}")
    return json.loads(text[start:end + 1])


class ReceiptRAG:
    def __init__(self, k=TOP_K, rebuild=False, reasoning_effort="medium", verbose=True):
        self.store = load_index(rebuild, verbose)
        self.k = k
        self.llm = get_chat_model(temperature=0.0, reasoning_effort=reasoning_effort)

    def retrieve(self, query, exclude_receipt=None):
        flt = {"receipt": {"$ne": exclude_receipt}} if exclude_receipt else None
        return self.store.similarity_search_with_score(query, k=self.k, filter=flt)

    @staticmethod
    def format_context(hits):
        if not hits:
            return ""
        parts = [f"[Reference excerpt {i} | distance {score:.3f}]\n{doc.page_content.strip()}"
                 for i, (doc, score) in enumerate(hits, 1)]
        return "REFERENCE EXCERPTS:\n" + "\n\n".join(parts) + "\n\n"

    def extract_items(self, name, ocr_text, mode="rag"):
        """mode: 'rag' | 'no-rag' | 'leave-one-out'"""
        t0 = time.perf_counter()
        hits = []
        if mode != "no-rag":
            hits = self.retrieve(ocr_text, exclude_receipt=name if mode == "leave-one-out" else None)
        system = EXTRACT_SYSTEM_NORAG if mode == "no-rag" else EXTRACT_SYSTEM_RAG
        user = EXTRACT_USER.format(context=self.format_context(hits), name=name, ocr=ocr_text)
        reply = None
        for attempt in range(3):                      # the shared cluster occasionally drops connections
            try:
                reply = self.llm.invoke([("system", system), ("user", user)]).content
                break
            except Exception as e:
                print(f"    [{name}] LLM call failed ({e.__class__.__name__}), attempt {attempt + 1}/3")
                time.sleep(5)
        try:
            if reply is None:
                raise RuntimeError("LLM call failed 3 times")
            data = parse_json_reply(reply)
        except Exception as e:
            data = {"store": None, "items": [], "error": str(e), "raw": reply}
        items = []
        for it in data.get("items", []):
            try:
                items.append((str(it["name"]), float(it["price"])))
            except (KeyError, TypeError, ValueError):
                continue
        return {
            "receipt": name, "mode": mode, "store": data.get("store"),
            "matched_reference": data.get("matched_reference"),
            "items": items, "subtotal": data.get("subtotal"), "total": data.get("total"),
            "retrieved": [{"receipt": d.metadata["receipt"], "part": d.metadata["part"],
                           "distance": round(float(s), 4)} for d, s in hits],
            "latency_s": round(time.perf_counter() - t0, 1),
            **({"error": data["error"]} if "error" in data else {}),
        }

    def ask(self, question, ocr_name=None, ocr_text=None):
        query = question if not ocr_text else ocr_text + "\n" + question
        hits = self.retrieve(query)
        ocr_part = f"OCR TEXT of receipt {ocr_name}:\n\"\"\"\n{ocr_text}\n\"\"\"\n\n" if ocr_text else ""
        user = f"{self.format_context(hits)}{ocr_part}Question: {question}"
        answer = self.llm.invoke([("system", QA_SYSTEM), ("user", user)]).content.strip()
        return answer, hits


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def print_extraction(res):
    print(f"\n=== {res['receipt']}  [{res['mode']}]  store={res['store']}  "
          f"matched_reference={res['matched_reference']}  ({res['latency_s']}s)")
    if res["retrieved"]:
        print("    retrieved: " + ", ".join(f"{r['receipt']}#{r['part']} (d={r['distance']:.3f})"
                                         for r in res["retrieved"]))
    for name, price in res["items"]:
        print(f"    {name:<40} {price:>8.2f}")
    print(f"    {'sum of items':<40} {sum(p for _, p in res['items']):>8.2f}   "
          f"(LLM subtotal={res['subtotal']}, total={res['total']})")
    if res.get("error"):
        print(f"    PARSE ERROR: {res['error']}")


def run_extraction(rag, mode, only=None, save=True):
    ocr_blocks = rev.split_receipt_blocks(OCR_PATH)
    gt = rev.load_ground_truth(TRUE_PATH)
    results = []
    for name, ocr_text in ocr_blocks.items():
        if only and name != only:
            continue
        res = rag.extract_items(name, ocr_text, mode=mode)
        print_extraction(res)
        results.append(res)

    preds = {r["receipt"]: r["items"] for r in results}
    gt_sel = {k: v for k, v in gt.items() if k in preds}
    rows, overall = rev.evaluate(preds, gt_sel)
    rev.print_report(f"LLM ({CHAT_MODEL}) item extraction, mode={mode}", rows, overall)

    # same receipts, Tesseract heuristic parser, for comparison
    csv_path = os.path.join(HERE, "shopping_summary.csv")
    if os.path.exists(csv_path):
        tess = rev.load_shopping_summary(csv_path, list(gt.keys()))
        rows_t, overall_t = rev.evaluate({k: tess.get(k, []) for k in gt_sel}, gt_sel)
        rev.print_report("Tesseract + heuristic parser (shopping_summary.csv), same receipts", rows_t, overall_t)

    if save:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        suffix = f"_{only.replace('.jpg', '')}" if only else ""
        path = os.path.join(RESULTS_DIR, f"rag_extraction_{mode}{suffix}.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"mode": mode, "chat_model": CHAT_MODEL, "embedding_model": EMBED_MODEL, "k": rag.k,
                       "overall": overall, "per_receipt": rows, "results": results}, fh, indent=2)
        print(f"\nSaved {path}")
    return results, overall


def main():
    ap = argparse.ArgumentParser(description="RAG (gpt-oss + Chroma) over receipt transcriptions to clean OCR output")
    ap.add_argument("question", nargs="*", help="free-form question (omit for interactive mode)")
    ap.add_argument("--build", action="store_true", help="build/verify the Chroma index and exit")
    ap.add_argument("--rebuild", action="store_true", help="force re-indexing")
    ap.add_argument("--extract", action="store_true", help="list purchased items for every OCR receipt and evaluate")
    ap.add_argument("--mode", choices=["rag", "no-rag", "leave-one-out"], default="rag")
    ap.add_argument("--receipt", default=None, help="only this receipt (e.g. 3.jpg) with --extract")
    ap.add_argument("--ocr-receipt", default=None, help="attach this receipt's OCR text to a question")
    ap.add_argument("--k", type=int, default=TOP_K)
    ap.add_argument("--reasoning", default="medium", choices=["low", "medium", "high"])
    ap.add_argument("--show-chunks", action="store_true")
    args = ap.parse_args()

    if args.build:
        load_index(rebuild=args.rebuild)
        return
    if not os.path.exists(OCR_PATH):
        raise SystemExit(f"{OCR_PATH} not found. Run text_extraction.py first.")

    rag = ReceiptRAG(k=args.k, rebuild=args.rebuild, reasoning_effort=args.reasoning)

    if args.extract:
        run_extraction(rag, args.mode, only=args.receipt)
        return

    ocr_blocks = rev.split_receipt_blocks(OCR_PATH)
    ocr_text = ocr_blocks.get(args.ocr_receipt) if args.ocr_receipt else None
    if args.ocr_receipt and ocr_text is None:
        raise SystemExit(f"No OCR block named {args.ocr_receipt}; options: {list(ocr_blocks)}")

    def answer(q):
        ans, hits = rag.ask(q, args.ocr_receipt, ocr_text)
        print(f"\nQ: {q}" + (f"   [with OCR text of {args.ocr_receipt}]" if ocr_text else ""))
        print(f"A: {ans}")
        print("   retrieved: " + ", ".join(f"{d.metadata['receipt']}#{d.metadata['part']} (d={s:.3f})" for d, s in hits))
        if args.show_chunks:
            for d, _ in hits:
                print("\n   --- " + d.page_content.replace("\n", "\n   "))

    if args.question:
        answer(" ".join(args.question))
        return
    print("\nAsk about the receipts (empty line or Ctrl-D to quit).")
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        answer(q)


if __name__ == "__main__":
    sys.exit(main())
