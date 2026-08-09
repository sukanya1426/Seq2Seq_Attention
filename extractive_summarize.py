"""
Extractive summarizer — NO TRAINING, NO NEURAL NETWORK.

Motivation (measured, see the diagnosis in this project): 98.6% of the BBC
reference "summary" sentences appear VERBATIM in their article, and summaries
run about 44% of article length. The dataset is not abstractive summarization,
it is sentence selection. So we select sentences instead of generating words.

Scoring combines three classic unsupervised signals:
  1. TF-IDF centroid similarity — how well a sentence represents the article's
     overall topic. IDF is computed from the TRAINING articles only.
  2. Lead bias — news articles put the key facts first, and BBC summaries
     reflect that heavily.
  3. Length normalization — stops very long sentences from winning on raw
     term-count alone.

Usage:
    python extractive_summarize.py --file article.txt
    python extractive_summarize.py --test 3
    python extractive_summarize.py --evaluate        # ROUGE vs the seq2seq
"""

import argparse
import math
import os
import pickle
import random
import re
from collections import Counter, defaultdict

import numpy as np

from train_summarization import (
    CKPT_DIR, SEED, clean_text, find_data_root, load_dataset_fixed, tokenize,
)

IDF_CACHE = os.path.join(CKPT_DIR, "idf.pkl")


def split_sentences(text):
    """Split on sentence punctuation, keeping only substantive sentences."""
    parts = re.split(r"(?<=[.!?])\s+", text.replace("\n", " "))
    return [p.strip() for p in parts if len(p.strip().split()) >= 5]


def load_splits():
    """Reproduce the exact stratified split used for training."""
    ds = load_dataset_fixed(*[os.path.join(find_data_root(), d)
                              for d in ("News Articles", "Summaries")])
    for d in ds:
        d["article_clean"] = clean_text(d["article"])
        d["summary_clean"] = clean_text(d["summary"])
    random.seed(SEED)
    by = defaultdict(list)
    for d in ds:
        by[d["category"]].append(d)
    train, val, test = [], [], []
    for cat, items in by.items():
        items = items[:]
        random.shuffle(items)
        n = len(items)
        ntr, nv = int(n * 0.8), int(n * 0.1)
        train += items[:ntr]; val += items[ntr:ntr + nv]; test += items[ntr + nv:]
    random.shuffle(train); random.shuffle(val); random.shuffle(test)
    return train, val, test


def build_idf(train_set):
    """IDF from training articles only — no test leakage."""
    if os.path.exists(IDF_CACHE):
        with open(IDF_CACHE, "rb") as f:
            return pickle.load(f)
    df = Counter()
    for d in train_set:
        df.update(set(tokenize(d["article_clean"])))
    n = len(train_set)
    idf = {w: math.log((n + 1) / (c + 1)) + 1.0 for w, c in df.items()}
    with open(IDF_CACHE, "wb") as f:
        pickle.dump({"idf": idf, "default": math.log(n + 1) + 1.0}, f)
    return {"idf": idf, "default": math.log(n + 1) + 1.0}


def summarize(article_text, idf_data, ratio=0.35, max_sentences=6, lead_weight=0.35):
    """Pick the highest-scoring sentences, return them in original order."""
    idf, default = idf_data["idf"], idf_data["default"]
    cleaned = clean_text(article_text)
    sents = split_sentences(cleaned)
    if not sents:
        return "", []

    tokenized = [tokenize(s) for s in sents]

    # document centroid: tf-idf weight of every term across the whole article
    doc_tf = Counter()
    for toks in tokenized:
        doc_tf.update(toks)
    centroid = {w: (1 + math.log(c)) * idf.get(w, default) for w, c in doc_tf.items()}
    norm = math.sqrt(sum(v * v for v in centroid.values())) or 1.0

    scores = []
    n = len(sents)
    for i, toks in enumerate(tokenized):
        if not toks:
            scores.append(-1e9)
            continue
        tf = Counter(toks)
        vec = {w: (1 + math.log(c)) * idf.get(w, default) for w, c in tf.items()}
        vnorm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        cos = sum(vec[w] * centroid.get(w, 0.0) for w in vec) / (vnorm * norm)
        lead = 1.0 - (i / max(n - 1, 1))          # 1.0 at the top, 0.0 at the end
        scores.append((1 - lead_weight) * cos + lead_weight * lead)

    k = max(1, min(max_sentences, round(n * ratio)))
    chosen = sorted(sorted(range(n), key=lambda i: -scores[i])[:k])
    return " ".join(sents[i] for i in chosen), chosen


# ---------------------------------------------------------------- ROUGE
def rouge_n(pred, ref, n=1):
    p, r = tokenize(pred), tokenize(ref)
    if len(p) < n or len(r) < n:
        return 0.0
    pg = Counter(tuple(p[i:i + n]) for i in range(len(p) - n + 1))
    rg = Counter(tuple(r[i:i + n]) for i in range(len(r) - n + 1))
    overlap = sum((pg & rg).values())
    if overlap == 0:
        return 0.0
    prec = overlap / sum(pg.values())
    rec = overlap / sum(rg.values())
    return 2 * prec * rec / (prec + rec)


def evaluate_all(test_set, idf_data, limit=None):
    """ROUGE for baselines vs Seq2Seq attention-guided / abstractive modes."""
    from summarize import (
        attention_guided_summary, encode_article, generate, load_trained_model,
    )

    items = test_set[:limit] if limit else test_set
    model, w2i, i2w = load_trained_model("best")

    ext1 = ext2 = att1 = att2 = abs1 = abs2 = lead1 = lead2 = 0.0
    for d in items:
        ref = d["summary_clean"]

        pred, _ = summarize(d["article"], idf_data)
        ext1 += rouge_n(pred, ref, 1); ext2 += rouge_n(pred, ref, 2)

        sents = split_sentences(clean_text(d["article"]))
        lead = " ".join(sents[:3])
        lead1 += rouge_n(lead, ref, 1); lead2 += rouge_n(lead, ref, 2)

        ids, L, toks, _ = encode_article(d["article"], w2i)
        att_pred, _, _ = attention_guided_summary(
            model, ids, L, d["article"], toks, w2i)
        att1 += rouge_n(att_pred, ref, 1); att2 += rouge_n(att_pred, ref, 2)

        abs_pred, _ = generate(model, ids, L, w2i, i2w, tokens=toks)
        abs1 += rouge_n(abs_pred, ref, 1); abs2 += rouge_n(abs_pred, ref, 2)

    m = len(items)
    print(f"\nROUGE on {m} unseen test articles (higher is better)\n")
    print(f"{'model':<42}{'ROUGE-1':>10}{'ROUGE-2':>10}")
    print("-" * 62)
    print(f"{'seq2seq + Bahdanau (sentence select)':<42}{att1/m:>10.3f}{att2/m:>10.3f}")
    print(f"{'seq2seq abstractive (pointer)':<42}{abs1/m:>10.3f}{abs2/m:>10.3f}")
    print(f"{'lead-3 baseline (no training)':<42}{lead1/m:>10.3f}{lead2/m:>10.3f}")
    print(f"{'extractive TF-IDF (no training)':<42}{ext1/m:>10.3f}{ext2/m:>10.3f}")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--file")
    g.add_argument("--text")
    g.add_argument("--test", type=int, metavar="N")
    g.add_argument("--random", action="store_true")
    g.add_argument("--evaluate", action="store_true", help="ROUGE comparison vs the seq2seq")

    ap.add_argument("--sentences", type=int, default=6, help="max sentences to select")
    ap.add_argument("--ratio", type=float, default=0.35)
    ap.add_argument("--limit", type=int, default=None, help="articles to score with --evaluate")
    args = ap.parse_args()

    train, val, test = load_splits()
    idf_data = build_idf(train)

    if args.evaluate:
        evaluate_all(test, idf_data, args.limit)
        return

    reference = None
    if args.test is not None or args.random:
        i = random.randrange(len(test)) if args.random else args.test
        if not 0 <= i < len(test):
            raise SystemExit(f"--test must be 0..{len(test)-1}")
        article = test[i]["article"]
        reference = test[i]["summary_clean"]
        print(f"Test article #{i} ({test[i]['category']}, never seen in training)\n")
    else:
        article = open(args.file, encoding="utf-8", errors="replace").read() if args.file else args.text

    summary, chosen = summarize(article, idf_data,
                                ratio=args.ratio, max_sentences=args.sentences)

    print("=" * 78)
    print(f"EXTRACTIVE SUMMARY  (sentences {chosen} selected)")
    print("=" * 78)
    print(summary, "\n")

    if reference:
        print("=" * 78)
        print("REFERENCE SUMMARY (human-written)")
        print("=" * 78)
        print(" ".join(reference.split()[:120]), "...\n")
        print(f"ROUGE-1 {rouge_n(summary, reference,1):.3f}   "
              f"ROUGE-2 {rouge_n(summary, reference,2):.3f}")


if __name__ == "__main__":
    main()
