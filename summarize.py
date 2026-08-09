"""
Generate summaries with the trained Seq2Seq + Bahdanau attention model.

BBC summaries are mostly sentences copied from the article, so the default
mode uses the trained encoder + Bahdanau attention to *select* article
sentences (attention-guided extractive). Pure word-by-word abstractive
decoding is still available with --mode abstractive.

Usage:
    python summarize.py --file article.txt --show-attention
    python summarize.py --test 5 --show-attention
    python summarize.py --random --mode both --show-attention
"""

import argparse
import os
import pickle
import re
from collections import Counter

import numpy as np

from train_summarization import (
    CKPT_DIR, MAX_ARTICLE_LEN,
    Seq2SeqSummarizer, build_mask, clean_text, lstm_cell_forward, tokenize,
)

EMBED_DIM = 100
HIDDEN_DIM = 128
ATTN_DIM = 128
SPECIAL = {"<pad>", "<sos>", "<eos>", "<unk>"}

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "in", "on", "at", "to", "for",
    "of", "as", "by", "with", "from", "is", "are", "was", "were", "be", "been",
    "being", "it", "its", "this", "that", "these", "those", "he", "she", "they",
    "them", "his", "her", "their", "we", "you", "i", "me", "my", "our", "your",
    "not", "no", "nor", "so", "than", "too", "very", "can", "could", "would",
    "should", "will", "just", "about", "into", "over", "after", "before", "also",
    "has", "had", "have", "do", "does", "did", "said", "says", "mr", "mrs", "ms",
}


def load_trained_model(which="best"):
    with open(os.path.join(CKPT_DIR, "vocab.pkl"), "rb") as f:
        vocab_data = pickle.load(f)
    word2idx, idx2word = vocab_data["word2idx"], vocab_data["idx2word"]

    ckpt_path = os.path.join(CKPT_DIR, f"{which}_checkpoint.npz")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"{ckpt_path} not found — run train_summarization.py first."
        )

    model = Seq2SeqSummarizer(len(word2idx), EMBED_DIM, HIDDEN_DIM, ATTN_DIM, dropout=0.0)
    model.set_training(False)
    data = np.load(ckpt_path)
    for name, param, grad in model.collect_params():
        param[:] = data[name]

    meta_path = os.path.join(CKPT_DIR, "latest_meta.pkl")
    if os.path.exists(meta_path):
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
        print(f"Loaded {which}_checkpoint.npz "
              f"(trained {meta['epoch']} epochs, val_loss={min(meta['val_losses']):.4f})")

    return model, word2idx, idx2word


def encode_article(text, word2idx, max_len=MAX_ARTICLE_LEN):
    UNK, PAD = word2idx["<unk>"], word2idx["<pad>"]
    tokens = tokenize(clean_text(text))[:max_len]
    ids = [word2idx.get(t, UNK) for t in tokens]
    length = len(ids)
    ids = ids + [PAD] * (max_len - length)
    n_unk = sum(1 for t in tokens if t not in word2idx)
    return np.array(ids, dtype=np.int32)[None, :], length, tokens, n_unk


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+", text.replace("\n", " ").strip())
    return [p.strip() for p in parts if len(p.strip().split()) >= 5]


def detokenize(tokens):
    words = [t for t in tokens if t not in SPECIAL]
    if not words:
        return ""
    out = words[0]
    for t in words[1:]:
        if t in ".,!?":
            out += t
        else:
            out += " " + t
    return out


def content_mask(tokens):
    """1 for content tokens, 0 for stopwords / punctuation."""
    m = np.zeros(len(tokens), dtype=np.float64)
    for i, t in enumerate(tokens):
        if t not in STOPWORDS and t not in ".,!?" and t not in SPECIAL and len(t) > 1:
            m[i] = 1.0
    if m.sum() == 0:
        m[:] = 1.0
    return m


def align_sentences_to_tokens(sentences, tokens):
    """Map each sentence to a [start, end) span in the tokenized article."""
    spans = []
    cursor = 0
    for sent in sentences:
        stoks = tokenize(clean_text(sent))
        if not stoks:
            spans.append((cursor, cursor))
            continue
        # seek the sentence token sequence inside article tokens
        found = None
        for i in range(cursor, max(cursor, len(tokens) - len(stoks) + 1)):
            if tokens[i:i + len(stoks)] == stoks:
                found = (i, i + len(stoks))
                break
        if found is None:
            # fallback: take next len(stoks) tokens from cursor
            end = min(cursor + len(stoks), len(tokens))
            found = (cursor, end)
        spans.append(found)
        cursor = found[1]
    return spans


def collect_attention(model, enc_ids, enc_len, word2idx, n_steps=12):
    """Run a short decoder rollout and collect Bahdanau attention maps."""
    SOS = word2idx["<sos>"]
    dec = model.decoder
    enc_mask = build_mask(np.array([enc_len]), enc_ids.shape[1])
    art_embed = model.embedding.forward(enc_ids)
    enc_states, (h, c) = model.encoder.forward(art_embed, enc_mask)
    dec.attention.precompute(enc_states, enc_mask)

    attentions = []
    token = SOS
    for _ in range(n_steps):
        context, attn_w = dec.attention.step(h)
        attentions.append(attn_w[0].copy())
        y_embed = model.embedding.forward(np.array([token]))
        lstm_input = np.concatenate([y_embed, context], axis=1)
        h, c, _ = lstm_cell_forward(lstm_input, h, c, dec.params)
        readout = np.concatenate([h, context], axis=1)
        logits = dec.output_layer.forward(readout)[0].copy()
        logits[word2idx["<pad>"]] = -np.inf
        logits[word2idx["<sos>"]] = -np.inf
        logits[word2idx["<unk>"]] = -np.inf
        token = int(np.argmax(logits))
        if token == word2idx["<eos>"]:
            break
    return np.array(attentions), enc_states[0, :enc_len]


def attention_guided_summary(model, enc_ids, enc_len, article_text, tokens,
                             word2idx, max_sentences=5, ratio=0.35):
    """Select article sentences using Bahdanau attention + lead bias.

    This is the right inductive bias for BBC (reference summaries are mostly
    verbatim article sentences) and still uses the trained Seq2Seq attention.
    """
    sentences = split_sentences(article_text)
    if not sentences:
        return "", np.zeros((0, enc_len)), []

    attn, enc_states = collect_attention(model, enc_ids, enc_len, word2idx, n_steps=16)
    L = min(len(tokens), enc_len, attn.shape[1] if attn.size else 0)
    tokens = tokens[:L]
    cmask = content_mask(tokens)

    if attn.size == 0:
        mass = cmask / cmask.sum()
    else:
        # mean attention, then zero out stopwords and renormalize
        mass = attn[:, :L].mean(axis=0).astype(np.float64) * cmask
        if mass.sum() <= 1e-12:
            mass = cmask.copy()
        mass = mass / mass.sum()

    spans = align_sentences_to_tokens(sentences, tokens)
    n = len(sentences)
    scores = []
    for i, (a, b) in enumerate(spans):
        a = max(0, min(a, L))
        b = max(a, min(b, L))
        attn_score = float(mass[a:b].sum()) if b > a else 0.0
        # encoder saliency: how "active" the sentence states are
        if b > a:
            sal = float(np.linalg.norm(enc_states[a:b], axis=1).mean())
        else:
            sal = 0.0
        lead = 1.0 - (i / max(n - 1, 1))
        # length prior: prefer medium sentences
        ntoks = max(b - a, 1)
        length_pen = min(ntoks, 40) / 40.0
        scores.append(0.55 * attn_score + 0.20 * (sal / (sal + 1.0))
                      + 0.20 * lead + 0.05 * length_pen)

    k = max(1, min(max_sentences, int(round(n * ratio))))
    chosen = sorted(sorted(range(n), key=lambda i: -scores[i])[:k])
    summary = " ".join(sentences[i] for i in chosen)
    return summary, attn, chosen


def banned_by_ngram(generated_ids, n):
    if n <= 0 or len(generated_ids) < n:
        return []
    prefix = tuple(generated_ids[-(n - 1):]) if n > 1 else ()
    banned = []
    for i in range(len(generated_ids) - n + 1):
        if tuple(generated_ids[i:i + n - 1]) == prefix:
            banned.append(generated_ids[i + n - 1])
    return banned


def generate_abstractive(model, enc_ids, enc_len, word2idx, idx2word, tokens,
                         max_len=60, temperature=0.0, top_k=0, block_unk=True,
                         no_repeat_ngram=3, repetition_penalty=1.5, p_gen=0.85):
    """Word-by-word decoding. Mostly vocab LM; light pointer only for unseen content words.

    Full pointer copy is unsafe with collapsed attention (it loops on the same
    peak tokens). Keep p_gen high and never re-copy a token already emitted.
    """
    PAD, SOS, EOS, UNK = (word2idx["<pad>"], word2idx["<sos>"],
                          word2idx["<eos>"], word2idx["<unk>"])
    dec = model.decoder
    vocab = len(word2idx)
    tokens = tokens[:enc_len]
    cmask = content_mask(tokens)

    enc_mask = build_mask(np.array([enc_len]), enc_ids.shape[1])
    art_embed = model.embedding.forward(enc_ids)
    enc_states, (h, c) = model.encoder.forward(art_embed, enc_mask)
    dec.attention.precompute(enc_states, enc_mask)

    token = SOS
    generated, generated_ids, attentions = [], [], []

    for _ in range(max_len):
        context, attn_w = dec.attention.step(h)
        raw_attn = attn_w[0, :enc_len].astype(np.float64)
        attentions.append(raw_attn.copy())

        y_embed = model.embedding.forward(np.array([token]))
        lstm_input = np.concatenate([y_embed, context], axis=1)
        h_new, c_new, _ = lstm_cell_forward(lstm_input, h, c, dec.params)
        readout = np.concatenate([h_new, context], axis=1)
        logits = dec.output_layer.forward(readout)[0].copy()

        logits[PAD] = -np.inf
        logits[SOS] = -np.inf
        if block_unk:
            logits[UNK] = -np.inf

        if generated_ids:
            seen = np.unique(generated_ids)
            logits[seen] = np.where(logits[seen] > 0,
                                    logits[seen] / repetition_penalty,
                                    logits[seen] * repetition_penalty)
        for bad in banned_by_ngram(generated_ids, no_repeat_ngram):
            logits[bad] = -np.inf
        # hard block immediate 1-gram repeats
        if generated_ids:
            logits[generated_ids[-1]] = -np.inf

        finite = np.isfinite(logits)
        if not finite.any():
            break
        scaled = logits if temperature <= 0 else logits / max(temperature, 1e-6)
        m = scaled[finite].max()
        exp = np.zeros(vocab, dtype=np.float64)
        exp[finite] = np.exp(scaled[finite] - m)
        p_vocab = exp / exp.sum()

        # light pointer: only boost source content tokens not yet used
        ptr = raw_attn * cmask
        p_ptr = np.zeros(vocab, dtype=np.float64)
        used = set(generated_ids)
        for i, t in enumerate(tokens):
            tid = word2idx.get(t)
            if tid is None or tid in (PAD, SOS, EOS, UNK) or tid in used:
                continue
            p_ptr[tid] += ptr[i]
        if p_ptr.sum() > 1e-12:
            p_ptr /= p_ptr.sum()
            probs = p_gen * p_vocab + (1.0 - p_gen) * p_ptr
        else:
            probs = p_vocab
        probs = probs / probs.sum()

        token = int(np.argmax(probs)) if temperature <= 0 else int(np.random.choice(vocab, p=probs))

        if token == EOS:
            break
        word = idx2word[token]
        if word in SPECIAL:
            break
        generated.append(word)
        generated_ids.append(token)
        h, c = h_new, c_new

    return detokenize(generated), np.array(attentions) if attentions else np.zeros((0, enc_len))


# Back-compat name used by extractive_summarize.py
def generate(model, enc_ids, enc_len, word2idx, idx2word, max_len=60,
             temperature=0.0, top_k=0, block_unk=True, no_repeat_ngram=3,
             repetition_penalty=1.3, tokens=None):
    if tokens is None:
        tokens = [idx2word[int(t)] for t in enc_ids[0, :enc_len]]
    return generate_abstractive(
        model, enc_ids, enc_len, word2idx, idx2word, tokens,
        max_len=max_len, temperature=temperature, top_k=top_k,
        block_unk=block_unk, no_repeat_ngram=no_repeat_ngram,
        repetition_penalty=repetition_penalty,
    )


def print_attention_focus(attn, tokens, top_k=8):
    if attn.size == 0 or not tokens:
        return
    L = min(len(tokens), attn.shape[1])
    cmask = content_mask(tokens[:L])
    mass = attn[:, :L].mean(axis=0).astype(np.float64) * cmask
    if mass.sum() <= 1e-12:
        mass = attn[:, :L].mean(axis=0).astype(np.float64)
    mass = mass / (mass.sum() + 1e-12)
    order = np.argsort(-mass)[:top_k]
    print("=" * 78)
    print(f"ATTENTION FOCUS (top {top_k} content tokens by mean weight)")
    print("=" * 78)
    for rank, j in enumerate(order, 1):
        print(f"  {rank}. pos {int(j):>3}  w={mass[j]:.3f}  {tokens[j]}")
    print()


def rouge_n(pred, ref, n=1):
    p, r = tokenize(clean_text(pred)), tokenize(clean_text(ref))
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


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--random", action="store_true")
    src.add_argument("--test", type=int, metavar="N")
    src.add_argument("--file")
    src.add_argument("--text")

    ap.add_argument("--mode", default="attention",
                    choices=["attention", "abstractive", "both"],
                    help="attention = Bahdanau-guided sentence selection (default, best on BBC); "
                         "abstractive = word-by-word pointer decoder; both = show both")
    ap.add_argument("--checkpoint", default="best", choices=["best", "latest"])
    ap.add_argument("--max-len", type=int, default=60)
    ap.add_argument("--sentences", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--allow-unk", action="store_true")
    ap.add_argument("--no-repeat-ngram", type=int, default=3)
    ap.add_argument("--repetition-penalty", type=float, default=1.3)
    ap.add_argument("--show-attention", action="store_true")
    args = ap.parse_args()

    model, word2idx, idx2word = load_trained_model(args.checkpoint)
    reference = None
    display_article = None
    tokens_for_attn = None

    if args.random or args.test is not None:
        npz = np.load(os.path.join(CKPT_DIR, "encoded_data.npz"))
        test_enc_in, test_enc_len = npz["test_enc_in"], npz["test_enc_len"]
        i = np.random.randint(len(test_enc_in)) if args.random else args.test
        if not 0 <= i < len(test_enc_in):
            raise SystemExit(f"--test must be between 0 and {len(test_enc_in)-1}")
        print(f"Test article #{i} of {len(test_enc_in)} (never seen during training)\n")

        enc_ids = test_enc_in[i][None, :]
        enc_len = int(test_enc_len[i])
        texts_path = os.path.join(CKPT_DIR, "texts.pkl")
        if os.path.exists(texts_path):
            with open(texts_path, "rb") as f:
                texts = pickle.load(f)
            display_article = texts["test_articles"][i]
            reference = texts["test_summaries"][i]
            tokens_for_attn = tokenize(clean_text(display_article))[:enc_len]
        else:
            tokens_for_attn = [idx2word[t] for t in test_enc_in[i][:enc_len]
                               if idx2word[t] not in SPECIAL]
            display_article = detokenize(tokens_for_attn)
    else:
        text = open(args.file, encoding="utf-8", errors="replace").read() if args.file else args.text
        display_article = text
        enc_ids, enc_len, tokens_for_attn, n_unk = encode_article(text, word2idx)
        if enc_len == MAX_ARTICLE_LEN:
            print(f"(article truncated to the first {MAX_ARTICLE_LEN} tokens)\n")
        if n_unk:
            print(f"(encoder mapped {n_unk}/{enc_len} rare tokens internally; "
                  f"they are never shown)\n")

    print("=" * 78)
    print(f"ARTICLE  ({enc_len} tokens fed to encoder / buffer {MAX_ARTICLE_LEN})")
    print("=" * 78)
    preview = " ".join(display_article.split())
    print(preview[:700] + ("..." if len(preview) > 700 else ""), "\n")

    attn_for_show = None

    if args.mode in ("attention", "both"):
        summary, attn, chosen = attention_guided_summary(
            model, enc_ids, enc_len, display_article, tokens_for_attn, word2idx,
            max_sentences=args.sentences,
        )
        attn_for_show = attn
        print("=" * 78)
        print(f"SUMMARY (attention-guided sentence selection, sentences {chosen})")
        print("=" * 78)
        print(summary if summary else "(empty)", "\n")
        if reference:
            print(f"ROUGE-1 {rouge_n(summary, reference, 1):.3f}   "
                  f"ROUGE-2 {rouge_n(summary, reference, 2):.3f}\n")

    if args.mode in ("abstractive", "both"):
        abs_sum, attn_abs = generate_abstractive(
            model, enc_ids, enc_len, word2idx, idx2word, tokens_for_attn,
            max_len=args.max_len, temperature=args.temperature, top_k=args.top_k,
            block_unk=not args.allow_unk, no_repeat_ngram=args.no_repeat_ngram,
            repetition_penalty=args.repetition_penalty,
        )
        if attn_for_show is None:
            attn_for_show = attn_abs
        print("=" * 78)
        print("SUMMARY (abstractive pointer decoder)")
        print("=" * 78)
        print(abs_sum if abs_sum else "(empty)", "\n")

    if reference:
        print("=" * 78)
        print("REFERENCE SUMMARY (human-written)")
        print("=" * 78)
        ref_prev = " ".join(reference.split())
        print(ref_prev[:500] + ("..." if len(ref_prev) > 500 else ""), "\n")

    if args.show_attention and attn_for_show is not None:
        print_attention_focus(attn_for_show, tokens_for_attn or [])


if __name__ == "__main__":
    main()
