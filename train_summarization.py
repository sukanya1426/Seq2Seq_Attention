"""
Text summarization with Seq2Seq + Bahdanau attention (NumPy only, CPU).

Trains on the BBC News Summary dataset. Long article buffers keep Bahdanau
attention useful; training uses dropout + attention weight decay for stability.

Usage:
    python train_summarization.py                # preprocess + train
    python train_summarization.py --benchmark    # timing only, no training
    python train_summarization.py --epochs 5
"""

import argparse
import os
import re
import time
import pickle
import random
from collections import Counter, defaultdict

import numpy as np

# ============================================================
# Precision: the single change that makes this ~2x faster
# ============================================================
DTYPE = np.float32

# sigmoid() clips its input before exp(). float64 tolerates exp(500); float32
# overflows past exp(88). Clipping at 80 is still far into saturation
# (sigmoid(-80) = 1.8e-35), so this changes no result, it just avoids inf.
SIGMOID_CLIP = 80.0

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(HERE, "checkpoints")
os.makedirs(CKPT_DIR, exist_ok=True)

CATEGORIES = ["business", "entertainment", "politics", "sport", "tech"]


def find_data_root(explicit=None):
    """Locate the folder holding 'News Articles' and 'Summaries'.

    The Kaggle download nests a duplicate 'BBC News Summary' folder inside
    itself, so check both levels.
    """
    candidates = []
    if explicit:
        candidates.append(explicit)
    candidates += [
        os.path.join(HERE, "BBC News Summary"),
        os.path.join(HERE, "BBC News Summary", "BBC News Summary"),
        HERE,
    ]
    for c in candidates:
        if os.path.isdir(os.path.join(c, "News Articles")) and \
           os.path.isdir(os.path.join(c, "Summaries")):
            return c
    raise FileNotFoundError(
        "Could not find a folder containing both 'News Articles' and "
        "'Summaries'. Pass one with --data-root."
    )


# ============================================================
# STEP 1-3: Load, clean, split, tokenize, encode
# ============================================================
def read_text_file_fixed(path):
    with open(path, "rb") as f:
        raw = f.read()
    try:
        return raw.decode("utf-8").strip()
    except UnicodeDecodeError:
        return raw.decode("latin-1").strip()


def load_dataset_fixed(articles_dir, summaries_dir):
    data = []
    for cat in CATEGORIES:
        art_dir = os.path.join(articles_dir, cat)
        sum_dir = os.path.join(summaries_dir, cat)
        for fname in sorted(os.listdir(art_dir)):
            art_path = os.path.join(art_dir, fname)
            sum_path = os.path.join(sum_dir, fname)
            if not os.path.exists(sum_path):
                continue
            article_text = read_text_file_fixed(art_path)
            summary_text = read_text_file_fixed(sum_path)
            if article_text and summary_text:
                data.append({"category": cat, "filename": fname,
                             "article": article_text, "summary": summary_text})
    return data


def clean_text(text):
    text = text.replace("\n", " ")
    # Normalize curly quotes / dashes so names and contractions stay readable
    text = (text.replace("\u2019", "'").replace("\u2018", "'")
                .replace("\u201c", '"').replace("\u201d", '"')
                .replace("\u2013", "-").replace("\u2014", "-"))
    text = re.sub(r"[^a-zA-Z0-9.,!?'£$%\-\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()


def tokenize(text):
    # words (incl. hyphenated) + sentence punctuation as separate tokens
    return re.findall(r"[a-z0-9£$%]+(?:-[a-z0-9£$%]+)*|[.,!?]", text)


VOCAB_SIZE_TARGET = 12000   # fewer rare words become <unk>
MAX_ARTICLE_LEN = 600       # long enough for attention to matter
MAX_SUMMARY_LEN = 100       # full summary headroom (not a tiny buffer)
DROPOUT = 0.3
ATTN_WEIGHT_DECAY = 0.05


def _cache_is_current(vocab_path):
    if not os.path.exists(vocab_path):
        return False
    with open(vocab_path, "rb") as f:
        meta = pickle.load(f)
    return (
        meta.get("MAX_ARTICLE_LEN") == MAX_ARTICLE_LEN
        and meta.get("MAX_SUMMARY_LEN") == MAX_SUMMARY_LEN
        and meta.get("VOCAB_SIZE_TARGET") == VOCAB_SIZE_TARGET
        and len(meta.get("word2idx", {})) <= VOCAB_SIZE_TARGET
    )


def preprocess(data_root):
    """Runs the notebook's STEP 1-3 and caches the result to checkpoints/."""
    vocab_path = os.path.join(CKPT_DIR, "vocab.pkl")
    npz_path = os.path.join(CKPT_DIR, "encoded_data.npz")
    texts_path = os.path.join(CKPT_DIR, "texts.pkl")

    if os.path.exists(vocab_path) and os.path.exists(npz_path) and _cache_is_current(vocab_path):
        print("Found cached vocab.pkl + encoded_data.npz — skipping preprocessing.")
        return
    if os.path.exists(vocab_path) or os.path.exists(npz_path):
        print("Cached data is outdated (new lengths/vocab) — rebuilding...")

    articles_dir = os.path.join(data_root, "News Articles")
    summaries_dir = os.path.join(data_root, "Summaries")

    t0 = time.time()
    dataset = load_dataset_fixed(articles_dir, summaries_dir)
    print(f"Loaded {len(dataset)} article-summary pairs in {time.time()-t0:.2f}s")

    for d in dataset:
        d["article_clean"] = clean_text(d["article"])
        d["summary_clean"] = clean_text(d["summary"])

    # ---------- Train/Val/Test split (stratified by category) ----------
    random.seed(SEED)
    by_cat = defaultdict(list)
    for d in dataset:
        by_cat[d["category"]].append(d)

    train_set, val_set, test_set = [], [], []
    for cat, items in by_cat.items():
        items = items[:]  # copy
        random.shuffle(items)
        n = len(items)
        n_train = int(n * 0.8)
        n_val = int(n * 0.1)
        train_set += items[:n_train]
        val_set += items[n_train:n_train + n_val]
        test_set += items[n_train + n_val:]

    random.shuffle(train_set)
    random.shuffle(val_set)
    random.shuffle(test_set)
    print(f"Train: {len(train_set)}  Val: {len(val_set)}  Test: {len(test_set)}")

    # ---------- Build vocabulary from TRAIN split only ----------
    word_counter = Counter()
    for d in train_set:
        word_counter.update(tokenize(d["article_clean"]))
        word_counter.update(tokenize(d["summary_clean"]))

    special_tokens = ["<pad>", "<sos>", "<eos>", "<unk>"]
    most_common = [w for w, _ in word_counter.most_common(VOCAB_SIZE_TARGET - len(special_tokens))]
    vocab_list = special_tokens + most_common

    word2idx = {w: i for i, w in enumerate(vocab_list)}
    idx2word = {i: w for w, i in word2idx.items()}
    PAD, SOS, EOS, UNK = (word2idx["<pad>"], word2idx["<sos>"],
                          word2idx["<eos>"], word2idx["<unk>"])

    total_train_tokens = sum(word_counter.values())
    covered = sum(c for w, c in word_counter.most_common(VOCAB_SIZE_TARGET - len(special_tokens)))
    print(f"Vocab size: {len(vocab_list)}")
    print(f"Coverage of top-{VOCAB_SIZE_TARGET} words over train tokens: "
          f"{covered/total_train_tokens*100:.2f}%")

    # ---------- Encode to fixed-length index arrays ----------
    def encode_article(text, max_len=MAX_ARTICLE_LEN):
        tokens = tokenize(text)[:max_len]
        ids = [word2idx.get(t, UNK) for t in tokens]
        length = len(ids)
        ids = ids + [PAD] * (max_len - length)
        return np.array(ids, dtype=np.int32), length

    def encode_summary(text, max_len=MAX_SUMMARY_LEN):
        tokens = tokenize(text)[:max_len - 2]  # room for <sos> and <eos>
        ids = [SOS] + [word2idx.get(t, UNK) for t in tokens] + [EOS]
        length = len(ids)
        ids = ids + [PAD] * (max_len - length)
        return np.array(ids, dtype=np.int32), length

    def encode_split(split):
        enc_in, enc_len, dec_in, dec_len = [], [], [], []
        for d in split:
            a_ids, a_len = encode_article(d["article_clean"])
            s_ids, s_len = encode_summary(d["summary_clean"])
            enc_in.append(a_ids); enc_len.append(a_len)
            dec_in.append(s_ids); dec_len.append(s_len)
        return (np.stack(enc_in), np.array(enc_len),
                np.stack(dec_in), np.array(dec_len))

    t0 = time.time()
    tr = encode_split(train_set)
    va = encode_split(val_set)
    te = encode_split(test_set)
    print(f"Encoded all splits in {time.time()-t0:.2f}s")
    print("Train encoder input shape:", tr[0].shape)
    print("Train decoder input shape:", tr[2].shape)

    with open(vocab_path, "wb") as f:
        pickle.dump({"word2idx": word2idx, "idx2word": idx2word,
                     "MAX_ARTICLE_LEN": MAX_ARTICLE_LEN,
                     "MAX_SUMMARY_LEN": MAX_SUMMARY_LEN,
                     "VOCAB_SIZE_TARGET": VOCAB_SIZE_TARGET}, f)

    np.savez(npz_path,
             train_enc_in=tr[0], train_enc_len=tr[1], train_dec_in=tr[2], train_dec_len=tr[3],
             val_enc_in=va[0], val_enc_len=va[1], val_dec_in=va[2], val_dec_len=va[3],
             test_enc_in=te[0], test_enc_len=te[1], test_dec_in=te[2], test_dec_len=te[3])

    # Keep human-readable originals so inference never has to print <unk>
    with open(texts_path, "wb") as f:
        pickle.dump({
            "test_articles": [d["article"] for d in test_set],
            "test_summaries": [d["summary"] for d in test_set],
            "test_articles_clean": [d["article_clean"] for d in test_set],
            "test_summaries_clean": [d["summary_clean"] for d in test_set],
        }, f)
    print("Saved vocab.pkl, encoded_data.npz, and texts.pkl to checkpoints/")


# ============================================================
# STEP 4: Core NN Primitives
# ============================================================

# ---------- Initialization helpers ----------
def xavier_init(fan_in, fan_out):
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return np.random.uniform(-limit, limit, size=(fan_in, fan_out)).astype(DTYPE)


def orthogonal_init(dim):
    # good for recurrent weight matrices (helps gradient stability over time steps)
    a = np.random.randn(dim, dim)
    q, _ = np.linalg.qr(a)
    return q.astype(DTYPE)


# ---------- Activations (value-based, since we cache outputs not inputs) ----------
def sigmoid(x):
    x = np.clip(x, -SIGMOID_CLIP, SIGMOID_CLIP)  # avoid overflow
    return 1.0 / (1.0 + np.exp(-x))


def dsigmoid_from_output(sig_out):
    return sig_out * (1.0 - sig_out)


def tanh_(x):
    return np.tanh(x)


def dtanh_from_output(tanh_out):
    return 1.0 - tanh_out ** 2


def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


# ---------- Embedding Layer ----------
class Embedding:
    def __init__(self, vocab_size, embed_dim):
        self.W = xavier_init(vocab_size, embed_dim)
        self.dW = np.zeros_like(self.W)

    def forward(self, indices):
        return self.W[indices]

    def backward(self, indices, dOut):
        # ACCUMULATES into dW — call zero_grad() once per batch before any forward/backward usage
        np.add.at(self.dW, indices, dOut)

    def zero_grad(self):
        self.dW.fill(0.0)


class DropoutEmbedding(Embedding):
    """Embedding + dropout on its output (training only).

    forward() is called twice per batch (article + teacher-forced summary) and
    backward() twice in reverse order, so masks pair as a stack.
    """

    def __init__(self, vocab_size, embed_dim, p=0.0):
        super().__init__(vocab_size, embed_dim)
        self.p = p
        self.training = True
        self._mask_stack = []

    def forward(self, indices):
        out = self.W[indices]
        if self.training and self.p > 0:
            mask = (np.random.rand(*out.shape) > self.p).astype(DTYPE) / (1.0 - self.p)
            self._mask_stack.append(mask)
            out = out * mask
        return out

    def backward(self, indices, dOut):
        if self.training and self.p > 0:
            dOut = dOut * self._mask_stack.pop()
        np.add.at(self.dW, indices, dOut)


# ---------- Dense (Linear) Layer ----------
class Dense:
    def __init__(self, in_dim, out_dim, bias=True):
        self.W = xavier_init(in_dim, out_dim)
        self.b = np.zeros(out_dim, dtype=DTYPE) if bias else None
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b) if bias else None
        self.cache = None

    def forward(self, x):
        # x: (..., in_dim)
        self.cache = x
        out = x @ self.W
        if self.b is not None:
            out = out + self.b
        return out

    def backward(self, dOut):
        x = self.cache
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        dOut2d = dOut.reshape(-1, dOut.shape[-1])

        self.dW = x2d.T @ dOut2d
        if self.b is not None:
            self.db = dOut2d.sum(axis=0)

        dx = dOut2d @ self.W.T
        return dx.reshape(orig_shape)

    def zero_grad(self):
        self.dW.fill(0.0)
        if self.db is not None:
            self.db.fill(0.0)


# ---------- Masked Softmax Cross-Entropy Loss ----------
def softmax_cross_entropy_loss(logits, targets, mask):
    """
    logits:  (batch, seq_len, vocab_size)
    targets: (batch, seq_len) int
    mask:    (batch, seq_len) 1.0 for real tokens, 0.0 for padding
    Returns: scalar loss (mean over valid tokens), dLogits (same shape as logits)
    """
    batch, seq_len, vocab_size = logits.shape
    probs = softmax(logits, axis=-1)

    flat_probs = probs.reshape(-1, vocab_size)
    flat_targets = targets.reshape(-1)
    flat_mask = mask.reshape(-1)

    n_valid = flat_mask.sum()
    log_likelihood = -np.log(flat_probs[np.arange(flat_probs.shape[0]), flat_targets] + 1e-9)
    loss = (log_likelihood * flat_mask).sum() / max(n_valid, 1)

    # Gradient: (softmax_output - one_hot) / n_valid, zeroed at padding
    dLogits = flat_probs.copy()
    dLogits[np.arange(dLogits.shape[0]), flat_targets] -= 1.0
    dLogits = dLogits * flat_mask[:, None] / max(n_valid, 1)
    dLogits = dLogits.reshape(batch, seq_len, vocab_size)

    return loss, dLogits


# ============================================================
# STEP 5: LSTM Cell (single time step) — forward + backward
# ============================================================
# Convention used everywhere else:
#   z = [x_t ; h_prev]  (x FIRST, then h)  -> shape (batch, input_dim + hidden_dim)
#   every gate weight W* has shape (input_dim + hidden_dim, hidden_dim)
# LSTMLayer.backward and Decoder.backward both slice dx_t as
#   dx_t[:, :input_dim]  -> input part, so the concat order above is required.

def lstm_cell_forward(x_t, h_prev, c_prev, params):
    """
    x_t:    (batch, input_dim)
    h_prev: (batch, hidden_dim)
    c_prev: (batch, hidden_dim)
    params: dict with Wf/bf, Wi/bi, Wo/bo, Wg/bg
    Returns: h_new, c_new, cache
    """
    z = np.concatenate([x_t, h_prev], axis=1)          # (batch, input_dim + hidden_dim)

    f = sigmoid(z @ params['Wf'] + params['bf'])       # forget gate
    i = sigmoid(z @ params['Wi'] + params['bi'])       # input gate
    o = sigmoid(z @ params['Wo'] + params['bo'])       # output gate
    g = tanh_(z @ params['Wg'] + params['bg'])         # candidate cell

    c_new = f * c_prev + i * g
    tanh_c = tanh_(c_new)
    h_new = o * tanh_c

    # We cache gate OUTPUTS (not pre-activations) because our derivative helpers
    # (dsigmoid_from_output / dtanh_from_output) are value-based.
    cache = (z, x_t.shape[1], f, i, o, g, c_prev, tanh_c)
    return h_new, c_new, cache


def lstm_cell_backward(dh, dc, cache, params):
    """
    dh: (batch, hidden_dim) -- grad w.r.t. h_new (already includes recurrent grad from t+1)
    dc: (batch, hidden_dim) -- grad w.r.t. c_new coming from t+1
    Returns: dx, dh_prev, dc_prev, grads   (grads is a dict keyed like params)
    """
    z, input_dim, f, i, o, g, c_prev, tanh_c = cache

    # h_new = o * tanh(c_new)
    do = dh * tanh_c
    dc_total = dc + dh * o * dtanh_from_output(tanh_c)

    # c_new = f * c_prev + i * g
    df = dc_total * c_prev
    di = dc_total * g
    dg = dc_total * i
    dc_prev = dc_total * f

    # through the gate nonlinearities
    da_f = df * dsigmoid_from_output(f)
    da_i = di * dsigmoid_from_output(i)
    da_o = do * dsigmoid_from_output(o)
    da_g = dg * dtanh_from_output(g)

    grads = {
        'Wf': z.T @ da_f, 'bf': da_f.sum(axis=0),
        'Wi': z.T @ da_i, 'bi': da_i.sum(axis=0),
        'Wo': z.T @ da_o, 'bo': da_o.sum(axis=0),
        'Wg': z.T @ da_g, 'bg': da_g.sum(axis=0),
    }

    dz = (da_f @ params['Wf'].T + da_i @ params['Wi'].T +
          da_o @ params['Wo'].T + da_g @ params['Wg'].T)

    dx = dz[:, :input_dim]
    dh_prev = dz[:, input_dim:]
    return dx, dh_prev, dc_prev, grads


class LSTMLayer:
    def __init__(self, input_dim, hidden_dim):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        concat_dim = input_dim + hidden_dim

        self.params = {
            'Wf': xavier_init(concat_dim, hidden_dim), 'bf': np.ones(hidden_dim, dtype=DTYPE),
            'Wi': xavier_init(concat_dim, hidden_dim), 'bi': np.zeros(hidden_dim, dtype=DTYPE),
            'Wo': xavier_init(concat_dim, hidden_dim), 'bo': np.zeros(hidden_dim, dtype=DTYPE),
            'Wg': xavier_init(concat_dim, hidden_dim), 'bg': np.zeros(hidden_dim, dtype=DTYPE),
        }
        self.grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.caches = None

    def forward(self, x_seq, mask=None, h0=None, c0=None):
        batch, seq_len, _ = x_seq.shape
        h = np.zeros((batch, self.hidden_dim), dtype=DTYPE) if h0 is None else h0
        c = np.zeros((batch, self.hidden_dim), dtype=DTYPE) if c0 is None else c0
        if mask is None:
            mask = np.ones((batch, seq_len), dtype=DTYPE)

        h_seq = np.zeros((batch, seq_len, self.hidden_dim), dtype=DTYPE)
        self.caches = []

        for t in range(seq_len):
            h_new, c_new, cache = lstm_cell_forward(x_seq[:, t, :], h, c, self.params)
            m = mask[:, t][:, None]
            h = m * h_new + (1 - m) * h
            c = m * c_new + (1 - m) * c
            h_seq[:, t, :] = h
            self.caches.append((cache, m))

        self.mask = mask
        return h_seq, (h, c)

    def backward(self, dh_seq, dh_last_extra=None, dc_last_extra=None):
        batch, seq_len, hidden_dim = dh_seq.shape
        for k in self.grads:
            self.grads[k].fill(0.0)

        dh_next = np.zeros((batch, hidden_dim), dtype=DTYPE) if dh_last_extra is None else dh_last_extra.copy()
        dc_next = np.zeros((batch, hidden_dim), dtype=DTYPE) if dc_last_extra is None else dc_last_extra.copy()
        dx_seq = np.zeros((batch, seq_len, self.input_dim), dtype=DTYPE)

        for t in reversed(range(seq_len)):
            cache, m = self.caches[t]
            dh_total = dh_seq[:, t, :] + dh_next
            dc_total = dc_next

            # Mask BEFORE feeding into the cell's backward math.
            # At padded samples (m=0), every gate gradient becomes exactly zero at
            # the source, so no weight-gradient contribution leaks in from padding.
            dh_masked = dh_total * m
            dc_masked = dc_total * m

            dx_t, dh_prev_raw, dc_prev_raw, grads_t = lstm_cell_backward(
                dh_masked, dc_masked, cache, self.params
            )

            # Pass-through path: at padded steps, h_t was just copied from h_prev,
            # so gradient flows straight through unchanged.
            dh_prev = dh_prev_raw + (1 - m) * dh_total
            dc_prev = dc_prev_raw + (1 - m) * dc_total

            for k in grads_t:
                self.grads[k] += grads_t[k]

            dx_seq[:, t, :] = dx_t
            dh_next = dh_prev
            dc_next = dc_prev

        return dx_seq, (dh_next, dc_next)

    def zero_grad(self):
        for k in self.grads:
            self.grads[k].fill(0.0)


# ============================================================
# STEP 6: Bidirectional Encoder
# ============================================================
class BidirectionalEncoder:
    def __init__(self, input_dim, hidden_dim):
        self.hidden_dim = hidden_dim
        self.fwd_lstm = LSTMLayer(input_dim, hidden_dim)
        self.bwd_lstm = LSTMLayer(input_dim, hidden_dim)

    def forward(self, x_seq, mask):
        """
        x_seq: (batch, seq_len, input_dim)
        mask:  (batch, seq_len)
        Returns:
            h_concat: (batch, seq_len, 2*hidden_dim)  -- encoder outputs for attention
            (h_last_concat, c_last_concat): (batch, 2*hidden_dim) each -- for decoder init
        """
        batch, seq_len, _ = x_seq.shape

        # Forward direction: normal order
        h_fwd, (h_fwd_last, c_fwd_last) = self.fwd_lstm.forward(x_seq, mask=mask)

        # Backward direction: reverse the sequence AND the mask along time axis
        x_rev = x_seq[:, ::-1, :]
        mask_rev = mask[:, ::-1]
        h_bwd_rev, (h_bwd_last, c_bwd_last) = self.bwd_lstm.forward(x_rev, mask=mask_rev)
        # Un-reverse so h_bwd[:, t, :] corresponds to the same original timestep t
        h_bwd = h_bwd_rev[:, ::-1, :]

        h_concat = np.concatenate([h_fwd, h_bwd], axis=2)                 # (batch, seq_len, 2*hidden)
        h_last_concat = np.concatenate([h_fwd_last, h_bwd_last], axis=1)  # (batch, 2*hidden)
        c_last_concat = np.concatenate([c_fwd_last, c_bwd_last], axis=1)

        self._seq_len = seq_len
        return h_concat, (h_last_concat, c_last_concat)

    def backward(self, dh_concat, dh_last_concat=None, dc_last_concat=None):
        """
        dh_concat: (batch, seq_len, 2*hidden_dim) -- gradient from attention/decoder
        dh_last_concat, dc_last_concat: (batch, 2*hidden_dim) -- gradient injected at final state
        """
        H = self.hidden_dim

        # Split concatenated gradient back into forward/backward halves
        dh_fwd = dh_concat[:, :, :H]
        dh_bwd = dh_concat[:, :, H:]   # still in "original time order" — needs re-reversing for bwd_lstm

        if dh_last_concat is not None:
            dh_fwd_last = dh_last_concat[:, :H]
            dh_bwd_last = dh_last_concat[:, H:]
        else:
            dh_fwd_last = dh_bwd_last = None

        if dc_last_concat is not None:
            dc_fwd_last = dc_last_concat[:, :H]
            dc_bwd_last = dc_last_concat[:, H:]
        else:
            dc_fwd_last = dc_bwd_last = None

        # Forward LSTM: straightforward backward
        dx_fwd, (dh0_fwd, dc0_fwd) = self.fwd_lstm.backward(dh_fwd, dh_fwd_last, dc_fwd_last)

        # Backward LSTM: its forward() consumed x_rev and produced h_bwd_rev,
        # so its own dh_seq must ALSO be in reversed-time order.
        dh_bwd_rev = dh_bwd[:, ::-1, :]
        dx_bwd_rev, (dh0_bwd, dc0_bwd) = self.bwd_lstm.backward(dh_bwd_rev, dh_bwd_last, dc_bwd_last)
        # Un-reverse the resulting dx to match original input time order
        dx_bwd = dx_bwd_rev[:, ::-1, :]

        dx_seq = dx_fwd + dx_bwd  # both LSTMs read the same x_seq, so gradients add
        return dx_seq

    def zero_grad(self):
        self.fwd_lstm.zero_grad()
        self.bwd_lstm.zero_grad()


# ============================================================
# STEP 7: Bahdanau (Additive) Attention
# ============================================================
class BahdanauAttention:
    def __init__(self, enc_dim, dec_dim, attn_dim):
        self.Wa = xavier_init(enc_dim, attn_dim)   # applied to encoder states
        self.Ua = xavier_init(dec_dim, attn_dim)   # applied to decoder hidden state
        self.va = (np.random.randn(attn_dim) * 0.01).astype(DTYPE)

        self.grads = {'Wa': np.zeros_like(self.Wa),
                      'Ua': np.zeros_like(self.Ua),
                      'va': np.zeros_like(self.va)}

    # ---------- called ONCE per batch, before the decoder loop ----------
    def precompute(self, enc_states, enc_mask):
        """
        enc_states: (batch, seq_len, enc_dim)
        enc_mask:   (batch, seq_len)  1.0=real, 0.0=padding
        """
        self.enc_states = enc_states
        self.enc_mask = enc_mask
        self.enc_proj = enc_states @ self.Wa       # (batch, seq_len, attn_dim) -- computed once

        self.d_enc_proj_accum = np.zeros_like(self.enc_proj)
        self.d_enc_states_accum = np.zeros_like(enc_states)
        for k in self.grads:
            self.grads[k].fill(0.0)
        self.step_caches = []

    # ---------- called at EVERY decoder timestep ----------
    def step(self, dec_hidden):
        """
        dec_hidden: (batch, dec_dim) -- decoder's previous hidden state s_{t-1}
        Returns: context (batch, enc_dim), attn_weights (batch, seq_len)
        """
        dec_proj = dec_hidden @ self.Ua                        # (batch, attn_dim)
        combined = tanh_(self.enc_proj + dec_proj[:, None, :])  # (batch, seq_len, attn_dim)
        scores = combined @ self.va                            # (batch, seq_len)

        scores_masked = np.where(self.enc_mask > 0, scores, -1e9)
        attn_weights = softmax(scores_masked, axis=1)           # (batch, seq_len)

        context = np.sum(attn_weights[:, :, None] * self.enc_states, axis=1)  # (batch, enc_dim)

        self.step_caches.append((dec_hidden, dec_proj, combined, attn_weights))
        return context, attn_weights

    # ---------- called at EVERY decoder timestep, in reverse order ----------
    def step_backward(self, step_idx, dContext, dAttnWeights_extra=None):
        """
        dContext: (batch, enc_dim) -- gradient w.r.t. this step's context vector
        dAttnWeights_extra: optional (batch, seq_len) if loss also directly depends on attn weights
        Returns: d_dec_hidden (batch, dec_dim) -- gradient to propagate into decoder's s_{t-1}
        """
        dec_hidden, dec_proj, combined, attn_weights = self.step_caches[step_idx]
        enc_mask = self.enc_mask

        # context = sum_j attn_weights_j * enc_states_j
        d_attn_weights = np.sum(dContext[:, None, :] * self.enc_states, axis=2)  # (batch, seq_len)
        if dAttnWeights_extra is not None:
            d_attn_weights = d_attn_weights + dAttnWeights_extra

        d_enc_states_from_ctx = attn_weights[:, :, None] * dContext[:, None, :]  # (batch, seq_len, enc_dim)
        self.d_enc_states_accum += d_enc_states_from_ctx

        # Masked softmax backward
        d_scores = attn_weights * (d_attn_weights - np.sum(attn_weights * d_attn_weights, axis=1, keepdims=True))
        d_scores = d_scores * enc_mask  # padded positions had ~0 weight already; keep grad clean

        # scores = combined @ va
        d_va = np.sum(d_scores[:, :, None] * combined, axis=(0, 1))
        d_combined = d_scores[:, :, None] * self.va[None, None, :]

        # combined = tanh(enc_proj + dec_proj_broadcast)
        d_pre = d_combined * dtanh_from_output(combined)   # (batch, seq_len, attn_dim)

        d_enc_proj = d_pre                        # same enc_proj reused every step -> accumulate
        d_dec_proj = np.sum(d_pre, axis=1)        # broadcast over seq_len -> sum back

        self.d_enc_proj_accum += d_enc_proj
        self.grads['va'] += d_va
        self.grads['Ua'] += dec_hidden.T @ d_dec_proj
        d_dec_hidden = d_dec_proj @ self.Ua.T

        return d_dec_hidden

    # ---------- called ONCE, after all decoder steps' backward calls ----------
    def finalize_backward(self):
        batch, seq_len, enc_dim = self.enc_states.shape
        attn_dim = self.enc_proj.shape[-1]

        flat_enc_states = self.enc_states.reshape(-1, enc_dim)
        flat_d_enc_proj = self.d_enc_proj_accum.reshape(-1, attn_dim)

        self.grads['Wa'] += flat_enc_states.T @ flat_d_enc_proj
        d_enc_states_from_proj = self.d_enc_proj_accum @ self.Wa.T

        d_enc_states_total = self.d_enc_states_accum + d_enc_states_from_proj
        return d_enc_states_total  # (batch, seq_len, enc_dim) -- feeds back into encoder's backward()

    def zero_grad(self):
        for k in self.grads:
            self.grads[k].fill(0.0)


# ============================================================
# STEP 8: Decoder with Bahdanau Attention + Teacher Forcing
# ============================================================
class Decoder:
    def __init__(self, embedding, embed_dim, enc_dim, dec_hidden_dim, attn_dim, vocab_size):
        assert dec_hidden_dim == enc_dim, \
            "Keeping dec_hidden_dim == enc_dim so encoder's final state can init decoder directly (no extra projection layer)."

        self.embedding = embedding
        self.dec_hidden_dim = dec_hidden_dim
        self.enc_dim = enc_dim
        self.embed_dim = embed_dim

        lstm_input_dim = embed_dim + enc_dim           # [y_embed ; context]
        concat_dim = lstm_input_dim + dec_hidden_dim   # + h_prev, inside lstm_cell_forward

        self.params = {
            'Wf': xavier_init(concat_dim, dec_hidden_dim), 'bf': np.ones(dec_hidden_dim, dtype=DTYPE),
            'Wi': xavier_init(concat_dim, dec_hidden_dim), 'bi': np.zeros(dec_hidden_dim, dtype=DTYPE),
            'Wo': xavier_init(concat_dim, dec_hidden_dim), 'bo': np.zeros(dec_hidden_dim, dtype=DTYPE),
            'Wg': xavier_init(concat_dim, dec_hidden_dim), 'bg': np.zeros(dec_hidden_dim, dtype=DTYPE),
        }
        self.grads = {k: np.zeros_like(v) for k, v in self.params.items()}

        self.attention = BahdanauAttention(enc_dim, dec_hidden_dim, attn_dim)
        self.output_layer = Dense(dec_hidden_dim + enc_dim, vocab_size)

    def forward(self, enc_states, enc_mask, h0, c0, decoder_input_ids):
        """
        enc_states: (batch, enc_seq_len, enc_dim)
        enc_mask:   (batch, enc_seq_len)
        h0, c0:     (batch, dec_hidden_dim) -- from encoder's final concatenated state
        decoder_input_ids: (batch, dec_len) -- teacher-forcing inputs (already shifted: <sos>, w1, w2, ...)
        Returns: logits_seq (batch, dec_len, vocab_size), (h_last, c_last)
        """
        batch, dec_len = decoder_input_ids.shape
        self.attention.precompute(enc_states, enc_mask)     # also zeros attention.grads internally

        # All decoder-input embeddings known upfront (teacher forcing) -> ONE embedding call for the whole sequence
        y_embed_seq = self.embedding.forward(decoder_input_ids)  # (batch, dec_len, embed_dim)

        h, c = h0, c0
        self.cell_caches = []
        self.attn_query_h = []
        readout_input_seq = np.zeros((batch, dec_len, self.dec_hidden_dim + self.enc_dim), dtype=DTYPE)

        for t in range(dec_len):
            self.attn_query_h.append(h)                      # h_{t-1}, used as query
            context, attn_w = self.attention.step(h)

            y_embed_t = y_embed_seq[:, t, :]
            lstm_input = np.concatenate([y_embed_t, context], axis=1)
            h_new, c_new, cell_cache = lstm_cell_forward(lstm_input, h, c, self.params)

            readout_input_seq[:, t, :] = np.concatenate([h_new, context], axis=1)
            self.cell_caches.append((cell_cache, y_embed_t))
            h, c = h_new, c_new

        # ONE Dense call over the whole (batch, dec_len, dim) tensor — Dense handles arbitrary leading dims
        logits_seq = self.output_layer.forward(readout_input_seq)

        self.decoder_input_ids = decoder_input_ids
        self.y_embed_seq_shape = y_embed_seq.shape
        return logits_seq, (h, c)

    def backward(self, dLogits_seq):
        """
        dLogits_seq: (batch, dec_len, vocab_size) -- gradient of loss w.r.t. output logits
        Returns: d_enc_states (batch, enc_seq_len, enc_dim), (dh0, dc0) -- gradient into encoder's final state
        """
        batch, dec_len, vocab_size = dLogits_seq.shape

        d_readout_input_seq = self.output_layer.backward(dLogits_seq)  # (batch, dec_len, dec_hidden+enc_dim)

        for k in self.grads:
            self.grads[k].fill(0.0)

        dy_embed_seq = np.zeros(self.y_embed_seq_shape, dtype=DTYPE)
        dh_next = np.zeros((batch, self.dec_hidden_dim), dtype=DTYPE)
        dc_next = np.zeros((batch, self.dec_hidden_dim), dtype=DTYPE)

        for t in reversed(range(dec_len)):
            cell_cache, y_embed_t = self.cell_caches[t]

            d_h_new_from_output = d_readout_input_seq[:, t, :self.dec_hidden_dim]
            d_context_from_output = d_readout_input_seq[:, t, self.dec_hidden_dim:]

            dh_total = d_h_new_from_output + dh_next   # output-layer grad + recurrent grad from t+1
            dc_total = dc_next

            dx_t, dh_prev_from_cell, dc_prev, grads_t = lstm_cell_backward(dh_total, dc_total, cell_cache, self.params)
            for k in grads_t:
                self.grads[k] += grads_t[k]

            d_y_embed_t = dx_t[:, :self.embed_dim]
            d_context_from_lstm_input = dx_t[:, self.embed_dim:]
            dy_embed_seq[:, t, :] = d_y_embed_t

            d_context_total = d_context_from_output + d_context_from_lstm_input

            # Attention query at step t was attn_query_h[t] == h_{t-1} == same variable as this cell's h_prev
            d_query_h = self.attention.step_backward(t, d_context_total)

            dh_next = dh_prev_from_cell + d_query_h
            dc_next = dc_prev

        d_enc_states = self.attention.finalize_backward()

        # Accumulates into shared embedding.dW — caller must have called embedding.zero_grad() once for this batch
        self.embedding.backward(self.decoder_input_ids, dy_embed_seq)

        return d_enc_states, (dh_next, dc_next)

    def zero_grad(self):
        for k in self.grads:
            self.grads[k].fill(0.0)


# ============================================================
# STEP 9: Full Seq2Seq Model
# ============================================================
class Seq2SeqSummarizer:
    def __init__(self, vocab_size, embed_dim, hidden_dim, attn_dim, dropout=0.0):
        self.embedding = DropoutEmbedding(vocab_size, embed_dim, p=dropout)
        self.encoder = BidirectionalEncoder(embed_dim, hidden_dim)
        enc_dim = 2 * hidden_dim  # bidirectional concat
        self.decoder = Decoder(self.embedding, embed_dim, enc_dim, enc_dim, attn_dim, vocab_size)
        self.hidden_dim = hidden_dim
        self.enc_dim = enc_dim

    def set_training(self, flag):
        self.embedding.training = flag
        self.embedding._mask_stack.clear()

    def forward(self, article_ids, article_mask, decoder_input_ids):
        art_embed = self.embedding.forward(article_ids)                # (batch, art_len, embed_dim)
        enc_states, (h_last, c_last) = self.encoder.forward(art_embed, article_mask)
        logits_seq, _ = self.decoder.forward(enc_states, article_mask, h_last, c_last, decoder_input_ids)
        self._article_ids = article_ids  # needed in backward for embedding accumulation
        return logits_seq

    def backward(self, dLogits_seq):
        d_enc_states, (dh0, dc0) = self.decoder.backward(dLogits_seq)   # also accumulates decoder-side embedding grad
        dx_seq = self.encoder.backward(d_enc_states, dh0, dc0)
        self.embedding.backward(self._article_ids, dx_seq)              # accumulates encoder-side embedding grad on top

    def zero_grad(self):
        self.embedding.zero_grad()
        self.encoder.zero_grad()
        self.decoder.zero_grad()
        self.decoder.attention.zero_grad()
        self.decoder.output_layer.zero_grad()

    def collect_params(self):
        """Flat list of (unique_name, param_array_ref, grad_array_ref) across every sub-module."""
        p = [('embedding.W', self.embedding.W, self.embedding.dW)]
        for k in self.encoder.fwd_lstm.params:
            p.append((f'enc_fwd.{k}', self.encoder.fwd_lstm.params[k], self.encoder.fwd_lstm.grads[k]))
        for k in self.encoder.bwd_lstm.params:
            p.append((f'enc_bwd.{k}', self.encoder.bwd_lstm.params[k], self.encoder.bwd_lstm.grads[k]))
        for k in self.decoder.params:
            p.append((f'dec.{k}', self.decoder.params[k], self.decoder.grads[k]))
        p.append(('attn.Wa', self.decoder.attention.Wa, self.decoder.attention.grads['Wa']))
        p.append(('attn.Ua', self.decoder.attention.Ua, self.decoder.attention.grads['Ua']))
        p.append(('attn.va', self.decoder.attention.va, self.decoder.attention.grads['va']))
        p.append(('out.W', self.decoder.output_layer.W, self.decoder.output_layer.dW))
        p.append(('out.b', self.decoder.output_layer.b, self.decoder.output_layer.db))
        return p


# ============================================================
# Adam Optimizer (generic — works across all modules via collect_params())
# ============================================================
class AdamOptimizer:
    def __init__(self, params_and_grads, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.t = 0
        self.m = {name: np.zeros_like(param) for name, param, grad in params_and_grads}
        self.v = {name: np.zeros_like(param) for name, param, grad in params_and_grads}

    def step(self, params_and_grads):
        self.t += 1
        for name, param, grad in params_and_grads:
            self.m[name] = self.beta1 * self.m[name] + (1 - self.beta1) * grad
            self.v[name] = self.beta2 * self.v[name] + (1 - self.beta2) * (grad ** 2)
            m_hat = self.m[name] / (1 - self.beta1 ** self.t)
            v_hat = self.v[name] / (1 - self.beta2 ** self.t)
            param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)  # in-place: updates the real array


# ============================================================
# Gradient Clipping (by global norm across ALL parameters)
# ============================================================
def clip_grads_by_global_norm(params_and_grads, max_norm=5.0):
    # dtype=np.float64 forces the accumulator to double even though the grads are
    # float32 — summing 10M squares in float32 would lose precision in the norm.
    total_norm = np.sqrt(sum(np.sum(grad ** 2, dtype=np.float64) for _, _, grad in params_and_grads))
    if total_norm > max_norm:
        scale = max_norm / (total_norm + 1e-6)
        for _, _, grad in params_and_grads:
            grad *= scale
    return total_norm


# ============================================================
# STEP 10c: Helpers — masks, batching, loss-only eval
# ============================================================
def build_mask(lengths, max_len):
    idx_range = np.arange(max_len)[None, :]
    return (idx_range < lengths[:, None]).astype(DTYPE)


def get_batch(enc_in, enc_len, dec_in, dec_len, indices):
    batch_enc_in = enc_in[indices]
    batch_enc_len = enc_len[indices]
    batch_dec_in_full = dec_in[indices]
    batch_dec_len = dec_len[indices]

    enc_mask = build_mask(batch_enc_len, batch_enc_in.shape[1])

    dec_input = batch_dec_in_full[:, :-1]                 # <sos> ... (drop last slot)
    dec_target = batch_dec_in_full[:, 1:]                 # ... <eos> (shifted by 1)
    dec_target_mask = build_mask(batch_dec_len - 1, dec_input.shape[1])  # -1: shift drops one real position

    return batch_enc_in, enc_mask, dec_input, dec_target, dec_target_mask


def run_batch(model, batch, train=True):
    enc_in, enc_mask, dec_in, dec_target, dec_mask = batch
    logits = model.forward(enc_in, enc_mask, dec_in)
    loss, dLogits = softmax_cross_entropy_loss(logits, dec_target, dec_mask)
    if train:
        model.zero_grad()
        model.backward(dLogits)
    return loss


def evaluate(model, enc_in, enc_len, dec_in, dec_len, batch_size=32):
    model.set_training(False)
    n = len(enc_in)
    total_loss, total_batches = 0.0, 0
    for start in range(0, n, batch_size):
        idx = np.arange(start, min(start + batch_size, n))
        batch = get_batch(enc_in, enc_len, dec_in, dec_len, idx)
        loss = run_batch(model, batch, train=False)
        total_loss += loss
        total_batches += 1
    model.set_training(True)
    return total_loss / max(total_batches, 1)


def attention_health(model, enc_in, enc_len):
    """How much the decoder state can move attention.

    Returns (# distinct argmax peaks over 30 queries, mean entropy, uniform entropy).
    1 peak means attention is frozen; higher means the query steers it.
    """
    model.set_training(False)
    att = model.decoder.attention
    ids = enc_in[0][None, :]
    L = int(enc_len[0])
    mask = build_mask(np.array([L]), ids.shape[1])
    enc, (h, _) = model.encoder.forward(model.embedding.forward(ids), mask)
    att.precompute(enc, mask)
    ep = att.enc_proj[0]
    scale = np.linalg.norm(h) / np.sqrt(h.shape[1])
    Hs = (np.random.randn(30, h.shape[1]) * scale).astype(DTYPE)
    sc = np.array([np.tanh(ep + H @ att.Ua) @ att.va for H in Hs])
    sc = np.where(mask[0] > 0, sc, -1e9)
    e = np.exp(sc - sc.max(1, keepdims=True))
    p = e / e.sum(1, keepdims=True)
    model.set_training(True)
    return len(np.unique(sc.argmax(1))), float(-(p * np.log(p + 1e-12)).sum(1).mean()), float(np.log(L))


# ============================================================
# STEP 10e: Checkpoint save/load (full state — model + optimizer + progress)
# ============================================================
def save_checkpoint(model, optimizer, epoch, train_losses, val_losses, path_npz, path_meta=None):
    params_and_grads = model.collect_params()
    save_dict = {name: param for name, param, grad in params_and_grads}
    for name in optimizer.m:
        save_dict[f"__m_{name}"] = optimizer.m[name]
        save_dict[f"__v_{name}"] = optimizer.v[name]
    np.savez(path_npz, **save_dict)

    if path_meta:
        with open(path_meta, "wb") as f:
            pickle.dump({"epoch": epoch, "t": optimizer.t,
                         "train_losses": train_losses, "val_losses": val_losses}, f)


def load_checkpoint(model, optimizer, path_npz, path_meta):
    data = np.load(path_npz)
    params_and_grads = model.collect_params()
    for name, param, grad in params_and_grads:
        param[:] = data[name]                      # in-place: preserves object identity
        optimizer.m[name][:] = data[f"__m_{name}"]
        optimizer.v[name][:] = data[f"__v_{name}"]

    with open(path_meta, "rb") as f:
        meta = pickle.load(f)
    optimizer.t = meta["t"]
    return meta["epoch"], meta["train_losses"], meta["val_losses"]


# ============================================================
# STEP 10: Train
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=None,
                    help="Folder containing 'News Articles' and 'Summaries' (auto-detected by default)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=DROPOUT)
    ap.add_argument("--attn-wd", type=float, default=ATTN_WEIGHT_DECAY,
                    help="Decoupled weight decay on attention Wa/Ua")
    ap.add_argument("--fresh", action="store_true",
                    help="Ignore existing checkpoints and start training from scratch")
    ap.add_argument("--benchmark", action="store_true",
                    help="Run the 5-batch speed benchmark and exit without training")
    args = ap.parse_args()

    print(f"NumPy {np.__version__}  |  dtype = {np.dtype(DTYPE).name}")

    data_root = find_data_root(args.data_root)
    print(f"Dataset: {data_root}\n")
    preprocess(data_root)

    # ---------- STEP 10a: Reload data/vocab ----------
    with open(os.path.join(CKPT_DIR, "vocab.pkl"), "rb") as f:
        vocab_data = pickle.load(f)
    word2idx, idx2word = vocab_data["word2idx"], vocab_data["idx2word"]

    if not _cache_is_current(os.path.join(CKPT_DIR, "vocab.pkl")):
        raise SystemExit(
            "Cached data does not match current MAX_ARTICLE_LEN / MAX_SUMMARY_LEN / vocab. "
            "Delete checkpoints/vocab.pkl, checkpoints/encoded_data.npz and model "
            "checkpoints, then re-run training."
        )

    npz = np.load(os.path.join(CKPT_DIR, "encoded_data.npz"))
    train_enc_in, train_enc_len = npz["train_enc_in"], npz["train_enc_len"]
    train_dec_in, train_dec_len = npz["train_dec_in"], npz["train_dec_len"]
    val_enc_in, val_enc_len = npz["val_enc_in"], npz["val_enc_len"]
    val_dec_in, val_dec_len = npz["val_dec_in"], npz["val_dec_len"]

    VOCAB_SIZE = len(word2idx)
    print(f"\nVocab: {VOCAB_SIZE} | Train: {len(train_enc_in)} | Val: {len(val_enc_in)}")
    print(f"MAX_ARTICLE_LEN={MAX_ARTICLE_LEN}  MAX_SUMMARY_LEN={MAX_SUMMARY_LEN}")

    # ---------- STEP 10b: Real hyperparameters + model + optimizer ----------
    EMBED_DIM = 100
    HIDDEN_DIM = 128      # -> encoder output / decoder hidden = 256 (bidirectional concat)
    ATTN_DIM = 128
    BATCH_SIZE = args.batch_size
    MAX_NORM = 5.0
    LEARNING_RATE = args.lr
    EPOCHS = args.epochs
    PRINT_EVERY = 10  # batches

    np.random.seed(SEED)
    model = Seq2SeqSummarizer(VOCAB_SIZE, EMBED_DIM, HIDDEN_DIM, ATTN_DIM, dropout=args.dropout)
    params_and_grads = model.collect_params()
    optimizer = AdamOptimizer(params_and_grads, lr=LEARNING_RATE)
    decay_targets = [model.decoder.attention.Wa, model.decoder.attention.Ua]

    n_params = sum(p.size for _, p, _ in params_and_grads)
    print(f"Total trainable parameters: {n_params:,}")
    print(f"dropout={args.dropout}  attention weight decay={args.attn_wd}")

    # ---------- STEP 10d: SPEED BENCHMARK ----------
    print("\n=== Speed Benchmark (5 real batches, forward+backward+optimizer step) ===")
    bench_indices_pool = np.arange(len(train_enc_in))
    np.random.shuffle(bench_indices_pool)

    t0 = time.time()
    for i in range(5):
        idx = bench_indices_pool[i * BATCH_SIZE:(i + 1) * BATCH_SIZE]
        batch = get_batch(train_enc_in, train_enc_len, train_dec_in, train_dec_len, idx)
        loss = run_batch(model, batch, train=True)
        params_and_grads = model.collect_params()
        clip_grads_by_global_norm(params_and_grads, MAX_NORM)
        optimizer.step(params_and_grads)
    elapsed = time.time() - t0

    sec_per_batch = elapsed / 5
    n_batches_per_epoch = int(np.ceil(len(train_enc_in) / BATCH_SIZE))
    est_epoch_time = sec_per_batch * n_batches_per_epoch

    print(f"Time for 5 batches: {elapsed:.2f}s  ({sec_per_batch:.2f}s/batch)")
    print(f"Batches per epoch: {n_batches_per_epoch}")
    print(f"Estimated time per epoch: {est_epoch_time/60:.1f} minutes")
    print(f"Estimated time for {EPOCHS} epochs: {est_epoch_time*EPOCHS/3600:.2f} hours")

    if args.benchmark:
        return

    # NOTE: since we already ran optimizer.step() on these 5 batches above, re-init model fresh
    # before real training so the benchmark doesn't count as "free" partial training.
    np.random.seed(SEED)
    model = Seq2SeqSummarizer(VOCAB_SIZE, EMBED_DIM, HIDDEN_DIM, ATTN_DIM, dropout=args.dropout)
    params_and_grads = model.collect_params()
    optimizer = AdamOptimizer(params_and_grads, lr=LEARNING_RATE)
    decay_targets = [model.decoder.attention.Wa, model.decoder.attention.Ua]
    print("\nModel re-initialized fresh (benchmark steps discarded) — ready for real training.")

    # ---------- STEP 10f: Main training loop ----------
    CKPT_LATEST = os.path.join(CKPT_DIR, "latest_checkpoint.npz")
    CKPT_META = os.path.join(CKPT_DIR, "latest_meta.pkl")
    CKPT_BEST = os.path.join(CKPT_DIR, "best_checkpoint.npz")

    start_epoch = 0
    train_loss_history = []
    val_loss_history = []
    best_val_loss = float("inf")

    if (not args.fresh) and os.path.exists(CKPT_LATEST) and os.path.exists(CKPT_META):
        print("Found existing checkpoint — resuming...")
        start_epoch, train_loss_history, val_loss_history = load_checkpoint(
            model, optimizer, CKPT_LATEST, CKPT_META)
        best_val_loss = min(val_loss_history) if val_loss_history else float("inf")
        print(f"Resumed from epoch {start_epoch} (train_loss={train_loss_history[-1]:.4f}, "
              f"val_loss={val_loss_history[-1]:.4f})")
    else:
        print("Starting fresh training.")

    n_train = len(train_enc_in)
    n_batches = int(np.ceil(n_train / BATCH_SIZE))

    overall_t0 = time.time()

    for epoch in range(start_epoch, EPOCHS):
        epoch_t0 = time.time()
        model.set_training(True)
        perm = np.random.permutation(n_train)
        epoch_loss_sum = 0.0

        for b in range(n_batches):
            idx = perm[b * BATCH_SIZE:(b + 1) * BATCH_SIZE]
            batch = get_batch(train_enc_in, train_enc_len, train_dec_in, train_dec_len, idx)

            loss = run_batch(model, batch, train=True)
            params_and_grads = model.collect_params()
            clip_grads_by_global_norm(params_and_grads, MAX_NORM)
            optimizer.step(params_and_grads)

            # Decoupled weight decay on Wa/Ua after Adam (keeps attention in tanh range)
            if args.attn_wd > 0:
                for p in decay_targets:
                    p *= (1.0 - LEARNING_RATE * args.attn_wd)

            epoch_loss_sum += loss
            if b % PRINT_EVERY == 0:
                print(f"  Epoch {epoch+1}/{EPOCHS}  Batch {b}/{n_batches}  loss={loss:.4f}", flush=True)

        train_loss = epoch_loss_sum / n_batches
        val_loss = evaluate(model, val_enc_in, val_enc_len, val_dec_in, val_dec_len, batch_size=BATCH_SIZE)

        train_loss_history.append(train_loss)
        val_loss_history.append(val_loss)

        peaks, ent, unif = attention_health(model, val_enc_in, val_enc_len)
        epoch_time = time.time() - epoch_t0
        total_time = time.time() - overall_t0
        print(f"\n=== Epoch {epoch+1}/{EPOCHS} done in {epoch_time/60:.1f} min "
              f"(total elapsed {total_time/3600:.2f}h) ===")
        print(f"    train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
              f"attn: {peaks} distinct peaks, entropy {ent:.2f}/{unif:.2f}\n", flush=True)

        # Save "latest" every epoch — resume point
        save_checkpoint(model, optimizer, epoch + 1, train_loss_history, val_loss_history,
                        CKPT_LATEST, CKPT_META)

        # Also save "best" separately, based on val loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(model, optimizer, epoch + 1, train_loss_history, val_loss_history,
                            CKPT_BEST)
            print(f"    New best val_loss — saved to best_checkpoint.npz\n", flush=True)

    print("Training complete.")
    print(f"Final train_loss={train_loss_history[-1]:.4f}  val_loss={val_loss_history[-1]:.4f}")
    print(f"Best val_loss={best_val_loss:.4f} (perplexity {np.exp(best_val_loss):.0f})")


if __name__ == "__main__":
    main()
