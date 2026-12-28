"""Compact, regularized, exact-equivariant models for directional email supersession.

Three diverse pure-NumPy architectures:
  1. StructDirMLP: provider- and vocabulary-agnostic structural/directional/lexical MLP (~45 KB)
  2. CompactSubwordDirNet: regularized hashed subword Siamese-directional net + skip MLP (~0.95 MiB int8)
  3. CompactDualDirNet: regularized dual word + char3-5 bilinear net + skip MLP (~1.05 MiB int8)

Every model guarantees exact equivariance by averaging forward (a, b) and swapped (b, a) logits:
  eq_logits = 0.5 * (L(a, b) + swap(L(b, a)))
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from features import (
    NUM_DIR_STRUCT,
    NUM_SYM_STRUCT,
    ParsedMsg,
    encode_dual_msg,
    encode_subword_msg,
    extract_pair_features,
    parse_msg,
)

DOMAINS = (
    "orders",
    "calendar",
    "flights",
    "reservations",
    "invoices",
    "support",
    "github",
    "documents",
    "jobs",
)
DOMAIN_TO_ID = {d: i for i, d in enumerate(DOMAINS)}
NUM_DOMAINS = len(DOMAINS)
LABELS = ("a_replaces_b", "b_replaces_a", "keep_both", "unrelated")
LABEL_TO_ID = {lbl: i for i, lbl in enumerate(LABELS)}
NUM_CLASSES = 4


def _gelu(x: np.ndarray) -> np.ndarray:
    c = 0.7978845608028654
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * x * x * x)))


def _gelu_grad(x: np.ndarray) -> np.ndarray:
    c = 0.7978845608028654
    x3 = x * x * x
    t = np.tanh(c * (x + 0.044715 * x3))
    sech2 = 1.0 - t * t
    return 0.5 * (1.0 + t) + 0.5 * x * sech2 * c * (1.0 + 3.0 * 0.044715 * x * x)


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def _l2norm_forward(x: np.ndarray, eps: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    inv = 1.0 / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + eps)
    return x * inv, inv


def _l2norm_backward(dout: np.ndarray, y: np.ndarray, inv: np.ndarray) -> np.ndarray:
    dot = np.sum(dout * y, axis=-1, keepdims=True)
    return (dout - y * dot) * inv


def fit_idf_map(rows: list[dict], min_df: int = 5, max_vocab: int = 4096) -> dict[str, float]:
    """Fit corpus word IDF strictly on training messages."""
    df: Counter[str] = Counter()
    n_docs = 0
    for r in rows:
        for side in ("a", "b"):
            pm = parse_msg(r[side])
            n_docs += 1
            for w in pm.all_words:
                df[w] += 1
    eligible = [(w, c) for w, c in df.items() if c >= min_df]
    eligible.sort(key=lambda kv: (-kv[1], kv[0]))
    eligible = eligible[:max_vocab]
    return {w: round(math.log((n_docs + 1.0) / (c + 1.0)) + 1.0, 4) for w, c in eligible}


@dataclass
class SupDataset:
    X1_a: sparse.csr_matrix
    X2_a: sparse.csr_matrix
    X1_b: sparse.csr_matrix
    X2_b: sparse.csr_matrix
    S_sym: np.ndarray      # (N, NUM_SYM_STRUCT)
    S_dir: np.ndarray      # (N, NUM_DIR_STRUCT)
    y: np.ndarray          # (N,) int32 in {0, 1, 2, 3}
    dom: np.ndarray | None
    trunc_hard: np.ndarray
    exact_dup: np.ndarray


def _build_csr(rows_idx: list[list[int]], rows_val: list[list[float]], ncols: int) -> sparse.csr_matrix:
    indptr = [0]
    indices: list[int] = []
    data: list[float] = []
    for ix, vx in zip(rows_idx, rows_val):
        indices.extend(ix)
        data.extend(vx)
        indptr.append(len(indices))
    return sparse.csr_matrix(
        (np.asarray(data, dtype=np.float32), np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int32)),
        shape=(len(rows_idx), ncols),
        dtype=np.float32,
    )


def prepare_dataset(
    rows: list[dict],
    idf_map: dict[str, float],
    arch: str = "subword",
    num_buckets: int = 16384,
    augment_swap: bool = False,
) -> SupDataset:
    enc_fn = encode_dual_msg if arch == "dual" else encode_subword_msg
    a1_i, a1_v, a2_i, a2_v = [], [], [], []
    b1_i, b1_v, b2_i, b2_v = [], [], [], []
    sym_list, dir_list, y_list, dom_list = [], [], [], []
    th_list, ed_list = [], []

    for r in rows:
        pa = parse_msg(r["a"])
        pb = parse_msg(r["b"])
        s_sym, s_dir = extract_pair_features(pa, pb, idf_map)
        ea1_i, ea1_v, ea2_i, ea2_v = enc_fn(pa, num_buckets)
        eb1_i, eb1_v, eb2_i, eb2_v = enc_fn(pb, num_buckets)
        yi = LABEL_TO_ID[r["label"]]
        di = DOMAIN_TO_ID.get(r.get("domain", ""), 0)
        th = 1.0 if (pa.trunc_hard or pa.trunc_soft or pb.trunc_hard or pb.trunc_soft) else 0.0
        ed = 1.0 if (pa.norm_alnum and pa.norm_alnum == pb.norm_alnum) else 0.0

        a1_i.append(ea1_i); a1_v.append(ea1_v); a2_i.append(ea2_i); a2_v.append(ea2_v)
        b1_i.append(eb1_i); b1_v.append(eb1_v); b2_i.append(eb2_i); b2_v.append(eb2_v)
        sym_list.append(s_sym); dir_list.append(s_dir); y_list.append(yi); dom_list.append(di)
        th_list.append(th); ed_list.append(ed)

        if augment_swap:
            sw_y = 1 if yi == 0 else (0 if yi == 1 else yi)
            a1_i.append(eb1_i); a1_v.append(eb1_v); a2_i.append(eb2_i); a2_v.append(eb2_v)
            b1_i.append(ea1_i); b1_v.append(ea1_v); b2_i.append(ea2_i); b2_v.append(ea2_v)
            sym_list.append(s_sym)
            dir_list.append([-v for v in s_dir])
            y_list.append(sw_y); dom_list.append(di)
            th_list.append(th); ed_list.append(ed)

    return SupDataset(
        X1_a=_build_csr(a1_i, a1_v, num_buckets),
        X2_a=_build_csr(a2_i, a2_v, num_buckets),
        X1_b=_build_csr(b1_i, b1_v, num_buckets),
        X2_b=_build_csr(b2_i, b2_v, num_buckets),
        S_sym=np.asarray(sym_list, dtype=np.float32),
        S_dir=np.asarray(dir_list, dtype=np.float32),
        y=np.asarray(y_list, dtype=np.int32),
        dom=np.asarray(dom_list, dtype=np.int32),
        trunc_hard=np.asarray(th_list, dtype=np.float32),
        exact_dup=np.asarray(ed_list, dtype=np.float32),
    )


def _safety_loss_and_grad(logits: np.ndarray, yb: np.ndarray) -> tuple[float, np.ndarray]:
    """Safety-first 4-class loss with strong penalties on false and wrong-direction replacements."""
    bs = len(yb)
    ar = np.arange(bs)
    probs = _softmax(logits)
    cls_w = np.where(yb >= 2, 1.35, 1.0).astype(np.float32)
    y_oh = np.full((bs, NUM_CLASSES), 0.015 / (NUM_CLASSES - 1), dtype=np.float32)
    y_oh[ar, yb] = 0.985
    ce = -np.sum(y_oh * np.log(probs + 1e-7), axis=1)
    dlogits = (probs - y_oh) * cls_w[:, None]

    # False replacement penalty (0 or 1 when true is keep_both=2 or unrelated=3)
    is_non_rep = yb >= 2
    p_rep_sum = np.clip(probs[:, 0] + probs[:, 1], 0.0, 1.0 - 1e-6)
    pen_fr = np.where(is_non_rep, -1.6 * np.log(1.0 - p_rep_sum), 0.0)
    scale_fr = np.where(is_non_rep, 1.6 / np.maximum(1e-5, 1.0 - p_rep_sum), 0.0)[:, None]
    g_fr = probs * (-p_rep_sum[:, None])
    g_fr[:, 0] += probs[:, 0]
    g_fr[:, 1] += probs[:, 1]
    dlogits += scale_fr * g_fr

    # Wrong-direction replacement penalty
    wrong_cls = np.where(yb == 0, 1, 0)
    is_dir = yb <= 1
    p_w = np.clip(probs[ar, wrong_cls], 0.0, 1.0 - 1e-6)
    pen_wd = np.where(is_dir, -2.4 * np.log(1.0 - p_w), 0.0)
    scale_wd = np.where(is_dir, 2.4 / np.maximum(1e-5, 1.0 - p_w), 0.0)
    g_wd = probs * (-p_w[:, None])
    g_wd[ar, wrong_cls] += p_w
    dlogits += scale_wd[:, None] * g_wd

    loss = float(np.mean(cls_w * ce + pen_fr + pen_wd))
    return loss, dlogits / bs


# ---------------------------------------------------------------------------
# Model 1: Provider- & Vocabulary-Agnostic Structural-Directional MLP (~45 KB)
# ---------------------------------------------------------------------------

class StructDirMLP:
    """Pure structural + directional + lexical-overlap MLP with exact equivariance.

    Contains ZERO vocabulary/provider embeddings so it generalizes with zero lexical shift
    to unseen providers, domains, phrasings, and languages.
    """

    def __init__(self, h1: int = 128, h2: int = 64, seed: int = 101):
        self.in_dim = NUM_SYM_STRUCT + NUM_DIR_STRUCT  # 75
        self.h1 = h1
        self.h2 = h2
        self.temperature = 1.0
        rng = np.random.default_rng(seed)
        self.params: dict[str, np.ndarray] = {
            "W1": (rng.normal(0.0, math.sqrt(2.0 / self.in_dim), (self.in_dim, h1))).astype(np.float32),
            "b1": np.zeros(h1, dtype=np.float32),
            "W2": (rng.normal(0.0, math.sqrt(2.0 / h1), (h1, h2))).astype(np.float32),
            "b2": np.zeros(h2, dtype=np.float32),
            "W_out": (rng.normal(0.0, math.sqrt(1.0 / h2), (h2, NUM_CLASSES))).astype(np.float32),
            "b_out": np.zeros(NUM_CLASSES, dtype=np.float32),
            "W_lin": (rng.normal(0.0, math.sqrt(0.5 / self.in_dim), (self.in_dim, NUM_CLASSES))).astype(np.float32),
        }

    def _raw_logits(self, S_sym: np.ndarray, S_dir: np.ndarray) -> np.ndarray:
        x = np.hstack([S_sym, S_dir]).astype(np.float32)
        p = self.params
        a1 = _gelu(x @ p["W1"] + p["b1"])
        a2 = _gelu(a1 @ p["W2"] + p["b2"])
        return a2 @ p["W_out"] + p["b_out"] + x @ p["W_lin"]

    def predict_equivariant_logits(self, ds: SupDataset) -> np.ndarray:
        l_ab = self._raw_logits(ds.S_sym, ds.S_dir)
        l_ba = self._raw_logits(ds.S_sym, -ds.S_dir)
        return np.column_stack([
            0.5 * (l_ab[:, 0] + l_ba[:, 1]),
            0.5 * (l_ab[:, 1] + l_ba[:, 0]),
            0.5 * (l_ab[:, 2] + l_ba[:, 2]),
            0.5 * (l_ab[:, 3] + l_ba[:, 3]),
        ]).astype(np.float32)

    def predict_proba(self, ds: SupDataset) -> np.ndarray:
        return _softmax(self.predict_equivariant_logits(ds) / self.temperature)

    def fit(
        self,
        train_ds: SupDataset,
        val_ds: SupDataset,
        epochs: int = 28,
        batch_size: int = 256,
        lr: float = 3.0e-3,
        weight_decay: float = 4.0e-4,
        seed: int = 101,
        verbose: bool = True,
    ) -> list[dict]:
        rng = np.random.default_rng(seed)
        n = len(train_ds.y)
        p = self.params
        m_adam = {k: np.zeros_like(v) for k, v in p.items()}
        v_adam = {k: np.zeros_like(v) for k, v in p.items()}
        step = 0
        total_steps = epochs * ((n + batch_size - 1) // batch_size)
        X_all = np.hstack([train_ds.S_sym, train_ds.S_dir]).astype(np.float32)

        best_score = -1e9
        best_params = {k: v.copy() for k, v in p.items()}
        history = []

        for epoch in range(1, epochs + 1):
            perm = rng.permutation(n)
            ep_loss = 0.0
            ep_b = 0
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                step += 1
                lr_now = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * step / total_steps)))
                xb = X_all[idx]
                yb = train_ds.y[idx]

                z1 = xb @ p["W1"] + p["b1"]
                a1 = _gelu(z1)
                m1 = (rng.random(a1.shape) > 0.20).astype(np.float32) / 0.80
                a1_d = a1 * m1
                z2 = a1_d @ p["W2"] + p["b2"]
                a2 = _gelu(z2)
                m2 = (rng.random(a2.shape) > 0.10).astype(np.float32) / 0.90
                a2_d = a2 * m2

                logits = a2_d @ p["W_out"] + p["b_out"] + xb @ p["W_lin"]
                loss, dlogits = _safety_loss_and_grad(logits, yb)

                grads = {
                    "W_lin": xb.T @ dlogits,
                    "W_out": a2_d.T @ dlogits,
                    "b_out": np.sum(dlogits, axis=0),
                }
                da2 = (dlogits @ p["W_out"].T) * m2
                dz2 = da2 * _gelu_grad(z2)
                grads["W2"] = a1_d.T @ dz2
                grads["b2"] = np.sum(dz2, axis=0)
                da1 = (dz2 @ p["W2"].T) * m1
                dz1 = da1 * _gelu_grad(z1)
                grads["W1"] = xb.T @ dz1
                grads["b1"] = np.sum(dz1, axis=0)

                bc1 = 1.0 - 0.9**step
                bc2 = 1.0 - 0.999**step
                for k, g in grads.items():
                    gn = float(np.linalg.norm(g))
                    if gn > 5.0:
                        g = g * (5.0 / gn)
                    m_adam[k] = 0.9 * m_adam[k] + 0.1 * g
                    v_adam[k] = 0.999 * v_adam[k] + 0.001 * (g * g)
                    if p[k].ndim >= 2:
                        p[k] -= lr_now * weight_decay * p[k]
                    p[k] -= lr_now * (m_adam[k] / bc1) / (np.sqrt(v_adam[k] / bc2) + 1e-8)

                ep_loss += loss
                ep_b += 1

            vp = self.predict_proba(val_ds)
            vy = val_ds.y
            pa = (vp[:, 0] >= 0.55) & ((vp[:, 0] - vp[:, 1]) >= 0.25) & (vp[:, 0] > vp[:, 2]) & (vp[:, 3] < 0.25) & (val_ds.trunc_hard < 0.5) & (val_ds.exact_dup < 0.5)
            pb = (vp[:, 1] >= 0.55) & ((vp[:, 1] - vp[:, 0]) >= 0.25) & (vp[:, 1] > vp[:, 2]) & (vp[:, 3] < 0.25) & (val_ds.trunc_hard < 0.5) & (val_ds.exact_dup < 0.5)
            tp = int(np.sum((pa & (vy == 0)) | (pb & (vy == 1))))
            wd = int(np.sum((pa & (vy == 1)) | (pb & (vy == 0))))
            fr = int(np.sum((pa | pb) & (vy >= 2)))
            unr_tp = int(np.sum((vp[:, 3] >= 0.45) & (vp[:, 3] > vp[:, 2]) & (vy == 3)))
            tot_dir = max(1, int(np.sum(vy <= 1)))
            tot_unr = max(1, int(np.sum(vy == 3)))
            vnll = float(-np.mean(np.log(vp[np.arange(len(vy)), vy] + 1e-7)))
            score = (tp / tot_dir) + 0.25 * (unr_tp / tot_unr) - 6.0 * ((wd + fr) / len(vy)) - 0.10 * vnll

            rec = {"epoch": epoch, "loss": round(ep_loss / max(1, ep_b), 4), "val_nll": round(vnll, 4), "tp": tp, "wd": wd, "fr": fr, "unr_tp": unr_tp, "score": round(score, 4)}
            history.append(rec)
            if verbose and (epoch in (1, 5, 10, 15, 20, 25, epochs)):
                print(f"  [struct] ep {epoch:02d}/{epochs} | loss={rec['loss']:.4f} | val_fam nll={vnll:.4f} tp={tp}/{tot_dir} wd={wd} fr={fr} unr={unr_tp}/{tot_unr}", flush=True)
            if score >= best_score:
                best_score = score
                best_params = {k: v.copy() for k, v in p.items()}

        self.params = best_params
        return history

    def quantize_in_place(self) -> None:
        for k in list(self.params.keys()):
            self.params[k] = self.params[k].astype(np.float16).astype(np.float32)

    def export_quantized_dict(self, prefix: str = "") -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {prefix + k: v.astype(np.float16) for k, v in self.params.items()}
        out[prefix + "meta"] = np.array([2, self.in_dim, self.h1, self.h2, 0, 0, 0], dtype=np.int32)
        out[prefix + "temperature"] = np.array([self.temperature], dtype=np.float32)
        return out


# ---------------------------------------------------------------------------
# Model 2 & 3: Compact Regularized Neural Encoders (Subword / Dual + Skip)
# ---------------------------------------------------------------------------

class CompactDirNet:
    """Compact regularized Siamese-directional encoder + structural residual skip MLP."""

    def __init__(
        self,
        arch: str = "subword",
        num_buckets: int = 16384,
        emb_dim: int = 48,
        enc_dim: int = 64,
        bilin_dim: int = 24,
        pair_h1: int = 128,
        pair_h2: int = 64,
        seed: int = 42,
    ):
        assert arch in ("subword", "dual")
        self.arch = arch
        self.num_buckets = num_buckets
        self.emb_dim = emb_dim
        self.enc_dim = enc_dim
        self.bilin_dim = bilin_dim if arch == "dual" else 0
        self.pair_h1 = pair_h1
        self.pair_h2 = pair_h2
        self.temperature = 1.0

        rng = np.random.default_rng(seed)
        self.params: dict[str, np.ndarray] = {}
        if arch == "subword":
            self.params["W_emb"] = (rng.normal(0.0, 0.04, (num_buckets, emb_dim))).astype(np.float32)
        else:
            self.params["W_emb1"] = (rng.normal(0.0, 0.04, (num_buckets, emb_dim))).astype(np.float32)
            self.params["W_emb2"] = (rng.normal(0.0, 0.04, (num_buckets, emb_dim))).astype(np.float32)

        self.params["b_1"] = np.zeros(emb_dim, dtype=np.float32)
        self.params["b_2"] = np.zeros(emb_dim, dtype=np.float32)
        self.params["W_enc1"] = (rng.normal(0.0, math.sqrt(2.0 / (2 * emb_dim)), (2 * emb_dim, enc_dim))).astype(np.float32)
        self.params["b_enc1"] = np.zeros(enc_dim, dtype=np.float32)
        self.params["W_enc2"] = (rng.normal(0.0, math.sqrt(2.0 / enc_dim), (enc_dim, enc_dim))).astype(np.float32)
        self.params["b_enc2"] = np.zeros(enc_dim, dtype=np.float32)
        self.params["W_dom"] = (rng.normal(0.0, math.sqrt(1.0 / enc_dim), (enc_dim, NUM_DOMAINS))).astype(np.float32)
        self.params["b_dom"] = np.zeros(NUM_DOMAINS, dtype=np.float32)

        if arch == "dual":
            self.params["W_bilin"] = (rng.normal(0.0, math.sqrt(1.0 / enc_dim), (enc_dim, bilin_dim))).astype(np.float32)

        phi_dim = (
            4 * enc_dim
            + self.bilin_dim
            + 4
            + 3 * NUM_DOMAINS
            + 1
            + NUM_SYM_STRUCT
            + NUM_DIR_STRUCT
        )
        self.phi_dim = phi_dim
        self.params["W_p1"] = (rng.normal(0.0, math.sqrt(2.0 / phi_dim), (phi_dim, pair_h1))).astype(np.float32)
        self.params["b_p1"] = np.zeros(pair_h1, dtype=np.float32)
        self.params["W_p2"] = (rng.normal(0.0, math.sqrt(2.0 / pair_h1), (pair_h1, pair_h2))).astype(np.float32)
        self.params["b_p2"] = np.zeros(pair_h2, dtype=np.float32)
        self.params["W_out"] = (rng.normal(0.0, math.sqrt(1.0 / pair_h2), (pair_h2, NUM_CLASSES))).astype(np.float32)
        self.params["b_out"] = np.zeros(NUM_CLASSES, dtype=np.float32)

        # Direct residual structural-directional skip MLP (guaranteed generalizable gradient pathway)
        sk_dim = 5 + NUM_SYM_STRUCT + NUM_DIR_STRUCT  # 80
        self.sk_dim = sk_dim
        self.params["W_sk1"] = (rng.normal(0.0, math.sqrt(2.0 / sk_dim), (sk_dim, 64))).astype(np.float32)
        self.params["b_sk1"] = np.zeros(64, dtype=np.float32)
        self.params["W_sk2"] = (rng.normal(0.0, math.sqrt(1.0 / 64), (64, NUM_CLASSES))).astype(np.float32)

    def _encode_batch(self, X1: sparse.csr_matrix, X2: sparse.csr_matrix) -> dict[str, np.ndarray]:
        p = self.params
        if self.arch == "subword":
            z1_e = np.asarray(X1 @ p["W_emb"], dtype=np.float32) + p["b_1"]
            z2_e = np.asarray(X2 @ p["W_emb"], dtype=np.float32) + p["b_2"]
        else:
            z1_e = np.asarray(X1 @ p["W_emb1"], dtype=np.float32) + p["b_1"]
            z2_e = np.asarray(X2 @ p["W_emb2"], dtype=np.float32) + p["b_2"]

        a1_e = _gelu(z1_e)
        a2_e = _gelu(z2_e)
        u1, inv1 = _l2norm_forward(a1_e)
        u2, inv2 = _l2norm_forward(a2_e)

        cat = np.hstack([u1, u2])
        z1 = cat @ p["W_enc1"] + p["b_enc1"]
        h1 = _gelu(z1)
        z2 = h1 @ p["W_enc2"] + p["b_enc2"]
        h2 = _gelu(z2)
        e, inv_e = _l2norm_forward(h1 + h2)

        dom_logits = e @ p["W_dom"] + p["b_dom"]
        p_dom = _softmax(dom_logits)
        out = {
            "X1": X1, "X2": X2, "z1_e": z1_e, "z2_e": z2_e,
            "u1": u1, "inv1": inv1, "u2": u2, "inv2": inv2,
            "cat": cat, "z1": z1, "h1": h1, "z2": z2, "e": e, "inv_e": inv_e,
            "p_dom": p_dom,
        }
        if self.arch == "dual":
            out["bproj"] = e @ p["W_bilin"]
        return out

    def _build_phi(self, ea: dict, eb: dict, S_sym: np.ndarray, S_dir: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ua, ub = ea["e"], eb["e"]
        e_mul = ua * ub
        e_adiff = np.abs(ua - ub)
        e_avg = 0.5 * (ua + ub)
        e_sdiff = ua - ub

        cos_e = np.sum(e_mul, axis=1, keepdims=True)
        cos_1 = np.sum(ea["u1"] * eb["u1"], axis=1, keepdims=True)
        cos_2 = np.sum(ea["u2"] * eb["u2"], axis=1, keepdims=True)
        cos_x = 0.5 * (np.sum(ea["u1"] * eb["u2"], axis=1, keepdims=True) + np.sum(ea["u2"] * eb["u1"], axis=1, keepdims=True))

        da, db = ea["p_dom"], eb["p_dom"]
        d_avg = 0.5 * (da + db)
        d_diff = np.abs(da - db)
        d_mul = da * db
        d_dot = np.sum(d_mul, axis=1, keepdims=True)

        parts = [e_mul, e_adiff, e_avg, e_sdiff]
        if self.arch == "dual":
            parts.append(ea["bproj"] * eb["bproj"])
        parts.extend([cos_e, cos_1, cos_2, cos_x, d_avg, d_diff, d_mul, d_dot, S_sym, S_dir])
        phi = np.hstack(parts).astype(np.float32)
        sk_in = np.hstack([cos_e, cos_1, cos_2, cos_x, d_dot, S_sym, S_dir]).astype(np.float32)
        return phi, sk_in

    def _forward_raw_logits(self, ds: SupDataset, swapped: bool = False, batch_size: int = 1024) -> np.ndarray:
        n = len(ds.y)
        out = np.empty((n, NUM_CLASSES), dtype=np.float32)
        p = self.params
        for s in range(0, n, batch_size):
            e_idx = min(n, s + batch_size)
            if not swapped:
                ea = self._encode_batch(ds.X1_a[s:e_idx], ds.X2_a[s:e_idx])
                eb = self._encode_batch(ds.X1_b[s:e_idx], ds.X2_b[s:e_idx])
                sd = ds.S_dir[s:e_idx]
            else:
                ea = self._encode_batch(ds.X1_b[s:e_idx], ds.X2_b[s:e_idx])
                eb = self._encode_batch(ds.X1_a[s:e_idx], ds.X2_a[s:e_idx])
                sd = -ds.S_dir[s:e_idx]
            phi, sk_in = self._build_phi(ea, eb, ds.S_sym[s:e_idx], sd)
            a1 = _gelu(phi @ p["W_p1"] + p["b_p1"])
            a2 = _gelu(a1 @ p["W_p2"] + p["b_p2"])
            a_sk = _gelu(sk_in @ p["W_sk1"] + p["b_sk1"])
            out[s:e_idx] = a2 @ p["W_out"] + p["b_out"] + a_sk @ p["W_sk2"]
        return out

    def predict_equivariant_logits(self, ds: SupDataset) -> np.ndarray:
        l_ab = self._forward_raw_logits(ds, swapped=False)
        l_ba = self._forward_raw_logits(ds, swapped=True)
        return np.column_stack([
            0.5 * (l_ab[:, 0] + l_ba[:, 1]),
            0.5 * (l_ab[:, 1] + l_ba[:, 0]),
            0.5 * (l_ab[:, 2] + l_ba[:, 2]),
            0.5 * (l_ab[:, 3] + l_ba[:, 3]),
        ]).astype(np.float32)

    def predict_proba(self, ds: SupDataset) -> np.ndarray:
        return _softmax(self.predict_equivariant_logits(ds) / self.temperature)

    def fit(
        self,
        train_ds: SupDataset,
        val_ds: SupDataset,
        epochs: int = 6,
        batch_size: int = 256,
        lr: float = 2.6e-3,
        weight_decay: float = 4.0e-4,
        seed: int = 42,
        verbose: bool = True,
    ) -> list[dict]:
        rng = np.random.default_rng(seed)
        n = len(train_ds.y)
        p = self.params
        m_adam = {k: np.zeros_like(v) for k, v in p.items()}
        v_adam = {k: np.zeros_like(v) for k, v in p.items()}
        step = 0
        total_steps = epochs * ((n + batch_size - 1) // batch_size)
        lam_dom = 0.20 if train_ds.dom is not None else 0.0

        best_score = -1e9
        best_params = {k: v.copy() for k, v in p.items()}
        history = []

        def _enc_back(enc: dict, de: np.ndarray, du1: np.ndarray, du2: np.ndarray, dl_dom: np.ndarray, grads: dict):
            grads["W_dom"] += enc["e"].T @ dl_dom
            grads["b_dom"] += np.sum(dl_dom, axis=0)
            de = de + dl_dom @ p["W_dom"].T

            dh_sum = _l2norm_backward(de, enc["e"], enc["inv_e"])
            dz2 = dh_sum * _gelu_grad(enc["z2"])
            grads["W_enc2"] += enc["h1"].T @ dz2
            grads["b_enc2"] += np.sum(dz2, axis=0)
            dh1 = dh_sum + dz2 @ p["W_enc2"].T

            dz1 = dh1 * _gelu_grad(enc["z1"])
            grads["W_enc1"] += enc["cat"].T @ dz1
            grads["b_enc1"] += np.sum(dz1, axis=0)
            dcat = dz1 @ p["W_enc1"].T

            du1_t = du1 + dcat[:, : self.emb_dim]
            du2_t = du2 + dcat[:, self.emb_dim :]
            dz1_e = _l2norm_backward(du1_t, enc["u1"], enc["inv1"]) * _gelu_grad(enc["z1_e"])
            dz2_e = _l2norm_backward(du2_t, enc["u2"], enc["inv2"]) * _gelu_grad(enc["z2_e"])
            grads["b_1"] += np.sum(dz1_e, axis=0)
            grads["b_2"] += np.sum(dz2_e, axis=0)
            if self.arch == "subword":
                grads["W_emb"] += np.asarray(enc["X1"].T @ dz1_e, dtype=np.float32)
                grads["W_emb"] += np.asarray(enc["X2"].T @ dz2_e, dtype=np.float32)
            else:
                grads["W_emb1"] += np.asarray(enc["X1"].T @ dz1_e, dtype=np.float32)
                grads["W_emb2"] += np.asarray(enc["X2"].T @ dz2_e, dtype=np.float32)

        for epoch in range(1, epochs + 1):
            perm = rng.permutation(n)
            ep_loss = 0.0
            ep_b = 0

            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                bs = len(idx)
                step += 1
                lr_now = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * step / total_steps)))

                ea = self._encode_batch(train_ds.X1_a[idx], train_ds.X2_a[idx])
                eb = self._encode_batch(train_ds.X1_b[idx], train_ds.X2_b[idx])
                phi, sk_in = self._build_phi(ea, eb, train_ds.S_sym[idx], train_ds.S_dir[idx])
                yb = train_ds.y[idx]

                # Heavy dropout (0.55) on embedding block prevents memorizing training family nouns!
                emb_block_end = 4 * self.enc_dim + self.bilin_dim
                phi_d = phi.copy()
                emb_mask = (rng.random((bs, emb_block_end)) > 0.55).astype(np.float32) / 0.45
                phi_d[:, :emb_block_end] *= emb_mask

                z1 = phi_d @ p["W_p1"] + p["b_p1"]
                a1 = _gelu(z1)
                m1 = (rng.random(a1.shape) > 0.25).astype(np.float32) / 0.75
                a1_d = a1 * m1
                z2 = a1_d @ p["W_p2"] + p["b_p2"]
                a2 = _gelu(z2)
                m2 = (rng.random(a2.shape) > 0.15).astype(np.float32) / 0.85
                a2_d = a2 * m2

                z_sk = sk_in @ p["W_sk1"] + p["b_sk1"]
                a_sk = _gelu(z_sk)
                m_sk = (rng.random(a_sk.shape) > 0.10).astype(np.float32) / 0.90
                a_sk_d = a_sk * m_sk

                logits = a2_d @ p["W_out"] + p["b_out"] + a_sk_d @ p["W_sk2"]
                loss_main, dlogits = _safety_loss_and_grad(logits, yb)

                grads = {k: np.zeros_like(v) for k, v in p.items()}
                grads["W_sk2"] += a_sk_d.T @ dlogits
                da_sk = (dlogits @ p["W_sk2"].T) * m_sk
                dz_sk = da_sk * _gelu_grad(z_sk)
                grads["W_sk1"] += sk_in.T @ dz_sk
                grads["b_sk1"] += np.sum(dz_sk, axis=0)
                dsk_in = dz_sk @ p["W_sk1"].T

                grads["W_out"] += a2_d.T @ dlogits
                grads["b_out"] += np.sum(dlogits, axis=0)
                da2 = (dlogits @ p["W_out"].T) * m2
                dz2 = da2 * _gelu_grad(z2)
                grads["W_p2"] += a1_d.T @ dz2
                grads["b_p2"] += np.sum(dz2, axis=0)
                da1 = (dz2 @ p["W_p2"].T) * m1
                dz1 = da1 * _gelu_grad(z1)
                grads["W_p1"] += phi_d.T @ dz1
                grads["b_p1"] += np.sum(dz1, axis=0)
                dphi = dz1 @ p["W_p1"].T
                dphi[:, :emb_block_end] *= emb_mask

                D = self.enc_dim
                o = 0
                d_emul = dphi[:, o : o + D]; o += D
                d_eadiff = dphi[:, o : o + D]; o += D
                d_eavg = dphi[:, o : o + D]; o += D
                d_esdiff = dphi[:, o : o + D]; o += D
                d_bilin = None
                if self.arch == "dual":
                    d_bilin = dphi[:, o : o + self.bilin_dim]; o += self.bilin_dim
                d_cose = dphi[:, o : o + 1] + dsk_in[:, 0:1]; o += 1
                d_cos1 = dphi[:, o : o + 1] + dsk_in[:, 1:2]; o += 1
                d_cos2 = dphi[:, o : o + 1] + dsk_in[:, 2:3]; o += 1
                d_cosx = dphi[:, o : o + 1] + dsk_in[:, 3:4]; o += 1
                d_davg = dphi[:, o : o + NUM_DOMAINS]; o += NUM_DOMAINS
                d_ddiff = dphi[:, o : o + NUM_DOMAINS]; o += NUM_DOMAINS
                d_dmul = dphi[:, o : o + NUM_DOMAINS]; o += NUM_DOMAINS
                d_ddot = dphi[:, o : o + 1] + dsk_in[:, 4:5]; o += 1

                ua, ub = ea["e"], eb["e"]
                sgn_e = np.where(ua >= ub, 1.0, -1.0).astype(np.float32)
                dea = (d_emul + d_cose) * ub + d_eadiff * sgn_e + 0.5 * d_eavg + d_esdiff
                deb = (d_emul + d_cose) * ua - d_eadiff * sgn_e + 0.5 * d_eavg - d_esdiff

                if self.arch == "dual" and d_bilin is not None:
                    dbpa = d_bilin * eb["bproj"]
                    dbpb = d_bilin * ea["bproj"]
                    grads["W_bilin"] += ua.T @ dbpa + ub.T @ dbpb
                    dea += dbpa @ p["W_bilin"].T
                    deb += dbpb @ p["W_bilin"].T

                du1a = d_cos1 * eb["u1"] + 0.5 * d_cosx * eb["u2"]
                du1b = d_cos1 * ea["u1"] + 0.5 * d_cosx * ea["u2"]
                du2a = d_cos2 * eb["u2"] + 0.5 * d_cosx * eb["u1"]
                du2b = d_cos2 * ea["u2"] + 0.5 * d_cosx * ea["u1"]

                da, db = ea["p_dom"], eb["p_dom"]
                sgn_d = np.where(da >= db, 1.0, -1.0).astype(np.float32)
                dda = 0.5 * d_davg + d_ddiff * sgn_d + (d_dmul + d_ddot) * db
                ddb = 0.5 * d_davg - d_ddiff * sgn_d + (d_dmul + d_ddot) * da
                dl_da = da * (dda - np.sum(dda * da, axis=1, keepdims=True))
                dl_db = db * (ddb - np.sum(ddb * db, axis=1, keepdims=True))

                loss_dom = 0.0
                if lam_dom > 0.0:
                    ar = np.arange(bs)
                    yd = train_ds.dom[idx]
                    loss_dom = float(-0.5 * (np.mean(np.log(da[ar, yd] + 1e-7)) + np.mean(np.log(db[ar, yd] + 1e-7))))
                    ga = da.copy(); ga[ar, yd] -= 1.0
                    gb = db.copy(); gb[ar, yd] -= 1.0
                    dl_da += (0.5 * lam_dom / bs) * ga
                    dl_db += (0.5 * lam_dom / bs) * gb

                _enc_back(ea, dea, du1a, du2a, dl_da, grads)
                _enc_back(eb, deb, du1b, du2b, dl_db, grads)

                bc1 = 1.0 - 0.9**step
                bc2 = 1.0 - 0.999**step
                for k, g in grads.items():
                    gn = float(np.linalg.norm(g))
                    if gn > 5.0:
                        g = g * (5.0 / gn)
                    m_adam[k] = 0.9 * m_adam[k] + 0.1 * g
                    v_adam[k] = 0.999 * v_adam[k] + 0.001 * (g * g)
                    if p[k].ndim >= 2:
                        wd = weight_decay * (4.0 if k in ("W_emb", "W_emb1", "W_emb2") else 1.0)
                        p[k] -= lr_now * wd * p[k]
                    p[k] -= lr_now * (m_adam[k] / bc1) / (np.sqrt(v_adam[k] / bc2) + 1e-8)

                ep_loss += loss_main + lam_dom * loss_dom
                ep_b += 1

            vp = self.predict_proba(val_ds)
            vy = val_ds.y
            pa = (vp[:, 0] >= 0.55) & ((vp[:, 0] - vp[:, 1]) >= 0.25) & (vp[:, 0] > vp[:, 2]) & (vp[:, 3] < 0.25) & (val_ds.trunc_hard < 0.5) & (val_ds.exact_dup < 0.5)
            pb = (vp[:, 1] >= 0.55) & ((vp[:, 1] - vp[:, 0]) >= 0.25) & (vp[:, 1] > vp[:, 2]) & (vp[:, 3] < 0.25) & (val_ds.trunc_hard < 0.5) & (val_ds.exact_dup < 0.5)
            tp = int(np.sum((pa & (vy == 0)) | (pb & (vy == 1))))
            wd = int(np.sum((pa & (vy == 1)) | (pb & (vy == 0))))
            fr = int(np.sum((pa | pb) & (vy >= 2)))
            unr_tp = int(np.sum((vp[:, 3] >= 0.45) & (vp[:, 3] > vp[:, 2]) & (vy == 3)))
            tot_dir = max(1, int(np.sum(vy <= 1)))
            tot_unr = max(1, int(np.sum(vy == 3)))
            vnll = float(-np.mean(np.log(vp[np.arange(len(vy)), vy] + 1e-7)))
            score = (tp / tot_dir) + 0.25 * (unr_tp / tot_unr) - 6.0 * ((wd + fr) / len(vy)) - 0.10 * vnll

            rec = {"epoch": epoch, "loss": round(ep_loss / max(1, ep_b), 4), "val_nll": round(vnll, 4), "tp": tp, "wd": wd, "fr": fr, "unr_tp": unr_tp, "score": round(score, 4)}
            history.append(rec)
            if verbose:
                print(f"  [{self.arch}] ep {epoch:02d}/{epochs} | loss={rec['loss']:.4f} | val_fam nll={vnll:.4f} tp={tp}/{tot_dir} wd={wd} fr={fr} unr={unr_tp}/{tot_unr}", flush=True)
            if score >= best_score:
                best_score = score
                best_params = {k: v.copy() for k, v in p.items()}

        self.params = best_params
        return history

    def export_quantized_dict(self, prefix: str = "") -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for k, v in self.params.items():
            if k in ("W_emb", "W_emb1", "W_emb2"):
                scales = np.max(np.abs(v), axis=1, keepdims=True) / 127.0
                scales = np.where(scales < 1e-8, 1.0, scales).astype(np.float16)
                q = np.clip(np.round(v / scales.astype(np.float32)), -127, 127).astype(np.int8)
                out[prefix + k + "_q"] = q
                out[prefix + k + "_scale"] = scales.reshape(-1)
            else:
                out[prefix + k] = v.astype(np.float16)
        out[prefix + "meta"] = np.array(
            [1 if self.arch == "dual" else 0, self.num_buckets, self.emb_dim, self.enc_dim, self.bilin_dim, self.pair_h1, self.pair_h2],
            dtype=np.int32,
        )
        out[prefix + "temperature"] = np.array([self.temperature], dtype=np.float32)
        return out

    def quantize_in_place(self) -> None:
        qd = self.export_quantized_dict("")
        for k in list(self.params.keys()):
            if k in ("W_emb", "W_emb1", "W_emb2"):
                self.params[k] = qd[k + "_q"].astype(np.float32) * qd[k + "_scale"].astype(np.float32)[:, None]
            else:
                self.params[k] = qd[k].astype(np.float32)
