"""Standalone offline multilingual directional email supersession predictor (v3).

API:
  predict(a, b) -> "a_replaces_b" | "b_replaces_a" | "keep_both" | "unrelated"

Each argument `a`, `b` is a dict or object exposing ONLY `subject`, `preview`, and `received`.
Never reads `sent`, labels, domains, languages, or extra metadata.
Ignores `received` for direction so late deliveries never flip direction.
Guarantees bit-identical equivariance under (a, b) <-> (b, a).
Pure Python + NumPy only (zero scipy/sklearn imports at inference).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "3")

import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from features import (
    ParsedMsg,
    encode_dual_msg,
    encode_subword_msg,
    extract_msg_fields,
    extract_pair_features,
    parse_msg,
)

LABELS = ("a_replaces_b", "b_replaces_a", "keep_both", "unrelated")
DEFAULT_BUNDLE_PATH = _HERE / "frozen" / "supersession_dir_v3_int8.npz"
_CACHE: dict[str, dict] = {}


def _gelu(x: np.ndarray) -> np.ndarray:
    c = 0.7978845608028654
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * x * x * x)))


def _softmax_vec(z: np.ndarray) -> np.ndarray:
    z = z - float(np.max(z))
    e = np.exp(z)
    return e / float(np.sum(e))


def _l2norm_vec(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return x / float(np.sqrt(float(np.dot(x, x)) + eps))


def _load_bundle(path: Path | None = None) -> dict:
    p = path or DEFAULT_BUNDLE_PATH
    key = str(p.resolve())
    if key in _CACHE:
        return _CACHE[key]
    data = np.load(p, allow_pickle=False)
    n_models = int(data["n_models"][0])
    weights = data["model_weights"].astype(np.float32)
    weights = weights / float(np.sum(weights))
    th = data["thresholds"].astype(np.float32)
    thresholds = {
        "tau_replace": float(th[0]),
        "tau_margin": float(th[1]),
        "tau_unrelated": float(th[2]),
        "tau_unr_veto": float(th[3]),
        "tau_kb_veto": float(th[4]),
        "tau_opp_veto": float(th[5]),
        "tau_kb_margin": float(th[6]),
    }
    idf_words = data["idf_words"].tolist()
    idf_vals = data["idf_vals"].astype(np.float32).tolist()
    idf_map = {str(w): float(v) for w, v in zip(idf_words, idf_vals)}

    models: list[dict] = []
    for idx in range(n_models):
        pref = f"m{idx}_"
        meta = data[pref + "meta"].astype(np.int32)
        kind = int(meta[0])  # 0=subword, 1=dual, 2=struct_mlp
        m: dict = {"kind": kind, "temperature": float(data[pref + "temperature"][0])}
        if kind == 2:
            for k in ("W1", "b1", "W2", "b2", "W_out", "b_out", "W_lin"):
                m[k] = data[pref + k].astype(np.float32)
        else:
            m["num_buckets"] = int(meta[1])
            m["emb_dim"] = int(meta[2])
            m["enc_dim"] = int(meta[3])
            m["bilin_dim"] = int(meta[4])
            if kind == 0:
                m["W_emb"] = (
                    data[pref + "W_emb_q"].astype(np.float32)
                    * data[pref + "W_emb_scale"].astype(np.float32)[:, None]
                )
            else:
                m["W_emb1"] = (
                    data[pref + "W_emb1_q"].astype(np.float32)
                    * data[pref + "W_emb1_scale"].astype(np.float32)[:, None]
                )
                m["W_emb2"] = (
                    data[pref + "W_emb2_q"].astype(np.float32)
                    * data[pref + "W_emb2_scale"].astype(np.float32)[:, None]
                )
                m["W_bilin"] = data[pref + "W_bilin"].astype(np.float32)
            for k in (
                "b_1", "b_2", "W_enc1", "b_enc1", "W_enc2", "b_enc2",
                "W_dom", "b_dom", "W_p1", "b_p1", "W_p2", "b_p2", "W_out", "b_out",
                "W_sk1", "b_sk1", "W_sk2",
            ):
                m[k] = data[pref + k].astype(np.float32)
        models.append(m)

    bundle = {"models": models, "weights": weights, "thresholds": thresholds, "idf_map": idf_map}
    _CACHE[key] = bundle
    return bundle


def _sparse_lookup(W: np.ndarray, idx: list[int], val: list[float]) -> np.ndarray:
    if not idx:
        return np.zeros(W.shape[1], dtype=np.float32)
    return (np.asarray(val, dtype=np.float32) @ W[np.asarray(idx, dtype=np.int32)]).astype(np.float32)


def _encode_one(m: dict, i1: list[int], v1: list[float], i2: list[int], v2: list[float]) -> tuple:
    if m["kind"] == 0:
        z1 = _sparse_lookup(m["W_emb"], i1, v1) + m["b_1"]
        z2 = _sparse_lookup(m["W_emb"], i2, v2) + m["b_2"]
    else:
        z1 = _sparse_lookup(m["W_emb1"], i1, v1) + m["b_1"]
        z2 = _sparse_lookup(m["W_emb2"], i2, v2) + m["b_2"]

    u1 = _l2norm_vec(_gelu(z1))
    u2 = _l2norm_vec(_gelu(z2))
    cat = np.concatenate([u1, u2])
    h1 = _gelu(cat @ m["W_enc1"] + m["b_enc1"])
    h2 = _gelu(h1 @ m["W_enc2"] + m["b_enc2"])
    e = _l2norm_vec(h1 + h2)
    p_dom = _softmax_vec(e @ m["W_dom"] + m["b_dom"])
    bproj = (e @ m["W_bilin"]) if m["kind"] == 1 else None
    return e, u1, u2, p_dom, bproj


def _neural_logits(m: dict, enc_a: tuple, enc_b: tuple, sym_arr: np.ndarray, dir_arr: np.ndarray) -> np.ndarray:
    ua, u1a, u2a, da, bpa = enc_a
    ub, u1b, u2b, db, bpb = enc_b
    e_mul = ua * ub
    cos_e = float(np.sum(e_mul))
    cos_1 = float(np.dot(u1a, u1b))
    cos_2 = float(np.dot(u2a, u2b))
    cos_x = 0.5 * (float(np.dot(u1a, u2b)) + float(np.dot(u1b, u2a)))
    d_mul = da * db
    d_dot = float(np.sum(d_mul))

    parts = [e_mul, np.abs(ua - ub), 0.5 * (ua + ub), ua - ub]
    if m["kind"] == 1:
        parts.append(bpa * bpb)
    parts.extend([
        np.array([cos_e, cos_1, cos_2, cos_x], dtype=np.float32),
        0.5 * (da + db),
        np.abs(da - db),
        d_mul,
        np.array([d_dot], dtype=np.float32),
        sym_arr,
        dir_arr,
    ])
    phi = np.concatenate(parts)
    sk_in = np.concatenate([
        np.array([cos_e, cos_1, cos_2, cos_x, d_dot], dtype=np.float32),
        sym_arr,
        dir_arr,
    ])
    a1 = _gelu(phi @ m["W_p1"] + m["b_p1"])
    a2 = _gelu(a1 @ m["W_p2"] + m["b_p2"])
    a_sk = _gelu(sk_in @ m["W_sk1"] + m["b_sk1"])
    return a2 @ m["W_out"] + m["b_out"] + a_sk @ m["W_sk2"]


def _struct_logits(m: dict, sym_arr: np.ndarray, dir_arr: np.ndarray) -> np.ndarray:
    x = np.concatenate([sym_arr, dir_arr])
    a1 = _gelu(x @ m["W1"] + m["b1"])
    a2 = _gelu(a1 @ m["W2"] + m["b2"])
    return a2 @ m["W_out"] + m["b_out"] + x @ m["W_lin"]


def _evaluate_ensemble(a, b, bundle_path: Path | None = None) -> tuple[np.ndarray, bool, bool, bool]:
    """Return (probs_stack[M, 4], is_empty, trunc_hard, exact_dup) with bit-identical equivariance."""
    sa, pa_str, _ = extract_msg_fields(a)
    sb, pb_str, _ = extract_msg_fields(b)
    if not (sa.strip() or pa_str.strip()) or not (sb.strip() or pb_str.strip()):
        return np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32), True, False, False

    swapped = (sa, pa_str) > (sb, pb_str)
    first_obj, second_obj = (b, a) if swapped else (a, b)

    bundle = _load_bundle(bundle_path)
    p1: ParsedMsg = parse_msg(first_obj)
    p2: ParsedMsg = parse_msg(second_obj)
    trunc_hard = p1.trunc_hard or p1.trunc_soft or p2.trunc_hard or p2.trunc_soft
    exact_dup = bool(p1.norm_alnum and p1.norm_alnum == p2.norm_alnum)

    s_sym, s_dir = extract_pair_features(p1, p2, bundle["idf_map"])
    sym_arr = np.asarray(s_sym, dtype=np.float32)
    dir_arr = np.asarray(s_dir, dtype=np.float32)

    sw_cache: dict[int, tuple] = {}
    du_cache: dict[int, tuple] = {}
    probs_list: list[np.ndarray] = []

    for m in bundle["models"]:
        kind = m["kind"]
        if kind == 2:
            l_12 = _struct_logits(m, sym_arr, dir_arr)
            l_21 = _struct_logits(m, sym_arr, -dir_arr)
        else:
            nb = m["num_buckets"]
            if kind == 1:
                if nb not in du_cache:
                    du_cache[nb] = (encode_dual_msg(p1, nb), encode_dual_msg(p2, nb))
                e1_in, e2_in = du_cache[nb]
            else:
                if nb not in sw_cache:
                    sw_cache[nb] = (encode_subword_msg(p1, nb), encode_subword_msg(p2, nb))
                e1_in, e2_in = sw_cache[nb]
            enc1 = _encode_one(m, *e1_in)
            enc2 = _encode_one(m, *e2_in)
            l_12 = _neural_logits(m, enc1, enc2, sym_arr, dir_arr)
            l_21 = _neural_logits(m, enc2, enc1, sym_arr, -dir_arr)

        eq = np.array(
            [
                0.5 * (l_12[0] + l_21[1]),
                0.5 * (l_12[1] + l_21[0]),
                0.5 * (l_12[2] + l_21[2]),
                0.5 * (l_12[3] + l_21[3]),
            ],
            dtype=np.float32,
        )
        pr = _softmax_vec(eq / m["temperature"])
        if swapped:
            pr = np.array([pr[1], pr[0], pr[2], pr[3]], dtype=np.float32)
        probs_list.append(pr)

    return np.stack(probs_list, axis=0), False, trunc_hard, exact_dup


def predict_proba(a, b, bundle_path: Path | None = None) -> dict[str, float]:
    """Return weighted ensemble probabilities for diagnostics."""
    stack, is_empty, trunc_hard, exact_dup = _evaluate_ensemble(a, b, bundle_path)
    if is_empty:
        return {"a_replaces_b": 0.0, "b_replaces_a": 0.0, "keep_both": 0.0, "unrelated": 1.0}
    w = _load_bundle(bundle_path)["weights"]
    p_mean = w @ stack
    if trunc_hard or exact_dup:
        rem = float(p_mean[0] + p_mean[1])
        p_mean = np.array([0.0, 0.0, float(p_mean[2]) + rem, float(p_mean[3])], dtype=np.float32)
    return {lbl: float(p_mean[i]) for i, lbl in enumerate(LABELS)}


def predict(a, b, bundle_path: Path | None = None) -> str:
    """Return one of 'a_replaces_b', 'b_replaces_a', 'keep_both', or 'unrelated'."""
    stack, is_empty, trunc_hard, exact_dup = _evaluate_ensemble(a, b, bundle_path)
    if is_empty:
        return "unrelated"
    bundle = _load_bundle(bundle_path)
    th = bundle["thresholds"]
    w = bundle["weights"]
    p_mean = w @ stack

    max_a = float(np.max(stack[:, 0]))
    max_b = float(np.max(stack[:, 1]))
    max_kb = float(np.max(stack[:, 2]))
    max_unr = float(np.max(stack[:, 3]))

    all_prefer_a = bool(np.all(stack[:, 0] > stack[:, 1])) and (max_b < th["tau_opp_veto"])
    all_prefer_b = bool(np.all(stack[:, 1] > stack[:, 0])) and (max_a < th["tau_opp_veto"])

    can_replace = (
        (not trunc_hard)
        and (not exact_dup)
        and (max_unr < th["tau_unr_veto"])
        and (max_kb < th["tau_kb_veto"])
    )
    if can_replace:
        if (
            all_prefer_a
            and float(p_mean[0]) >= th["tau_replace"]
            and float(p_mean[0] - p_mean[1]) >= th["tau_margin"]
            and float(p_mean[0] - p_mean[2]) >= th["tau_kb_margin"]
        ):
            return "a_replaces_b"
        if (
            all_prefer_b
            and float(p_mean[1]) >= th["tau_replace"]
            and float(p_mean[1] - p_mean[0]) >= th["tau_margin"]
            and float(p_mean[1] - p_mean[2]) >= th["tau_kb_margin"]
        ):
            return "b_replaces_a"

    if float(p_mean[3]) >= th["tau_unrelated"] and float(p_mean[3]) > float(p_mean[2]):
        return "unrelated"
    return "keep_both"
