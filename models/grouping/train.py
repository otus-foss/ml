"""Train and export the v3 grouping baseline.

Use PYTHONHASHSEED=0 for replay. Calibration uses val_fam and challenge_val.
All splits are synthetic development data and may share templates.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "3"
os.environ["OPENBLAS_NUM_THREADS"] = "3"
os.environ["MKL_NUM_THREADS"] = "3"
os.environ["NUMEXPR_NUM_THREADS"] = "3"
os.environ["VECLIB_MAXIMUM_THREADS"] = "3"

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from data_gen import (
    DIRECTIONLESS_FAMILIES,
    LABELS,
    generate_all_datasets,
)
from features import parse_msg
from models import (
    CompactDirNet,
    StructDirMLP,
    SupDataset,
    _softmax,
    fit_idf_map,
    prepare_dataset,
)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def fit_temperature_4class(logits: np.ndarray, y: np.ndarray, mask: np.ndarray | None = None) -> float:
    if mask is not None:
        logits = logits[mask]
        y = y[mask]
    ar = np.arange(len(y))

    def _nll(T: float) -> float:
        p = _softmax(logits / T)
        return float(-np.mean(np.log(p[ar, y] + 1e-7)))

    res = minimize_scalar(_nll, bounds=(0.80, 1.50), method="bounded")
    return round(float(res.x), 4)


def decide_weighted_veto(
    probs_stack: np.ndarray,
    trunc_any: np.ndarray,
    exact_dup: np.ndarray,
    model_weights: np.ndarray,
    tau_replace: float,
    tau_margin: float,
    tau_unrelated: float,
    tau_unr_veto: float = 0.25,
    tau_kb_veto: float = 0.72,
    tau_opp_veto: float = 0.22,
    tau_kb_margin: float = 0.06,
) -> np.ndarray:
    """Weighted probability ensemble with strict multi-model directional & safety vetoes.

    probs_stack: (M, N, 4) where 0=a_replaces_b, 1=b_replaces_a, 2=keep_both, 3=unrelated.
    """
    w = np.asarray(model_weights, dtype=np.float32)
    w = w / np.sum(w)
    p_mean = np.tensordot(w, probs_stack, axes=(0, 0))  # (N, 4)

    max_a = np.max(probs_stack[:, :, 0], axis=0)
    max_b = np.max(probs_stack[:, :, 1], axis=0)
    max_kb = np.max(probs_stack[:, :, 2], axis=0)
    max_unr = np.max(probs_stack[:, :, 3], axis=0)

    all_prefer_a = np.all(probs_stack[:, :, 0] > probs_stack[:, :, 1], axis=0) & (max_b < tau_opp_veto)
    all_prefer_b = np.all(probs_stack[:, :, 1] > probs_stack[:, :, 0], axis=0) & (max_a < tau_opp_veto)

    can_replace = (
        (trunc_any < 0.5)
        & (exact_dup < 0.5)
        & (max_unr < tau_unr_veto)
        & (max_kb < tau_kb_veto)
    )

    pred = np.full(probs_stack.shape[1], 2, dtype=np.int32)  # Default safe abstain: keep_both
    is_unr = (p_mean[:, 3] >= tau_unrelated) & (p_mean[:, 3] > p_mean[:, 2])
    pred[is_unr] = 3

    rep_a = (
        can_replace
        & all_prefer_a
        & (p_mean[:, 0] >= tau_replace)
        & ((p_mean[:, 0] - p_mean[:, 1]) >= tau_margin)
        & ((p_mean[:, 0] - p_mean[:, 2]) >= tau_kb_margin)
    )
    rep_b = (
        can_replace
        & all_prefer_b
        & (p_mean[:, 1] >= tau_replace)
        & ((p_mean[:, 1] - p_mean[:, 0]) >= tau_margin)
        & ((p_mean[:, 1] - p_mean[:, 2]) >= tau_kb_margin)
    )
    pred[rep_a] = 0
    pred[rep_b] = 1
    return pred


def evaluate_predictions(rows: list[dict], y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    n = len(y_true)
    acc = float(np.mean(y_true == y_pred))

    is_true_dir = y_true <= 1
    is_pred_dir = y_pred <= 1
    tp_dir = int(np.sum((y_pred == y_true) & is_true_dir))
    wrong_dir = int(np.sum(((y_pred == 0) & (y_true == 1)) | ((y_pred == 1) & (y_true == 0))))
    false_rep_kb = int(np.sum(is_pred_dir & (y_true == 2)))
    false_rep_unr = int(np.sum(is_pred_dir & (y_true == 3)))
    false_rep = false_rep_kb + false_rep_unr
    pred_dir_tot = int(np.sum(is_pred_dir))
    true_dir_tot = int(np.sum(is_true_dir))

    explicit_mask = np.array([r["family"] not in DIRECTIONLESS_FAMILIES for r in rows], dtype=bool)
    exp_dir_mask = is_true_dir & explicit_mask
    exp_tp_dir = int(np.sum((y_pred == y_true) & exp_dir_mask))
    exp_tot_dir = int(np.sum(exp_dir_mask))

    unr_tp = int(np.sum((y_pred == 3) & (y_true == 3)))
    unr_fp = int(np.sum((y_pred == 3) & (y_true != 3)))
    unr_tot = int(np.sum(y_true == 3))

    kb_tot = int(np.sum(y_true == 2))
    kb_safe = int(np.sum((y_pred >= 2) & (y_true == 2)))

    return {
        "n": n,
        "accuracy": round(acc, 4),
        "replace_precision": round(tp_dir / pred_dir_tot, 4) if pred_dir_tot else 1.0,
        "replace_recall_all": round(tp_dir / max(1, true_dir_tot), 4),
        "replace_recall_explicit": round(exp_tp_dir / max(1, exp_tot_dir), 4),
        "tp_dir": tp_dir,
        "exp_tp_dir": exp_tp_dir,
        "exp_tot_dir": exp_tot_dir,
        "wrong_dir": wrong_dir,
        "false_rep_kb": false_rep_kb,
        "false_rep_unr": false_rep_unr,
        "false_rep_total": false_rep,
        "unsafe_proposals": wrong_dir + false_rep,
        "kb_never_replaced_rate": round(kb_safe / max(1, kb_tot), 4),
        "unrelated_recall": round(unr_tp / max(1, unr_tot), 4),
        "unrelated_precision": round(unr_tp / max(1, unr_tp + unr_fp), 4),
    }


def calibrate_ensemble(
    val_stack: np.ndarray,
    val_ds: SupDataset,
    val_rows: list[dict],
    chal_stack: np.ndarray,
    chal_ds: SupDataset,
    chal_rows: list[dict],
    weight_candidates: list[list[float]] | None = None,
) -> dict:
    """Grid-search safety-first ensemble weights & thresholds strictly on val_fam + challenge_val."""
    M = val_stack.shape[0]
    if weight_candidates is None:
        weight_candidates = [[1.0]] if M == 1 else [
            [0.45, 0.275, 0.275],
            [0.55, 0.225, 0.225],
            [0.65, 0.175, 0.175],
        ]

    best = None
    best_obj = -1e9
    for w in weight_candidates:
        w_arr = np.asarray(w, dtype=np.float32)
        for tau_rep in np.linspace(0.50, 0.86, 19):
            for tau_m in (0.20, 0.28, 0.35):
                for tau_kb_v in (0.68, 0.78):
                    for tau_unr in (0.42, 0.50, 0.58):
                        pv = decide_weighted_veto(
                            val_stack, val_ds.trunc_hard, val_ds.exact_dup, w_arr,
                            float(tau_rep), float(tau_m), float(tau_unr),
                            tau_unr_veto=0.25, tau_kb_veto=float(tau_kb_v),
                        )
                        pc = decide_weighted_veto(
                            chal_stack, chal_ds.trunc_hard, chal_ds.exact_dup, w_arr,
                            float(tau_rep), float(tau_m), float(tau_unr),
                            tau_unr_veto=0.25, tau_kb_veto=float(tau_kb_v),
                        )
                        mv = evaluate_predictions(val_rows, val_ds.y, pv)
                        mc = evaluate_predictions(chal_rows, chal_ds.y, pc)
                        if mc["unsafe_proposals"] > 0:
                            continue
                        if mv["false_rep_total"] > 0 or mv["wrong_dir"] > 0 or mv["replace_precision"] < 0.995:
                            continue
                        if mv["unrelated_precision"] < 0.78 or mc["unrelated_precision"] < 0.90:
                            continue
                        obj = (
                            1.5 * mv["replace_recall_explicit"]
                            + 1.0 * mc["replace_recall_explicit"]
                            + 0.35 * mv["unrelated_recall"]
                            + 0.35 * mc["unrelated_recall"]
                        )
                        if obj > best_obj:
                            best_obj = obj
                            best = (w, float(tau_rep), float(tau_m), float(tau_unr), float(tau_kb_v))

    if best is None:
        best = (weight_candidates[0], 0.72, 0.30, 0.48, 0.65)

    w_sel, tr, tm, tu, tkv = best
    return {
        "model_weights": [round(float(x), 4) for x in w_sel],
        "tau_replace": round(min(0.92, tr + 0.02), 4),
        "tau_margin": round(min(0.50, tm + 0.02), 4),
        "tau_unrelated": round(tu, 4),
        "tau_unr_veto": 0.25,
        "tau_kb_veto": round(tkv, 4),
        "tau_opp_veto": 0.22,
        "tau_kb_margin": 0.06,
    }


def build_tfidf_baseline_matrix(rows: list[dict], ds: SupDataset, vw: HashingVectorizer, vc: HashingVectorizer) -> np.ndarray:
    ta, tb = [], []
    for r in rows:
        pa, pb = parse_msg(r["a"]), parse_msg(r["b"])
        ta.append(pa.subj_fold + " " + pa.prev_fold)
        tb.append(pb.subj_fold + " " + pb.prev_fold)
    wa, wb = vw.transform(ta), vw.transform(tb)
    ca, cb = vc.transform(ta), vc.transform(tb)
    cos = np.column_stack([
        np.asarray(wa.multiply(wb).sum(axis=1)).ravel(),
        np.asarray(ca.multiply(cb).sum(axis=1)).ravel(),
    ]).astype(np.float32)
    return np.hstack([ds.S_sym, ds.S_dir, cos])


def save_frozen_bundle(
    path: Path,
    models: list,
    idf_map: dict[str, float],
    cfg: dict,
) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    sorted_idf = sorted(idf_map.items())
    arrays: dict[str, np.ndarray] = {
        "n_models": np.array([len(models)], dtype=np.int32),
        "model_weights": np.array(cfg["model_weights"], dtype=np.float32),
        "thresholds": np.array(
            [
                cfg["tau_replace"],
                cfg["tau_margin"],
                cfg["tau_unrelated"],
                cfg["tau_unr_veto"],
                cfg["tau_kb_veto"],
                cfg["tau_opp_veto"],
                cfg["tau_kb_margin"],
            ],
            dtype=np.float32,
        ),
        "idf_words": np.array([k for k, _ in sorted_idf], dtype="U32"),
        "idf_vals": np.array([v for _, v in sorted_idf], dtype=np.float16),
    }
    for idx, m in enumerate(models):
        arrays.update(m.export_quantized_dict(prefix=f"m{idx}_"))
    np.savez(path, **arrays)
    return path.stat().st_size


def main(out_root: Path | None = None, run_baselines: bool = True) -> dict:
    root = out_root or ROOT
    data_dir = root / "data"
    exp_dir = root / "experiments"
    frozen_dir = root / "frozen"
    exp_dir.mkdir(parents=True, exist_ok=True)
    frozen_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print("Step 1: Generating synthetic data and checking for exact pair overlap...", flush=True)
    data_info = generate_all_datasets(data_dir)

    tr_rows = load_jsonl(data_dir / "train.jsonl")
    vf_rows = load_jsonl(data_dir / "val_fam.jsonl")
    tf_rows = load_jsonl(data_dir / "test_fam.jsonl")
    cv_rows = load_jsonl(data_dir / "challenge_val.jsonl")
    ct_rows = load_jsonl(data_dir / "challenge_test.jsonl")

    print("Step 2: Fitting IDF map strictly on train.jsonl...", flush=True)
    idf_map = fit_idf_map(tr_rows, min_df=5, max_vocab=4096)
    print(f"  IDF vocab size: {len(idf_map)}", flush=True)

    print("Step 3: Encoding datasets (with exact swap augmentation on train)...", flush=True)
    ds_tr_sw = prepare_dataset(tr_rows, idf_map, arch="subword", num_buckets=16384, augment_swap=True)
    ds_vf_sw = prepare_dataset(vf_rows, idf_map, arch="subword", num_buckets=16384, augment_swap=False)
    ds_tf_sw = prepare_dataset(tf_rows, idf_map, arch="subword", num_buckets=16384, augment_swap=False)
    ds_cv_sw = prepare_dataset(cv_rows, idf_map, arch="subword", num_buckets=16384, augment_swap=False)
    ds_ct_sw = prepare_dataset(ct_rows, idf_map, arch="subword", num_buckets=16384, augment_swap=False)

    ds_tr_du = prepare_dataset(tr_rows, idf_map, arch="dual", num_buckets=12288, augment_swap=True)
    ds_vf_du = prepare_dataset(vf_rows, idf_map, arch="dual", num_buckets=12288, augment_swap=False)
    ds_tf_du = prepare_dataset(tf_rows, idf_map, arch="dual", num_buckets=12288, augment_swap=False)
    ds_cv_du = prepare_dataset(cv_rows, idf_map, arch="dual", num_buckets=12288, augment_swap=False)
    ds_ct_du = prepare_dataset(ct_rows, idf_map, arch="dual", num_buckets=12288, augment_swap=False)

    report: dict = {"data_info": data_info, "idf_vocab": len(idf_map), "models": {}}
    vf_temp_mask = np.array([r["family"] not in DIRECTIONLESS_FAMILIES for r in vf_rows], dtype=bool)

    if run_baselines:
        print("\n=== Baseline 1: Structural + Directional + TF-IDF LogisticRegression ===", flush=True)
        vw = HashingVectorizer(n_features=2**15, ngram_range=(1, 2), norm="l2", alternate_sign=True)
        vc = HashingVectorizer(n_features=2**15, analyzer="char_wb", ngram_range=(3, 5), norm="l2", alternate_sign=True)
        ds_tr_ns = prepare_dataset(tr_rows, idf_map, arch="subword", num_buckets=16384, augment_swap=False)
        X_tr = build_tfidf_baseline_matrix(tr_rows, ds_tr_ns, vw, vc)
        X_vf = build_tfidf_baseline_matrix(vf_rows, ds_vf_sw, vw, vc)
        X_tf = build_tfidf_baseline_matrix(tf_rows, ds_tf_sw, vw, vc)
        X_cv = build_tfidf_baseline_matrix(cv_rows, ds_cv_sw, vw, vc)
        X_ct = build_tfidf_baseline_matrix(ct_rows, ds_ct_sw, vw, vc)
        sc = StandardScaler()
        clf = LogisticRegression(alpha=2.0, max_iter=400, random_state=42)
        clf.fit(sc.fit_transform(X_tr), ds_tr_ns.y, sample_weight=np.where(ds_tr_ns.y >= 2, 1.5, 1.0))
        p_vf = clf.predict_proba(sc.transform(X_vf))[None]
        p_cv = clf.predict_proba(sc.transform(X_cv))[None]
        cfg_lr = calibrate_ensemble(p_vf, ds_vf_sw, vf_rows, p_cv, ds_cv_sw, cv_rows)
        p_tf = clf.predict_proba(sc.transform(X_tf))[None]
        p_ct = clf.predict_proba(sc.transform(X_ct))[None]
        lr_res = {
            "cfg": cfg_lr,
            "val_fam": evaluate_predictions(vf_rows, ds_vf_sw.y, decide_weighted_veto(p_vf, ds_vf_sw.trunc_hard, ds_vf_sw.exact_dup, **cfg_lr)),
            "test_fam": evaluate_predictions(tf_rows, ds_tf_sw.y, decide_weighted_veto(p_tf, ds_tf_sw.trunc_hard, ds_tf_sw.exact_dup, **cfg_lr)),
            "challenge_test": evaluate_predictions(ct_rows, ds_ct_sw.y, decide_weighted_veto(p_ct, ds_ct_sw.trunc_hard, ds_ct_sw.exact_dup, **cfg_lr)),
        }
        report["models"]["logreg_baseline"] = lr_res
        print("  val_fam  :", lr_res["val_fam"], flush=True)
        print("  test_fam :", lr_res["test_fam"], flush=True)
        print("  chal_test:", lr_res["challenge_test"], flush=True)

        print("\n=== Baseline 2: Structural + Directional HistGradientBoosting ===", flush=True)
        X_tr_gb = np.hstack([ds_tr_sw.S_sym, ds_tr_sw.S_dir])
        X_vf_gb = np.hstack([ds_vf_sw.S_sym, ds_vf_sw.S_dir])
        X_tf_gb = np.hstack([ds_tf_sw.S_sym, ds_tf_sw.S_dir])
        X_cv_gb = np.hstack([ds_cv_sw.S_sym, ds_cv_sw.S_dir])
        X_ct_gb = np.hstack([ds_ct_sw.S_sym, ds_ct_sw.S_dir])
        gb = HistGradientBoostingClassifier(max_iter=200, max_depth=5, learning_rate=0.06, l2_regularization=2.5, min_samples_leaf=30, random_state=42)
        gb.fit(X_tr_gb, ds_tr_sw.y, sample_weight=np.where(ds_tr_sw.y >= 2, 1.6, 1.0))
        p_vf_g = gb.predict_proba(X_vf_gb)[None]
        p_cv_g = gb.predict_proba(X_cv_gb)[None]
        cfg_gb = calibrate_ensemble(p_vf_g, ds_vf_sw, vf_rows, p_cv_g, ds_cv_sw, cv_rows)
        gb_res = {
            "cfg": cfg_gb,
            "val_fam": evaluate_predictions(vf_rows, ds_vf_sw.y, decide_weighted_veto(p_vf_g, ds_vf_sw.trunc_hard, ds_vf_sw.exact_dup, **cfg_gb)),
            "test_fam": evaluate_predictions(tf_rows, ds_tf_sw.y, decide_weighted_veto(gb.predict_proba(X_tf_gb)[None], ds_tf_sw.trunc_hard, ds_tf_sw.exact_dup, **cfg_gb)),
            "challenge_test": evaluate_predictions(ct_rows, ds_ct_sw.y, decide_weighted_veto(gb.predict_proba(X_ct_gb)[None], ds_ct_sw.trunc_hard, ds_ct_sw.exact_dup, **cfg_gb)),
        }
        report["models"]["struct_gbdt_baseline"] = gb_res
        print("  val_fam  :", gb_res["val_fam"], flush=True)
        print("  test_fam :", gb_res["test_fam"], flush=True)
        print("  chal_test:", gb_res["challenge_test"], flush=True)

    # Model 0: Provider-Agnostic StructDirMLP (~45 KB)
    print("\n=== Model 0: StructDirMLP (provider-agnostic, 75->128->64->4, seed=101) ===", flush=True)
    m_struct = StructDirMLP(h1=128, h2=64, seed=101)
    hist_s = m_struct.fit(ds_tr_sw, ds_vf_sw, epochs=28, batch_size=256, lr=3.0e-3, weight_decay=4.0e-4, seed=101)
    m_struct.quantize_in_place()
    lv_s = m_struct.predict_equivariant_logits(ds_vf_sw)
    m_struct.temperature = fit_temperature_4class(lv_s, ds_vf_sw.y, mask=vf_temp_mask)
    p_vf_s = _softmax(lv_s / m_struct.temperature)
    p_tf_s = m_struct.predict_proba(ds_tf_sw)
    p_cv_s = m_struct.predict_proba(ds_cv_sw)
    p_ct_s = m_struct.predict_proba(ds_ct_sw)
    cfg_s = calibrate_ensemble(p_vf_s[None], ds_vf_sw, vf_rows, p_cv_s[None], ds_cv_sw, cv_rows)
    s_res = {
        "temperature": m_struct.temperature,
        "cfg": cfg_s,
        "val_fam": evaluate_predictions(vf_rows, ds_vf_sw.y, decide_weighted_veto(p_vf_s[None], ds_vf_sw.trunc_hard, ds_vf_sw.exact_dup, **cfg_s)),
        "test_fam": evaluate_predictions(tf_rows, ds_tf_sw.y, decide_weighted_veto(p_tf_s[None], ds_tf_sw.trunc_hard, ds_tf_sw.exact_dup, **cfg_s)),
        "challenge_val": evaluate_predictions(cv_rows, ds_cv_sw.y, decide_weighted_veto(p_cv_s[None], ds_cv_sw.trunc_hard, ds_cv_sw.exact_dup, **cfg_s)),
        "challenge_test": evaluate_predictions(ct_rows, ds_ct_sw.y, decide_weighted_veto(p_ct_s[None], ds_ct_sw.trunc_hard, ds_ct_sw.exact_dup, **cfg_s)),
        "last_epoch": hist_s[-1],
    }
    report["models"]["struct_dir_mlp"] = s_res
    print("  [struct] val_fam  :", s_res["val_fam"], flush=True)
    print("  [struct] test_fam :", s_res["test_fam"], flush=True)
    print("  [struct] chal_test:", s_res["challenge_test"], flush=True)

    # Model 1: CompactSubwordDirNet (B=16384, D=48, enc=64, emb_drop=0.55, seed=42)
    print("\n=== Model 1: CompactSubwordDirNet (B=16384, D=48, enc=64, seed=42) ===", flush=True)
    m_sw = CompactDirNet(arch="subword", num_buckets=16384, emb_dim=48, enc_dim=64, pair_h1=128, pair_h2=64, seed=42)
    hist_sw = m_sw.fit(ds_tr_sw, ds_vf_sw, epochs=6, batch_size=256, lr=2.6e-3, weight_decay=4.0e-4, seed=42)
    m_sw.quantize_in_place()
    lv_sw = m_sw.predict_equivariant_logits(ds_vf_sw)
    m_sw.temperature = fit_temperature_4class(lv_sw, ds_vf_sw.y, mask=vf_temp_mask)
    p_vf_sw = _softmax(lv_sw / m_sw.temperature)
    p_tf_sw = m_sw.predict_proba(ds_tf_sw)
    p_cv_sw = m_sw.predict_proba(ds_cv_sw)
    p_ct_sw = m_sw.predict_proba(ds_ct_sw)
    cfg_sw = calibrate_ensemble(p_vf_sw[None], ds_vf_sw, vf_rows, p_cv_sw[None], ds_cv_sw, cv_rows)
    sw_res = {
        "temperature": m_sw.temperature,
        "cfg": cfg_sw,
        "val_fam": evaluate_predictions(vf_rows, ds_vf_sw.y, decide_weighted_veto(p_vf_sw[None], ds_vf_sw.trunc_hard, ds_vf_sw.exact_dup, **cfg_sw)),
        "test_fam": evaluate_predictions(tf_rows, ds_tf_sw.y, decide_weighted_veto(p_tf_sw[None], ds_tf_sw.trunc_hard, ds_tf_sw.exact_dup, **cfg_sw)),
        "challenge_val": evaluate_predictions(cv_rows, ds_cv_sw.y, decide_weighted_veto(p_cv_sw[None], ds_cv_sw.trunc_hard, ds_cv_sw.exact_dup, **cfg_sw)),
        "challenge_test": evaluate_predictions(ct_rows, ds_ct_sw.y, decide_weighted_veto(p_ct_sw[None], ds_ct_sw.trunc_hard, ds_ct_sw.exact_dup, **cfg_sw)),
        "last_epoch": hist_sw[-1],
    }
    report["models"]["compact_subword_s42"] = sw_res
    print("  [subw] val_fam  :", sw_res["val_fam"], flush=True)
    print("  [subw] test_fam :", sw_res["test_fam"], flush=True)
    print("  [subw] chal_test:", sw_res["challenge_test"], flush=True)

    # Model 2: CompactDualDirNet (B=12288x2, D=32, enc=64, bilin=24, emb_drop=0.55, seed=777)
    print("\n=== Model 2: CompactDualDirNet (B=12288x2, D=32, enc=64, bilin=24, seed=777) ===", flush=True)
    m_du = CompactDirNet(arch="dual", num_buckets=12288, emb_dim=32, enc_dim=64, bilin_dim=24, pair_h1=128, pair_h2=64, seed=777)
    hist_du = m_du.fit(ds_tr_du, ds_vf_du, epochs=6, batch_size=256, lr=2.7e-3, weight_decay=4.0e-4, seed=777)
    m_du.quantize_in_place()
    lv_du = m_du.predict_equivariant_logits(ds_vf_du)
    m_du.temperature = fit_temperature_4class(lv_du, ds_vf_du.y, mask=vf_temp_mask)
    p_vf_du = _softmax(lv_du / m_du.temperature)
    p_tf_du = m_du.predict_proba(ds_tf_du)
    p_cv_du = m_du.predict_proba(ds_cv_du)
    p_ct_du = m_du.predict_proba(ds_ct_du)
    cfg_du = calibrate_ensemble(p_vf_du[None], ds_vf_du, vf_rows, p_cv_du[None], ds_cv_du, cv_rows)
    du_res = {
        "temperature": m_du.temperature,
        "cfg": cfg_du,
        "val_fam": evaluate_predictions(vf_rows, ds_vf_du.y, decide_weighted_veto(p_vf_du[None], ds_vf_du.trunc_hard, ds_vf_du.exact_dup, **cfg_du)),
        "test_fam": evaluate_predictions(tf_rows, ds_tf_du.y, decide_weighted_veto(p_tf_du[None], ds_tf_du.trunc_hard, ds_tf_du.exact_dup, **cfg_du)),
        "challenge_val": evaluate_predictions(cv_rows, ds_cv_du.y, decide_weighted_veto(p_cv_du[None], ds_cv_du.trunc_hard, ds_cv_du.exact_dup, **cfg_du)),
        "challenge_test": evaluate_predictions(ct_rows, ds_ct_du.y, decide_weighted_veto(p_ct_du[None], ds_ct_du.trunc_hard, ds_ct_du.exact_dup, **cfg_du)),
        "last_epoch": hist_du[-1],
    }
    report["models"]["compact_dual_s777"] = du_res
    print("  [dual] val_fam  :", du_res["val_fam"], flush=True)
    print("  [dual] test_fam :", du_res["test_fam"], flush=True)
    print("  [dual] chal_test:", du_res["challenge_test"], flush=True)

    # Diverse 3-Model Weighted Safety-Veto Ensemble (StructDirMLP + CompactSubword + CompactDual)
    models = [m_struct, m_sw, m_du]
    vf_stack = np.stack([p_vf_s, p_vf_sw, p_vf_du], axis=0)
    tf_stack = np.stack([p_tf_s, p_tf_sw, p_tf_du], axis=0)
    cv_stack = np.stack([p_cv_s, p_cv_sw, p_cv_du], axis=0)
    ct_stack = np.stack([p_ct_s, p_ct_sw, p_ct_du], axis=0)

    cfg_ens = calibrate_ensemble(vf_stack, ds_vf_sw, vf_rows, cv_stack, ds_cv_sw, cv_rows)
    ens_res = {
        "cfg": cfg_ens,
        "val_fam": evaluate_predictions(vf_rows, ds_vf_sw.y, decide_weighted_veto(vf_stack, ds_vf_sw.trunc_hard, ds_vf_sw.exact_dup, **cfg_ens)),
        "test_fam": evaluate_predictions(tf_rows, ds_tf_sw.y, decide_weighted_veto(tf_stack, ds_tf_sw.trunc_hard, ds_tf_sw.exact_dup, **cfg_ens)),
        "challenge_val": evaluate_predictions(cv_rows, ds_cv_sw.y, decide_weighted_veto(cv_stack, ds_cv_sw.trunc_hard, ds_cv_sw.exact_dup, **cfg_ens)),
        "challenge_test": evaluate_predictions(ct_rows, ds_ct_sw.y, decide_weighted_veto(ct_stack, ds_ct_sw.trunc_hard, ds_ct_sw.exact_dup, **cfg_ens)),
    }
    report["models"]["ens3_hybrid_veto_int8"] = ens_res
    print("\n=== Ensemble: ens3_hybrid_veto_int8 ===", flush=True)
    print("  cfg     :", cfg_ens, flush=True)
    print("  val_fam :", ens_res["val_fam"], flush=True)
    print("  test_fam:", ens_res["test_fam"], flush=True)
    print("  chal_val:", ens_res["challenge_val"], flush=True)
    print("  chal_tst:", ens_res["challenge_test"], flush=True)

    bundle_path = frozen_dir / "supersession_dir_v3_int8.npz"
    nbytes = save_frozen_bundle(bundle_path, models, idf_map, cfg_ens)
    report["frozen_bundle"] = {
        "path": str(bundle_path.relative_to(root)),
        "bytes": nbytes,
        "mib": round(nbytes / (1024 * 1024), 3),
        "cfg": cfg_ens,
        "sha256": hashlib.sha256(bundle_path.read_bytes()).hexdigest(),
    }
    report["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    (exp_dir / "benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved frozen bundle ({nbytes:,} bytes, {nbytes/(1024*1024):.2f} MiB) in {report['elapsed_sec']}s", flush=True)
    return report


if __name__ == "__main__":
    main()
