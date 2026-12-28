"""Rebuild the model and verify its arrays, decisions and split identifiers."""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "3"
os.environ["OPENBLAS_NUM_THREADS"] = "3"
os.environ["MKL_NUM_THREADS"] = "3"
os.environ["NUMEXPR_NUM_THREADS"] = "3"
os.environ["VECLIB_MAXIMUM_THREADS"] = "3"

import hashlib
import json
import platform
import resource
import tempfile
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy
import sklearn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import candidate
import data_gen
import train as train_mod

LABELS = ("a_replaces_b", "b_replaces_a", "keep_both", "unrelated")
LABEL_TO_ID = {l: i for i, l in enumerate(LABELS)}
SWAP_MAP = {
    "a_replaces_b": "b_replaces_a",
    "b_replaces_a": "a_replaces_b",
    "keep_both": "keep_both",
    "unrelated": "unrelated",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_tmp_offline_subprocess_tests() -> dict:
    """Run the inference checks outside the source tree without importing SciPy or scikit-learn."""
    code = f"""
import sys, time
sys.path.insert(0, {str(ROOT)!r})
t0 = time.perf_counter()
import candidate
t_imp = (time.perf_counter() - t0) * 1000.0

class BareMsg:
    __slots__ = ("subject", "preview", "received")
    def __init__(self, s, p, r):
        self.subject = s
        self.preview = p
        self.received = r

# Warm load
_ = candidate.predict({{"subject": "Order ORD-AA-10001 queued", "preview": "In packing queue.", "received": 0}},
                      {{"subject": "Order ORD-AA-10001 delivered", "preview": "Delivered today.", "received": 2}})
t_load = (time.perf_counter() - t0) * 1000.0

assert "scipy" not in sys.modules, "scipy must not be imported at inference!"
assert "sklearn" not in sys.modules, "sklearn must not be imported at inference!"

# 1. Empty guard
assert candidate.predict({{"subject": "", "preview": "", "received": 0}}, {{"subject": "Hi", "preview": "Test.", "received": 1}}) == "unrelated"

# 2. Exact duplicate guard
dup = {{"subject": "Flight LX401 gate B12", "preview": "Now boarding at gate B12. Ref X9K2LP.", "received": 0}}
assert candidate.predict(dup, {{"subject": dup["subject"], "preview": dup["preview"], "received": 4}}) == "keep_both"

# 3. Hard & soft truncation guards
a_ok = {{"subject": "ORD-KK-99100 queued", "preview": "Your teapot is in the packing queue.", "received": 0}}
b_ht = {{"subject": "ORD-KK-99100 delivered", "preview": "Your teapot has been delivered...", "received": 2}}
b_st = {{"subject": "ORD-KK-99100 delivered", "preview": "Your teapot has been delivered and please", "received": 2}}
assert candidate.predict(a_ok, b_ht) == "keep_both"
assert candidate.predict(b_ht, a_ok) == "keep_both"
assert candidate.predict(a_ok, b_st) == "keep_both"

# 4. Record in either message -> keep_both
r1 = BareMsg("Invoice INV-KK-44210 v1", "Draft version 1. Your PDF receipt for €44.50 is attached for your records.", 0)
r2 = BareMsg("Invoice INV-KK-44210 v2", "Revised draft version 2 updated total to €48.00.", 3)
assert candidate.predict(r1, r2) == "keep_both"
assert candidate.predict(r2, r1) == "keep_both"

# 5. Independent user action in either message -> keep_both
ac1 = BareMsg("Ticket K8M-2P4 logged", "We logged your case. Please upload your signed form before 18:00 UTC.", 0)
ac2 = BareMsg("Ticket K8M-2P4 updated", "Investigation in progress for your case.", 4)
assert candidate.predict(ac1, ac2) == "keep_both"
assert candidate.predict(ac2, ac1) == "keep_both"

# 6. Duplicate short ID across different repos -> unrelated (never replace!)
d1 = {{"subject": "[kestrel-net/router] PR #412 queued", "preview": "PR #412 on kestrel-net/router is queued.", "received": 0}}
d2 = {{"subject": "[topaz-ui/mobile] PR #412 merged", "preview": "PR #412 on topaz-ui/mobile has been merged.", "received": 3}}
assert candidate.predict(d1, d2) in ("unrelated", "keep_both")
assert candidate.predict(d2, d1) == candidate.predict(d1, d2)

# 7. Late-arriving newer message + equivariance + bare 3-field object
m_old = BareMsg("ORD-KK-88412 queued", "Your ceramic teapot order ORD-KK-88412 is in the packing queue.", 5)
m_new = BareMsg("ORD-KK-88412 delivered", "Your ceramic teapot order ORD-KK-88412 has been delivered. No action is needed from you.", 1)
p_new_old = candidate.predict(m_new, m_old)
p_old_new = candidate.predict(m_old, m_new)
assert p_new_old == "a_replaces_b", f"Expected a_replaces_b, got {{p_new_old}}"
assert p_old_new == "b_replaces_a", f"Expected b_replaces_a, got {{p_old_new}}"

# 8. Flipping received times produces identical decision
m_old2 = BareMsg(m_old.subject, m_old.preview, 0)
m_new2 = BareMsg(m_new.subject, m_new.preview, 9)
assert candidate.predict(m_new2, m_old2) == p_new_old

print(f"OK import_ms={{t_imp:.1f}} cold_load_ms={{t_load:.1f}}")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tempfile.gettempdir(),
        capture_output=True,
        text=True,
        check=True,
        env={
            **os.environ,
            "OMP_NUM_THREADS": "3",
            "OPENBLAS_NUM_THREADS": "3",
            "MKL_NUM_THREADS": "3",
            "NUMEXPR_NUM_THREADS": "3",
            "PYTHONHASHSEED": "0",
        },
    )
    out = proc.stdout.strip()
    return {"passed": True, "output": out}


def eval_split_with_invariants(name: str, rows: list[dict], check_received_flip: bool = True) -> dict:
    y_true = np.array([LABEL_TO_ID[r["label"]] for r in rows], dtype=np.int32)
    y_pred = np.empty(len(rows), dtype=np.int32)
    equiv_err = 0
    recv_drift = 0
    t0 = time.perf_counter()

    by_lang: dict[str, list[tuple[int, int, bool]]] = defaultdict(list)
    by_dom: dict[str, list[tuple[int, int, bool]]] = defaultdict(list)

    for i, r in enumerate(rows):
        a = {"subject": r["a"]["subject"], "preview": r["a"]["preview"], "received": r["a"]["received"]}
        b = {"subject": r["b"]["subject"], "preview": r["b"]["preview"], "received": r["b"]["received"]}
        p_ab = candidate.predict(a, b)
        p_ba = candidate.predict(b, a)
        if SWAP_MAP[p_ab] != p_ba:
            equiv_err += 1
        if check_received_flip and (i % 4 == 0):
            a_fl = {**a, "received": b["received"] + 3}
            b_fl = {**b, "received": max(0, a["received"] - 1)}
            if candidate.predict(a_fl, b_fl) != p_ab:
                recv_drift += 1
        yi = int(y_true[i])
        pi = LABEL_TO_ID[p_ab]
        y_pred[i] = pi
        is_exp = r["family"] not in data_gen.DIRECTIONLESS_FAMILIES
        by_lang[r["lang"]].append((yi, pi, is_exp))
        by_dom[r["domain"]].append((yi, pi, is_exp))

    elapsed = time.perf_counter() - t0
    metrics = train_mod.evaluate_predictions(rows, y_true, y_pred)

    def _slice_stats(buckets: dict[str, list[tuple[int, int, bool]]]) -> dict:
        out = {}
        for k, items in sorted(buckets.items()):
            exp_tot = sum(1 for y, _, ex in items if y <= 1 and ex)
            exp_tp = sum(1 for y, p, ex in items if y <= 1 and ex and p == y)
            unsafe = sum(1 for y, p, _ in items if p <= 1 and p != y)
            out[k] = {
                "n": len(items),
                "exp_tp": exp_tp,
                "exp_tot": exp_tot,
                "exp_recall": round(exp_tp / max(1, exp_tot), 4) if exp_tot else None,
                "unsafe_proposals": unsafe,
            }
        return out

    return {
        "split": name,
        "metrics": metrics,
        "equivariance_violations": equiv_err,
        "received_order_drift": recv_drift,
        "ms_per_pair": round(1000.0 * elapsed / max(1, 2 * len(rows)), 3),
        "by_lang": _slice_stats(by_lang),
        "by_domain": _slice_stats(by_dom),
        "y_pred": y_pred,
    }


def evaluate_sequences(seq_rows: list[dict]) -> dict:
    """Stack-safe incremental sequence evaluation matching next/CONTRACT.md expected_preserved."""
    exact_seq = 0
    lost_required = 0
    extra_obsolete = 0
    equiv_err = 0
    details = []

    for seq in seq_rows:
        arrivals = seq["arrivals"]
        active: list[int] = []
        for idx, msg in enumerate(arrivals):
            superseded_existing: set[int] = set()
            incoming_superseded = False
            for ex_idx in active:
                p_ei = candidate.predict(arrivals[ex_idx], msg)
                p_ie = candidate.predict(msg, arrivals[ex_idx])
                if SWAP_MAP[p_ei] != p_ie:
                    equiv_err += 1
                if p_ei == "b_replaces_a":
                    superseded_existing.add(ex_idx)
                elif p_ei == "a_replaces_b":
                    incoming_superseded = True
            active = [ex for ex in active if ex not in superseded_existing]
            if not incoming_superseded:
                active.append(idx)

        actual = sorted(active)
        expected = sorted(seq["expected_final_preserved"])
        ok = actual == expected
        if ok:
            exact_seq += 1
        lost = [x for x in expected if x not in actual]
        extra = [x for x in actual if x not in expected]
        lost_required += len(lost)
        extra_obsolete += len(extra)
        details.append({
            "family": seq["family"],
            "domain": seq["domain"],
            "lang": seq["lang"],
            "expected": expected,
            "actual": actual,
            "exact": ok,
            "lost_required": lost,
            "extra_obsolete": extra,
        })

    return {
        "n_sequences": len(seq_rows),
        "exact_preserved_sequences": exact_seq,
        "lost_required_messages": lost_required,
        "extra_obsolete_messages": extra_obsolete,
        "equivariance_violations": equiv_err,
        "details": details,
    }


def run_leakage_audit(data_dir: Path) -> dict:
    splits = {
        "train": load_jsonl(data_dir / "train.jsonl"),
        "val_fam": load_jsonl(data_dir / "val_fam.jsonl"),
        "test_fam": load_jsonl(data_dir / "test_fam.jsonl"),
        "challenge_val": load_jsonl(data_dir / "challenge_val.jsonl"),
        "challenge_test": load_jsonl(data_dir / "challenge_test.jsonl"),
    }
    seq_rows = load_jsonl(data_dir / "seq_test.jsonl")

    fam_sets = {k: {r["family"] for r in v} for k, v in splits.items()}
    fam_sets["seq_test"] = {s["family"] for s in seq_rows}

    names = list(fam_sets.keys())
    fam_overlaps = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            ov = fam_sets[names[i]] & fam_sets[names[j]]
            if ov:
                fam_overlaps.append((names[i], names[j], sorted(ov)))

    sent_leaks = 0
    for rows in splits.values():
        for r in rows:
            if "sent" in r["a"] or "sent" in r["b"]:
                sent_leaks += 1
    for s in seq_rows:
        for m in s["arrivals"]:
            if "sent" in m:
                sent_leaks += 1

    tr_keys = {(r["a"]["subject"], r["a"]["preview"], r["b"]["subject"], r["b"]["preview"]) for r in splits["train"]}
    tr_keys |= {(r["b"]["subject"], r["b"]["preview"], r["a"]["subject"], r["a"]["preview"]) for r in splits["train"]}
    text_overlaps = 0
    for k in ("val_fam", "test_fam", "challenge_val", "challenge_test"):
        for r in splits[k]:
            if (r["a"]["subject"], r["a"]["preview"], r["b"]["subject"], r["b"]["preview"]) in tr_keys:
                text_overlaps += 1

    world_overlap = []
    for field in ("providers", "repos", "workspaces", "venues"):
        sets = {wk: set(data_gen.WORLDS[wk][field]) for wk in ("A", "B", "C")}
        if (sets["A"] & sets["B"]) or (sets["A"] & sets["C"]) or (sets["B"] & sets["C"]):
            world_overlap.append(field)

    assert not fam_overlaps, f"Family overlaps found: {fam_overlaps}"
    assert sent_leaks == 0, f"sent leaks found: {sent_leaks}"
    assert text_overlaps == 0, f"Exact text pair overlaps found: {text_overlaps}"
    assert not world_overlap, f"World entity overlaps found: {world_overlap}"

    return {
        "family_overlaps": 0,
        "sent_field_leaks": 0,
        "exact_text_pair_overlaps": 0,
        "synthetic_world_entity_overlaps": 0,
        "n_families_per_split": {k: len(v) for k, v in fam_sets.items()},
    }


def run_exact_replay_and_parity(frozen_preds: dict[str, np.ndarray]) -> dict:
    """Train again in an empty directory to verify decision parity."""
    with tempfile.TemporaryDirectory() as tmp:
        replay_dir = Path(tmp)
        t0 = time.perf_counter()
        train_mod.main(out_root=replay_dir, run_baselines=False)
        replay_sec = round(time.perf_counter() - t0, 1)

        data_files = ["train.jsonl", "val_fam.jsonl", "test_fam.jsonl", "challenge_val.jsonl", "challenge_test.jsonl", "seq_test.jsonl"]
        data_match = {}
        for fn in data_files:
            h1 = sha256_file(ROOT / "data" / fn)
            h2 = sha256_file(replay_dir / "data" / fn)
            data_match[fn] = (h1 == h2)

        orig_npz_path = ROOT / "frozen" / "supersession_dir_v3_int8.npz"
        rep_npz_path = replay_dir / "frozen" / "supersession_dir_v3_int8.npz"
        orig_npz = np.load(orig_npz_path, allow_pickle=False)
        rep_npz = np.load(rep_npz_path, allow_pickle=False)

        orig_keys = sorted(orig_npz.files)
        rep_keys = sorted(rep_npz.files)
        assert orig_keys == rep_keys, "Array keys differ between frozen and replay!"

        exact_arrays = 0
        diff_arrays = []
        for k in orig_keys:
            if np.array_equal(orig_npz[k], rep_npz[k]):
                exact_arrays += 1
            else:
                diff_arrays.append(k)

        thresholds_identical = bool(np.array_equal(orig_npz["thresholds"], rep_npz["thresholds"]))
        weights_identical = bool(np.array_equal(orig_npz["model_weights"], rep_npz["model_weights"]))

        # Full decision parity between frozen bundle and replayed bundle across all eval splits
        decision_mismatches = 0
        decision_checked = 0
        for split_name in ("val_fam", "test_fam", "challenge_val", "challenge_test"):
            rows = load_jsonl(ROOT / "data" / f"{split_name}.jsonl")
            fp = frozen_preds[split_name]
            for i, r in enumerate(rows):
                pr = candidate.predict(r["a"], r["b"], bundle_path=rep_npz_path)
                decision_checked += 1
                if LABEL_TO_ID[pr] != int(fp[i]):
                    decision_mismatches += 1

        # Also check candidate.py vs train.py benchmark.json metrics parity on test_fam & challenge_test
        bench = json.loads((ROOT / "experiments" / "benchmark.json").read_text(encoding="utf-8"))
        ens_bench_tf = bench["models"]["ens3_hybrid_veto_int8"]["test_fam"]
        ens_bench_ct = bench["models"]["ens3_hybrid_veto_int8"]["challenge_test"]
        tf_rows = load_jsonl(ROOT / "data" / "test_fam.jsonl")
        ct_rows = load_jsonl(ROOT / "data" / "challenge_test.jsonl")
        cand_tf = train_mod.evaluate_predictions(tf_rows, np.array([LABEL_TO_ID[r["label"]] for r in tf_rows]), frozen_preds["test_fam"])
        cand_ct = train_mod.evaluate_predictions(ct_rows, np.array([LABEL_TO_ID[r["label"]] for r in ct_rows]), frozen_preds["challenge_test"])
        train_vs_cand_parity = (cand_tf == ens_bench_tf) and (cand_ct == ens_bench_ct)

        return {
            "replay_elapsed_sec": replay_sec,
            "all_data_files_identical": all(data_match.values()),
            "data_file_match": data_match,
            "exact_arrays": exact_arrays,
            "total_arrays": len(orig_keys),
            "diff_arrays": diff_arrays,
            "thresholds_identical": thresholds_identical,
            "weights_identical": weights_identical,
            "decision_checked": decision_checked,
            "decision_mismatches": decision_mismatches,
            "train_vs_candidate_parity": train_vs_cand_parity,
        }


def main() -> None:
    print("1. Running offline inference checks in a separate process...", flush=True)
    tmp_check = run_tmp_offline_subprocess_tests()
    print("  ", tmp_check, flush=True)

    print("2. Running automated leakage audit...", flush=True)
    leakage = run_leakage_audit(ROOT / "data")
    print("  ", leakage, flush=True)

    print("3. Evaluating frozen candidate.py across all splits (with equivariance & late-mail checks)...", flush=True)
    eval_results = {}
    frozen_preds = {}
    for split_name in ("val_fam", "test_fam", "challenge_val", "challenge_test"):
        rows = load_jsonl(ROOT / "data" / f"{split_name}.jsonl")
        res = eval_split_with_invariants(split_name, rows)
        frozen_preds[split_name] = res.pop("y_pred")
        eval_results[split_name] = res
        print(f"  [{split_name}] metrics={res['metrics']} equiv_err={res['equivariance_violations']} recv_drift={res['received_order_drift']} ms/pair={res['ms_per_pair']}", flush=True)

    print("4. Evaluating stack-safe multi-email sequences (seq_test.jsonl)...", flush=True)
    seq_res = evaluate_sequences(load_jsonl(ROOT / "data" / "seq_test.jsonl"))
    print(f"  [seq_test] exact={seq_res['exact_preserved_sequences']}/{seq_res['n_sequences']} lost_required={seq_res['lost_required_messages']} extra_obsolete={seq_res['extra_obsolete_messages']} equiv_err={seq_res['equivariance_violations']}", flush=True)

    print("5. Running clean end-to-end replay & decision parity audit...", flush=True)
    replay_res = run_exact_replay_and_parity(frozen_preds)
    print("  ", json.dumps(replay_res, indent=2), flush=True)

    assert replay_res["all_data_files_identical"], "Replay data mismatch!"
    assert replay_res["exact_arrays"] == replay_res["total_arrays"], f"Replay array mismatch: {replay_res['diff_arrays']}"
    assert replay_res["thresholds_identical"] and replay_res["weights_identical"], "Threshold/weight mismatch!"
    assert replay_res["decision_mismatches"] == 0, f"Replay decision mismatch: {replay_res['decision_mismatches']}"
    assert replay_res["train_vs_candidate_parity"], "train.py vs candidate.py decision parity mismatch!"
    for sp, r in eval_results.items():
        assert r["equivariance_violations"] == 0, f"Equivariance violation on {sp}"
        assert r["received_order_drift"] == 0, f"Received-order drift on {sp}"
    assert seq_res["equivariance_violations"] == 0 and seq_res["lost_required_messages"] == 0

    bundle_path = ROOT / "frozen" / "supersession_dir_v3_int8.npz"
    bundle_bytes = bundle_path.stat().st_size
    assert bundle_bytes <= 25 * 1024 * 1024, f"Bundle exceeds 25 MiB: {bundle_bytes}"

    rss_mib = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    bench = json.loads((ROOT / "experiments" / "benchmark.json").read_text(encoding="utf-8"))

    rel_files = [
        "commerce.py",
        "travel.py",
        "work.py",
        "candidate.py",
        "features.py",
        "models.py",
        "data_gen.py",
        "train.py",
        "verify_and_manifest.py",
        "frozen/supersession_dir_v3_int8.npz",
        "experiments/benchmark.json",
        "data/train.jsonl",
        "data/val_fam.jsonl",
        "data/test_fam.jsonl",
        "data/challenge_val.jsonl",
        "data/challenge_test.jsonl",
        "data/seq_test.jsonl",
    ]
    sha256_map = {rel: sha256_file(ROOT / rel) for rel in rel_files}

    manifest = {
        "schema_version": "otus_supersession_learned_v3",
        "api": {
            "module": "candidate.py",
            "function": "predict(a, b) -> str",
            "allowed_inputs": ["subject", "preview", "received"],
            "returns": list(LABELS),
            "sent_time_used": False,
            "received_time_used_for_direction": False,
            "inference_dependencies": ["python3.12", "numpy"],
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "platform": platform.platform(),
            "env_vars": {
                "OMP_NUM_THREADS": "3",
                "OPENBLAS_NUM_THREADS": "3",
                "MKL_NUM_THREADS": "3",
                "NUMEXPR_NUM_THREADS": "3",
                "VECLIB_MAXIMUM_THREADS": "3",
                "PYTHONHASHSEED": "0",
            },
        },
        "resources": {
            "bundle_bytes": bundle_bytes,
            "bundle_mib": round(bundle_bytes / (1024 * 1024), 3),
            "limit_mib": 25.0,
            "train_elapsed_sec": bench["elapsed_sec"],
            "verify_peak_rss_mib": rss_mib,
            "inference_ms_per_pair_test_fam": eval_results["test_fam"]["ms_per_pair"],
        },
        "data_counts": bench["data_info"]["counts"],
        "leakage_audit": leakage,
        "offline_subprocess_check": tmp_check,
        "evaluation": eval_results,
        "sequence_stack_safe_eval": seq_res,
        "replay_and_parity": replay_res,
        "sha256": sha256_map,
    }

    manifest_path = ROOT / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nALL CHECKS PASSED. Wrote frozen manifest to {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
