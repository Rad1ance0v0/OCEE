import sys; sys.dont_write_bytecode = True
"""Reproduce the natural faults analysis."""

import argparse
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_io as loader
from paired_evidence import (
    CONDITIONS,
    PROBABILITIES,
    compute_method_and_draws,
    compute_paired,
)
from nested_orders import ORDER_ONLY_POOL, compute_tie_diagnostics

EXPECTED_CACHE_MEMBER = "artifacts/features/natural17.csv"
EXPECTED_CACHE_SHA256 = "9874c0f45a64e396070a83d5ad8e3f38d84147d988a3a6dd5e182021c09c331d"

NATURAL17_HEALTHY = ("K001", "K002", "K003", "K004", "K005", "K006")
NATURAL17_INNER = ("KI04", "KI14", "KI16", "KI17", "KI18", "KI21")
NATURAL17_OUTER = ("KA04", "KA15", "KA16", "KA22", "KA30")
NATURAL17_LABELS: dict[str, int] = {
    **{b: 0 for b in NATURAL17_HEALTHY},
    **{b: 1 for b in NATURAL17_INNER},
    **{b: 2 for b in NATURAL17_OUTER},
}
NATURAL17_CLASS_COUNTS = [6, 6, 5]

COL_MAP = {
    "H_IR": "ir_harmonic_db_med",
    "H_OR": "or_harmonic_db_med",
    "R_IR": "ir_periodicity_med",
    "R_OR": "or_periodicity_med",
    "S_IR": "ir_sideband_db_med",
    "Q_IR": "ir_harmonic_db_iqr",
    "Q_OR": "or_harmonic_db_iqr",
}

REPS_REPRESENTATIONS = {
    "HARMONIC_CORE": (0, 1),
    "OCE5": (0, 1, 4, 5, 6),
    "PLUS_PERIODICITY": (0, 1, 2, 3, 4, 5, 6),
}


def confusions_generic(
    rows: list[dict[str, Any]],
    bearings: list[str],
    expected_counts: list[int],
) -> np.ndarray:
    """Generic bearing-condition confusion tensor (4, n_bearings, 3, 3)."""
    n_b = len(bearings)
    if n_b != len(set(bearings)):
        raise ValueError("Duplicate bearing names")
    expected = {(c, b) for c in CONDITIONS for b in bearings}
    indexed = {(str(r["condition"]), str(r["bearing"])): r for r in rows}
    if len(indexed) != len(rows) or set(indexed) != expected:
        raise ValueError(f"Expected {len(expected)} bearing-condition rows, got {len(rows)}")
    values = np.zeros((4, n_b, 3, 3), dtype=np.float64)
    labels = []
    for bi, bearing in enumerate(bearings):
        label_set = {int(indexed[(c, bearing)]["y"]) for c in CONDITIONS}
        if len(label_set) != 1:
            raise ValueError(f"Inconsistent label across conditions for {bearing}")
        y_b = next(iter(label_set))
        labels.append(y_b)
        for ci, cond in enumerate(CONDITIONS):
            row = indexed[(cond, bearing)]
            probs = np.asarray([float(row[k]) for k in PROBABILITIES], dtype=np.float64)
            if (not np.all(np.isfinite(probs))) or np.any(probs < 0) or not np.isclose(probs.sum(), 1.0, atol=1e-6):
                raise ValueError(f"Invalid probabilities at {(bearing, cond)}: {probs}")
            pred = int(np.argmax(probs))
            values[ci, bi, y_b, pred] = 1.0
    actual_counts = np.bincount(labels, minlength=3).tolist()
    if actual_counts != expected_counts:
        raise ValueError(f"Class count mismatch: got {actual_counts}, expected {expected_counts}")
    return values


def load_natural17_cache_rows(feature_names: tuple[str, ...]) -> list[dict[str, Any]]:
    actual_sha = loader.sha256_file(loader.ROOT / EXPECTED_CACHE_MEMBER)
    if actual_sha != EXPECTED_CACHE_SHA256:
        raise RuntimeError(f"Natural17 cache sha256 mismatch: {actual_sha} != {EXPECTED_CACHE_SHA256}")
    raw_rows = loader.read_csv_rows(EXPECTED_CACHE_MEMBER)
    true_rows = [r for r in raw_rows if r["mode"] == "true_order"]
    if len(true_rows) != 1360:
        raise RuntimeError(f"Expected 1360 true_order rows, got {len(true_rows)}")

    converted = []
    for r in true_rows:
        bearing = r["bearing"]
        if bearing not in NATURAL17_LABELS:
            raise ValueError(f"Unexpected bearing in Natural17 cache: {bearing}")
        rep = int(r["repetition"])
        if rep == 2:
            continue
        item: dict[str, Any] = {
            "bearing": bearing,
            "condition": r["condition"],
            "rep": rep,
            "y": NATURAL17_LABELS[bearing],
        }
        for fn in feature_names:
            val = float(r[COL_MAP[fn]])
            if not np.isfinite(val):
                raise ValueError(f"Non-finite feature {fn} for {(bearing, r['condition'], rep)}")
            item[fn] = val
        converted.append(item)

    expected_n = 17 * 4 * 19
    if len(converted) != expected_n:
        raise RuntimeError(f"Expected {expected_n} Natural17 rows after excluding rep 2, got {len(converted)}")
    counts = np.bincount(list(NATURAL17_LABELS.values()), minlength=3).tolist()
    if counts != NATURAL17_CLASS_COUNTS:
        raise RuntimeError(f"Unexpected Natural17 class counts: {counts}")
    return sorted(converted, key=lambda d: (d["bearing"], d["condition"], d["rep"]))


def run_natural17_lobo(
    rows: list[dict[str, Any]],
    protocol,
    feature_names: tuple[str, ...],
    indices: tuple[int, ...],
) -> list[dict[str, Any]]:
    x = np.array([[r[n] for n in feature_names] for r in rows], dtype=float)
    y = np.array([r["y"] for r in rows], dtype=int)
    bearing = np.array([r["bearing"] for r in rows])
    condition = np.array([r["condition"] for r in rows])
    rep = np.array([r["rep"] for r in rows], dtype=int)

    ent_preds = []
    for outer in sorted(NATURAL17_LABELS):
        src_train = (condition == "P0") & (bearing != outer) & np.isin(rep, protocol.TRAIN_REPS)
        if int(src_train.sum()) != 192:
            raise RuntimeError(f"Natural17 fold {outer}: expected 192 source train rows, got {int(src_train.sum())}")
        scaler, model = protocol.fit_lr(x[src_train][:, indices], y[src_train])
        for cond in CONDITIONS:
            mask = (bearing == outer) & (condition == cond)
            if int(mask.sum()) != 19:
                raise RuntimeError(f"Natural17 fold {outer} {cond}: expected 19 target rows, got {int(mask.sum())}")
            probs = model.predict_proba(scaler.transform(x[mask][:, indices]))
            p = probs.mean(axis=0)
            ent_preds.append({
                "bearing": outer,
                "condition": cond,
                "y": NATURAL17_LABELS[outer],
                "p_H": float(p[0]),
                "p_IR": float(p[1]),
                "p_OR": float(p[2]),
            })
    return ent_preds


def run_natural17_nested_order_only(
    rows: list[dict[str, Any]],
    protocol,
    feature_names: tuple[str, ...],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    x = np.array([[r[n] for n in feature_names] for r in rows], dtype=float)
    y = np.array([r["y"] for r in rows], dtype=int)
    bearing = np.array([r["bearing"] for r in rows])
    condition = np.array([r["condition"] for r in rows])
    rep = np.array([r["rep"] for r in rows], dtype=int)

    saved = dict(protocol.CANDIDATES)
    ent_preds, selection, inner_scores = [], [], []
    try:
        protocol.CANDIDATES.clear()
        protocol.CANDIDATES.update(ORDER_ONLY_POOL)
        bearings_sorted = sorted(NATURAL17_LABELS)
        for outer in bearings_sorted:
            sources = [b for b in bearings_sorted if b != outer]
            src_train = (condition == "P0") & (bearing != outer) & np.isin(rep, protocol.TRAIN_REPS)
            if int(src_train.sum()) != 192:
                raise RuntimeError(f"Natural17 nested outer {outer}: expected 192 train rows")
            cand_scores = []
            for cand, idx in ORDER_ONLY_POOL.items():
                inner_probs, inner_y = [], []
                for inner in sources:
                    fit_mask = src_train & (bearing != inner)
                    val_mask = (bearing == inner) & (condition == "P0") & np.isin(rep, protocol.VAL_REPS)
                    if int(fit_mask.sum()) != 180 or int(val_mask.sum()) != 4:
                        raise RuntimeError(
                            f"Natural17 inner split mismatch: fit={int(fit_mask.sum())}, val={int(val_mask.sum())}"
                        )
                    sc, mdl = protocol.fit_lr(x[fit_mask][:, idx], y[fit_mask])
                    inner_probs.append(mdl.predict_proba(sc.transform(x[val_mask][:, idx])).mean(axis=0))
                    inner_y.append(NATURAL17_LABELS[inner])
                score = {"outer_held": outer, "candidate": cand, **protocol.metrics(inner_y, inner_probs)}
                cand_scores.append(score)
                inner_scores.append(score)
            chosen = protocol.select_candidate(cand_scores)
            selection.append({"outer_held": outer, "candidate": chosen})
            idx = ORDER_ONLY_POOL[chosen]
            sc, mdl = protocol.fit_lr(x[src_train][:, idx], y[src_train])
            for cond in CONDITIONS:
                mask = (bearing == outer) & (condition == cond)
                probs = mdl.predict_proba(sc.transform(x[mask][:, idx]))
                p = probs.mean(axis=0)
                ent_preds.append({
                    "bearing": outer,
                    "condition": cond,
                    "y": NATURAL17_LABELS[outer],
                    "p_H": float(p[0]),
                    "p_IR": float(p[1]),
                    "p_OR": float(p[2]),
                })
    finally:
        protocol.CANDIDATES.clear()
        protocol.CANDIDATES.update(saved)

    return ent_preds, selection, inner_scores


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.parse_args()

    t0 = time.perf_counter()
    loader.reset_recorded_inputs()
    features, protocol = (loader.features, loader.protocol)
    rt = loader.reproduce_tables

    rows = load_natural17_cache_rows(features.FEATURE_NAMES)
    bearings = sorted(NATURAL17_LABELS)
    w17 = np.random.Generator(np.random.PCG64(20260922)).multinomial(17, [1.0 / 17.0] * 17, size=10000)
    w17_desc = "PCG64(20260922).multinomial(17,[1/17]*17,10000)"

    all_ent_csv: list[dict[str, Any]] = []
    eval_pack: dict[str, tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, float]] = {}

    for rep_key, label in [
        ("HARMONIC_CORE", "Harmonic core H (Natural17 cache)"),
        ("OCE5", "OCEE H+S+Q (Natural17 cache)"),
        ("PLUS_PERIODICITY", "H+S+Q+R (Natural17 cache)"),
    ]:
        ent_preds = run_natural17_lobo(rows, protocol, features.FEATURE_NAMES, REPS_REPRESENTATIONS[rep_key])
        for r in ent_preds:
            all_ent_csv.append({"variant": "E4a_cache", "representation": rep_key, **r})
        mat = confusions_generic(ent_preds, bearings, NATURAL17_CLASS_COUNTS)[None]
        eval_pack[rep_key] = compute_method_and_draws(mat, w17, rt.macro_f1, label)

    h_obj, d_h_c, d_h_m, p_h_c, p_h_m = eval_pack["HARMONIC_CORE"]
    ocee_obj, d_o_c, d_o_m, p_o_c, p_o_m = eval_pack["OCE5"]
    hsqr_obj, d_r_c, d_r_m, p_r_c, p_r_m = eval_pack["PLUS_PERIODICITY"]

    paired_e4a = {
        "OCEE_minus_H": compute_paired("OCEE", "H", w17_desc, p_o_c, p_o_m, d_o_c, d_o_m, p_h_c, p_h_m, d_h_c, d_h_m),
        "HSQR_minus_OCEE": compute_paired("H+S+Q+R", "OCEE", w17_desc, p_r_c, p_r_m, d_r_c, d_r_m, p_o_c, p_o_m, d_o_c, d_o_m),
        "HSQR_minus_H": compute_paired("H+S+Q+R", "H", w17_desc, p_r_c, p_r_m, d_r_c, d_r_m, p_h_c, p_h_m, d_h_c, d_h_m),
    }

    # Natural17 order-only nested source-P0 selection
    n17_ent, n17_sel, n17_inner = run_natural17_nested_order_only(rows, protocol, features.FEATURE_NAMES)
    for r in n17_ent:
        all_ent_csv.append({"variant": "E4a_cache_nested_order_only", "representation": "NESTED_ORDER_ONLY", **r})
    n17_mat = confusions_generic(n17_ent, bearings, NATURAL17_CLASS_COUNTS)[None]
    n17_res_obj, d_n_c, d_n_m, p_n_c, p_n_m = compute_method_and_draws(
        n17_mat, w17, rt.macro_f1, "Natural17 order-only nested selector {H, H+S, H+Q, OCEE}"
    )
    n17_nested_obj = {
        "pool": {k: list(v) for k, v in ORDER_ONLY_POOL.items()},
        "selection_counts": dict(Counter(r["candidate"] for r in n17_sel)),
        "result": n17_res_obj,
        "ci95_mean_nested_weights": None,
        "paired": {
            "N17_nested_minus_H": compute_paired("N17_nested", "H", w17_desc, p_n_c, p_n_m, d_n_c, d_n_m, p_h_c, p_h_m, d_h_c, d_h_m),
            "N17_nested_minus_OCEE": compute_paired("N17_nested", "OCEE", w17_desc, p_n_c, p_n_m, d_n_c, d_n_m, p_o_c, p_o_m, d_o_c, d_o_m),
        },
        "tie_diagnostics": compute_tie_diagnostics(ORDER_ONLY_POOL, n17_sel, n17_inner),
    }

    loader.write_csv("analysis_E4_entity_predictions.csv", all_ent_csv)
    loader.write_csv("analysis_E4_natural17_nested_selection.csv", n17_sel)
    loader.write_csv("analysis_E4_natural17_nested_inner_scores.csv", n17_inner)

    e4_payload = {
        "status": "done",
        "cohort": {
            "healthy": list(NATURAL17_HEALTHY),
            "inner_race": list(NATURAL17_INNER),
            "outer_race": list(NATURAL17_OUTER),
            "shared_with_artificial18": list(NATURAL17_HEALTHY),
        },
        "E4a_cache": {
            "support": "full recording (Sec. 3.4 extraction), not 3.072-s central segment",
            "n_bearings": 17,
            "class_counts": list(NATURAL17_CLASS_COUNTS),
            "harmonic_core": h_obj,
            "ocee": ocee_obj,
            "h_s_q_r": hsqr_obj,
            "paired": paired_e4a,
            "exploratory": False,
        },
        "natural17_order_only_pool": n17_nested_obj,
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "inputs": loader.get_recorded_inputs(),
    }
    loader.write_json("analysis_E4.json", e4_payload)

    print(f"[E4a] DONE in {e4_payload['wall_seconds']:.2f}s (Natural17 cache, full-recording support)")
    for nm, obj in [("H", h_obj), ("OCEE", ocee_obj), ("H+S+Q+R", hsqr_obj)]:
        print(f"      {nm:7s}: {obj['display']}")
    for pk, pv in paired_e4a.items():
        print(f"      paired {pk}: {pv['display']}")
        for c in ("P0", "P1", "P2", "P3", "Mean"):
            if pk == "OCEE_minus_H":
                print(
                    f"        {c:4s}: d={pv['delta_pp'][c]:+6.2f} "
                    f"CI=[{pv['ci95_pp'][c][0]:6.2f}, {pv['ci95_pp'][c][1]:6.2f}] p<=0={pv['p_delta_le_0'][c]:.4f}"
                )
    td = n17_nested_obj["tie_diagnostics"]
    print(
        f"[E4a-nested] counts={n17_nested_obj['selection_counts']} | {n17_res_obj['display']} | "
        f"top_tie={td['folds_with_top_tie']}/17, ocee==h={td['folds_ocee_identical_to_h']}/17"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
