import sys; sys.dont_write_bytecode = True
"""Reproduce the nested orders analysis."""

import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_io as loader
from paired_evidence import (
    compute_method_and_draws,
    compute_paired,
)

ORDER_ONLY_POOL: dict[str, tuple[int, ...]] = {
    "HARMONIC_CORE": (0, 1),
    "H_PLUS_S": (0, 1, 4),
    "H_PLUS_Q": (0, 1, 5, 6),
    "OCE5": (0, 1, 4, 5, 6),
}


def _rows_to_str_dicts(ent_preds: list[dict[str, Any]]) -> list[dict[str, str]]:
    out = []
    for r in ent_preds:
        out.append({
            "bearing": str(r["bearing"]),
            "condition": str(r["condition"]),
            "y": str(int(r["y"])),
            "p_H": repr(float(r["p_H"])),
            "p_IR": repr(float(r["p_IR"])),
            "p_OR": repr(float(r["p_OR"])),
        })
    return out


def compute_tie_diagnostics(
    pool: dict[str, tuple[int, ...]],
    selection: list[dict[str, Any]],
    inner_scores: list[dict[str, Any]],
) -> dict[str, Any]:
    """Audit per-fold score ties using exact protocol.select_candidate primary keys."""
    by_fold: dict[str, list[dict[str, Any]]] = {}
    for row in inner_scores:
        by_fold.setdefault(row["outer_held"], []).append(row)
    sel_by_fold = {r["outer_held"]: r["candidate"] for r in selection}

    folds_with_top_tie = 0
    folds_ocee_identical_to_h = 0
    per_fold = []

    def _primary_key(rec: dict[str, Any]) -> tuple[float, float, float]:
        return (
            -round(float(rec["macro_f1"]), 10),
            -round(float(rec["min_class_f1"]), 10),
            -round(float(rec["accuracy"]), 10),
        )

    for outer in sorted(by_fold):
        cand_rows = by_fold[outer]
        key_map = {r["candidate"]: _primary_key(r) for r in cand_rows}
        best_key = min(key_map.values())
        tied_top = sorted(c for c, k in key_map.items() if k == best_key)
        if len(tied_top) >= 2:
            folds_with_top_tie += 1
        ocee_eq_h = bool(
            "OCE5" in key_map
            and "HARMONIC_CORE" in key_map
            and key_map["OCE5"] == key_map["HARMONIC_CORE"]
        )
        if ocee_eq_h:
            folds_ocee_identical_to_h += 1
        ocee_vs_h = None
        if "OCE5" in key_map and "HARMONIC_CORE" in key_map:
            if key_map["OCE5"] == key_map["HARMONIC_CORE"]:
                ocee_vs_h = "identical"
            elif key_map["OCE5"] < key_map["HARMONIC_CORE"]:
                ocee_vs_h = "OCE5_higher"
            else:
                ocee_vs_h = "HARMONIC_CORE_higher"

        per_fold.append({
            "outer_held": outer,
            "chosen": sel_by_fold[outer],
            "n_top_tied": len(tied_top),
            "top_tied_candidates": tied_top,
            "ocee_identical_to_h": ocee_eq_h,
            "ocee_vs_h": ocee_vs_h,
            "candidate_macro_f1_percent": {
                r["candidate"]: float(100.0 * r["macro_f1"]) for r in cand_rows
            },
        })

    inner_mean_macro_f1 = {}
    for cand in pool:
        vals = [float(r["macro_f1"]) for r in inner_scores if r["candidate"] == cand]
        inner_mean_macro_f1[cand] = float(100.0 * np.mean(vals))

    return {
        "folds_with_top_tie": int(folds_with_top_tie),
        "folds_ocee_identical_to_h": int(folds_ocee_identical_to_h),
        "inner_mean_macro_f1": inner_mean_macro_f1,
        "per_fold": per_fold,
    }


def _run_pool(
    protocol,
    rt,
    feat_rows: list[dict[str, Any]],
    pool_name: str,
    pool: dict[str, tuple[int, ...]],
    bearings: list[str],
    w_fixed: np.ndarray,
    w_nested: np.ndarray,
    ref_draws: dict[str, tuple[np.ndarray, float, np.ndarray, np.ndarray]],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    saved = dict(protocol.CANDIDATES)
    try:
        protocol.CANDIDATES.clear()
        protocol.CANDIDATES.update(pool)
        _, ent_preds, selection, inner_scores, _ = protocol.run_lobo(feat_rows, "OCE5", nested=True)
    finally:
        protocol.CANDIDATES.clear()
        protocol.CANDIDATES.update(saved)

    mat = rt.paderborn_confusions(_rows_to_str_dicts(ent_preds), bearings)[None]
    label = (
        "Order-only nested selector {H, H+S, H+Q, OCEE}"
        if pool_name == "order_only_pool"
        else "Paper 5-candidate nested selector (refit control)"
    )
    res_obj, d_c, d_m, p_c, p_m = compute_method_and_draws(mat, w_fixed, rt.macro_f1, label)
    nested_sum, _ = rt.method_summary(mat, w_nested)
    ci_nested = [float(nested_sum["mean_ci95_percent"][0]), float(nested_sum["mean_ci95_percent"][1])]

    paired: dict[str, Any] = {}
    prefix = "E2" if pool_name == "order_only_pool" else "paper_nested_refit"
    for ref_key, ref_label in [("H", "H"), ("OCEE", "OCEE"), ("paper_nested", "paper_nested_saved")]:
        rp_c, rp_m, rd_c, rd_m = ref_draws[ref_key]
        paired[f"{prefix}_minus_{ref_key}"] = compute_paired(
            prefix,
            ref_label,
            "reproduce_tables.cluster_weights('fixed')",
            p_c,
            p_m,
            d_c,
            d_m,
            rp_c,
            rp_m,
            rd_c,
            rd_m,
        )

    counts = dict(Counter(r["candidate"] for r in selection))
    tie_diag = compute_tie_diagnostics(pool, selection, inner_scores)

    nested_obj = {
        "pool": {k: list(v) for k, v in pool.items()},
        "selection_counts": counts,
        "result": res_obj,
        "ci95_mean_nested_weights": ci_nested,
        "paired": paired,
        "tie_diagnostics": tie_diag,
    }

    sel_rows = [{"pool": pool_name, **r} for r in selection]
    inner_rows = [{"pool": pool_name, **r} for r in inner_scores]
    ent_rows = [{"pool": pool_name, **r} for r in ent_preds]
    return nested_obj, sel_rows, inner_rows, ent_rows


def main() -> int:
    t0 = time.perf_counter()
    loader.reset_recorded_inputs()
    _, protocol = (loader.features, loader.protocol)
    rt = loader.reproduce_tables

    feat_rows = protocol.validate_feature_rows(
        loader.read_csv_rows("artifacts/features/paderborn_features.csv")
    )
    ev_rows = loader.read_csv_rows("artifacts/predictions/paderborn_evidence.csv")
    nested_saved_rows = loader.read_csv_rows("artifacts/predictions/paderborn_nested.csv")

    bearings = sorted({r["bearing"] for r in ev_rows})
    w_fixed = rt.cluster_weights("fixed")
    w_nested = rt.cluster_weights("nested")

    ref_draws: dict[str, tuple[np.ndarray, float, np.ndarray, np.ndarray]] = {}
    for key, rows_subset in [
        ("H", [r for r in ev_rows if r["method"] == "OCE7_2D"]),
        ("OCEE", [r for r in ev_rows if r["method"] == "OCE7_MINUS_R"]),
        ("paper_nested", nested_saved_rows),
    ]:
        mat = rt.paderborn_confusions(rows_subset, bearings)[None]
        _, d_c, d_m, p_c, p_m = compute_method_and_draws(mat, w_fixed, rt.macro_f1, key)
        ref_draws[key] = (p_c, p_m, d_c, d_m)

    paper_pool = dict(protocol.CANDIDATES)
    order_obj, sel_o, inner_o, ent_o = _run_pool(
        protocol, rt, feat_rows, "order_only_pool", ORDER_ONLY_POOL, bearings, w_fixed, w_nested, ref_draws
    )
    paper_obj, sel_p, inner_p, ent_p = _run_pool(
        protocol, rt, feat_rows, "paper_pool_control", paper_pool, bearings, w_fixed, w_nested, ref_draws
    )

    # Sanity check: paper_pool_control must exactly reproduce Table 1 nested selector
    paper_mean = paper_obj["result"]["point_percent"]["Mean"]
    if abs(paper_mean - 78.03215303215304) > 1e-9 or paper_obj["selection_counts"] != {"MINUS_Q": 16, "HARMONIC_CORE": 2}:
        raise RuntimeError(
            f"E2 paper_pool_control mismatch: mean={paper_mean}, counts={paper_obj['selection_counts']}"
        )

    loader.write_csv("analysis_E2_selection.csv", sel_o + sel_p)
    loader.write_csv("analysis_E2_inner_scores.csv", inner_o + inner_p)
    loader.write_csv("analysis_E2_entity_predictions.csv", ent_o + ent_p)

    e2_obj = {
        "status": "done",
        "order_only_pool": order_obj,
        "paper_pool_control": paper_obj,
        "natural17_order_only_pool": None,
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "inputs": loader.get_recorded_inputs(),
    }
    loader.write_json("analysis_E2.json", e2_obj)

    print(f"[E2] DONE in {e2_obj['wall_seconds']:.2f}s")
    for name, obj in [("order_only_pool", order_obj), ("paper_pool_control", paper_obj)]:
        td = obj["tie_diagnostics"]
        print(
            f"     {name}: counts={obj['selection_counts']} | {obj['result']['display']} | "
            f"nested_CI={np.round(obj['ci95_mean_nested_weights'], 2).tolist()}"
        )
        print(
            f"       ties: top_tie={td['folds_with_top_tie']}/18, "
            f"ocee==h={td['folds_ocee_identical_to_h']}/18, "
            f"inner_mean_F1(%)={ {k: round(v, 2) for k, v in td['inner_mean_macro_f1'].items()} }"
        )
        for pk, pv in obj["paired"].items():
            print(f"       paired {pk}: {pv['display']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
