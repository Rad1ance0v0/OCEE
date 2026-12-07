import sys; sys.dont_write_bytecode = True
"""Reproduce the paired evidence analysis."""

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_io as loader

CONDITIONS = ("P0", "P1", "P2", "P3")
PROBABILITIES = ("p_H", "p_IR", "p_OR")


def _cond_dict(arr_4: np.ndarray, mean_val: float) -> dict[str, float]:
    return {
        "P0": float(arr_4[0]),
        "P1": float(arr_4[1]),
        "P2": float(arr_4[2]),
        "P3": float(arr_4[3]),
        "Mean": float(mean_val),
    }


def _cond_ci_dict(draws_4: np.ndarray, draws_mean: np.ndarray) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for ci_idx, cond in enumerate(CONDITIONS):
        lo, hi = np.percentile(draws_4[:, ci_idx], [2.5, 97.5], method="linear")
        out[cond] = [float(lo), float(hi)]
    lo_m, hi_m = np.percentile(draws_mean, [2.5, 97.5], method="linear")
    out["Mean"] = [float(lo_m), float(hi_m)]
    return out


def compute_method_and_draws(
    matrices: np.ndarray,
    weights: np.ndarray,
    macro_f1_fn,
    label: str,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute point estimates, per-condition + Mean 95% CIs, and bootstrap draws.

    matrices: shape (n_seeds, 4, n_bearings, 3, 3)
    weights: shape (10000, n_bearings)
    """
    n_seeds, n_conds, n_bearings = matrices.shape[0], matrices.shape[1], matrices.shape[2]
    assert n_conds == 4
    per_seed_cond = macro_f1_fn(matrices.sum(2))
    per_seed = np.column_stack((per_seed_cond, per_seed_cond.mean(axis=1)))
    points = 100.0 * per_seed.mean(axis=0)
    pts_cond, pts_mean = points[:4], float(points[4])
    if n_seeds > 1:
        sd = 100.0 * per_seed.std(axis=0, ddof=1)
        sd_cond, sd_mean = sd[:4], float(sd[4])
        sample_sd = _cond_dict(sd_cond, sd_mean)
    else:
        sample_sd = None

    # Bootstrap per condition averaged across seeds: (W, 4)
    fractions = macro_f1_fn(np.einsum("wb,scbij->wscij", weights, matrices)).mean(axis=1)
    mean_fraction = fractions.mean(axis=1)
    ci95 = {k: [100.0 * v for v in limits]
            for k, limits in _cond_ci_dict(fractions, mean_fraction).items()}
    draws_cond, draws_mean = 100.0 * fractions, 100.0 * mean_fraction

    method_obj = {
        "label": label,
        "n_bearings": int(n_bearings),
        "n_seeds": int(n_seeds),
        "point_percent": _cond_dict(pts_cond, pts_mean),
        "sample_sd_percent": sample_sd,
        "ci95_percent": ci95,
        "display": (
            f"Mean {pts_mean:.2f}% [{ci95['Mean'][0]:.2f}, {ci95['Mean'][1]:.2f}] "
            f"(P0 {pts_cond[0]:.2f}, P1 {pts_cond[1]:.2f}, P2 {pts_cond[2]:.2f}, P3 {pts_cond[3]:.2f})"
        ),
    }
    return method_obj, draws_cond, draws_mean, pts_cond, pts_mean


def compute_paired(
    a_name: str,
    b_name: str,
    weights_desc: str,
    pts_a_cond: np.ndarray,
    pts_a_mean: float,
    draws_a_cond: np.ndarray,
    draws_a_mean: np.ndarray,
    pts_b_cond: np.ndarray,
    pts_b_mean: float,
    draws_b_cond: np.ndarray,
    draws_b_mean: np.ndarray,
) -> dict[str, Any]:
    diff_pts_cond = pts_a_cond - pts_b_cond
    diff_pts_mean = float(pts_a_mean - pts_b_mean)
    diff_draws_cond = draws_a_cond - draws_b_cond
    diff_draws_mean = draws_a_mean - draws_b_mean
    ci95 = _cond_ci_dict(diff_draws_cond, diff_draws_mean)
    p_le_0 = {
        cond: float(np.mean(diff_draws_cond[:, idx] <= 0.0))
        for idx, cond in enumerate(CONDITIONS)
    }
    p_le_0["Mean"] = float(np.mean(diff_draws_mean <= 0.0))
    return {
        "a": a_name,
        "b": b_name,
        "weights": weights_desc,
        "delta_pp": _cond_dict(diff_pts_cond, diff_pts_mean),
        "ci95_pp": ci95,
        "p_delta_le_0": p_le_0,
        "display": (
            f"{a_name} - {b_name}: Mean {diff_pts_mean:+.2f} pp "
            f"[{ci95['Mean'][0]:.2f}, {ci95['Mean'][1]:.2f}] (p<=0: {p_le_0['Mean']:.4f})"
        ),
    }




def run_e1_paired(rt) -> dict[str, Any]:
    t0 = time.perf_counter()
    evidence_rows = loader.read_csv_rows("artifacts/predictions/paderborn_evidence.csv")
    bearings = sorted({r["bearing"] for r in evidence_rows})
    rows_ocee = [r for r in evidence_rows if r["method"] == "OCE7_MINUS_R"]
    rows_h = [r for r in evidence_rows if r["method"] == "OCE7_2D"]

    m_ocee = rt.paderborn_confusions(rows_ocee, bearings)[None]  # (1, 4, 18, 3, 3)
    m_h = rt.paderborn_confusions(rows_h, bearings)[None]
    w_fixed = rt.cluster_weights("fixed")

    # Self-check against Table 1 displayed Mean CI
    check_ocee, _ = rt.method_summary(m_ocee, w_fixed)
    check_h, _ = rt.method_summary(m_h, w_fixed)
    ocee_ci_disp = [round(v, 2) for v in check_ocee["mean_ci95_percent"]]
    h_ci_disp = [round(v, 2) for v in check_h["mean_ci95_percent"]]
    if ocee_ci_disp != [73.73, 96.02] or h_ci_disp != [63.95, 90.63]:
        raise RuntimeError(f"E1 self-check CI mismatch: OCEE={ocee_ci_disp}, H={h_ci_disp}")

    ocee_obj, d_ocee_c, d_ocee_m, p_ocee_c, p_ocee_m = compute_method_and_draws(
        m_ocee, w_fixed, rt.macro_f1, "OCEE H+S+Q (Ours)"
    )
    h_obj, d_h_c, d_h_m, p_h_c, p_h_m = compute_method_and_draws(
        m_h, w_fixed, rt.macro_f1, "Harmonic core H"
    )
    paired_obj = compute_paired(
        "OCEE",
        "H",
        "reproduce_tables.cluster_weights('fixed')",
        p_ocee_c,
        p_ocee_m,
        d_ocee_c,
        d_ocee_m,
        p_h_c,
        p_h_m,
        d_h_c,
        d_h_m,
    )

    def _error_map(rows: list[dict[str, str]]) -> dict[tuple[str, str], dict[str, Any]]:
        errs = {}
        for r in rows:
            y = int(r["y"])
            pred = int(np.argmax([float(r[k]) for k in PROBABILITIES]))
            if pred != y:
                errs[(r["bearing"], r["condition"])] = {
                    "bearing": r["bearing"],
                    "condition": r["condition"],
                    "y": y,
                    "pred": pred,
                }
        return errs

    err_ocee = _error_map(rows_ocee)
    err_h = _error_map(rows_h)
    fixed_keys = sorted(set(err_h) - set(err_ocee))
    intro_keys = sorted(set(err_ocee) - set(err_h))

    e1_obj = {
        "status": "done",
        "ocee": ocee_obj,
        "harmonic_core": h_obj,
        "paired_ocee_minus_h": paired_obj,
        "errors": {
            "ocee": [err_ocee[k] for k in sorted(err_ocee)],
            "harmonic_core": [err_h[k] for k in sorted(err_h)],
            "fixed_by_ocee": [err_h[k] for k in fixed_keys],
            "introduced_by_ocee": [err_ocee[k] for k in intro_keys],
        },
        "self_check": {
            "ocee_table1_mean_ci95_display": ocee_ci_disp,
            "harmonic_core_table1_mean_ci95_display": h_ci_disp,
            "pass": True,
        },
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "inputs": loader.get_recorded_inputs(),
    }
    loader.write_json("analysis_E1_paired.json", e1_obj)
    return e1_obj


def main():
    loader.reset_recorded_inputs()
    result = run_e1_paired(loader.reproduce_tables)
    print(result["paired_ocee_minus_h"]["display"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
