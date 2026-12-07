import sys; sys.dont_write_bytecode = True
"""Reproduce the carrier grid analysis."""

from run_ocee import inventory_paderborn
import argparse
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_io as loader
from paired_evidence import (
    compute_method_and_draws,
    compute_paired,
)

# Pre-registered carrier band grid
BAND_GRID: dict[str, list[list[float]]] = {
    "B0": [[500.0, 3000.0], [3000.0, 6000.0], [6000.0, 10000.0]],
    "B1": [[400.0, 2400.0], [2400.0, 4800.0], [4800.0, 8000.0]],
    "B2": [[600.0, 3600.0], [3600.0, 7200.0], [7200.0, 12000.0]],
    "B3": [[500.0, 3667.0], [3667.0, 6833.0], [6833.0, 10000.0]],
    "B4": [[500.0, 1357.0], [1357.0, 3684.0], [3684.0, 10000.0]],
    "B5": [[500.0, 3000.0], [3000.0, 5500.0]],
    "B6": [[500.0, 2500.0], [2500.0, 5000.0], [5000.0, 7500.0], [7500.0, 10000.0]],
}
CUTOFFS_MAIN: list[int] = [450, 600, 800]
CUTOFF_CONTROL: list[int] = [300]
ALL_CUTOFFS: list[int] = CUTOFFS_MAIN + CUTOFF_CONTROL
PAPER_H_MEAN_PERCENT = 80.58658933658934  # Exact Table 1 H reference (80.59%)


def _load_paderborn_waveform(path: Path, key: str = "paderborn") -> np.ndarray:
    """Mirror OCEE/scripts/run_ocee.py raw waveform loading."""
    if path.suffix.lower() == ".npy":
        x = np.load(path, allow_pickle=False)
    elif path.suffix.lower() == ".mat":
        m = loadmat(str(path))
        if key == "paderborn":
            data = m[path.stem]
            temp = {k: data[k][0, 0] for k in data.dtype.names}
            x = np.asarray(temp["Y"][0, 6]["Data"][0], dtype=np.float64).squeeze().reshape(-1)
        else:
            x = np.asarray(m[key], dtype=np.float64).squeeze().reshape(-1)
    else:
        raise ValueError(f"Unsupported waveform file suffix: {path}")
    if x.ndim != 1:
        raise ValueError(f"Expected 1D vibration vector, got shape {x.shape} for {path}")
    return x




def _precompute_sos_bank(fs: float) -> dict[str, list[np.ndarray]]:
    nyq = fs / 2.0
    bank: dict[str, list[np.ndarray]] = {}
    for band_id, bands in BAND_GRID.items():
        bank[band_id] = [
            signal.butter(4, [low / nyq, high / nyq], btype="bandpass", output="sos")
            for low, high in bands
        ]
    return bank


def oce7_features_param_multi_cutoff(
    x: np.ndarray,
    shaft_hz: float,
    bpfo_order: float,
    bpfi_order: float,
    bands: list[list[float]] | tuple[tuple[float, float], ...],
    cutoffs: list[float] | list[int],
    features_mod=None,
    precomputed_sos: list[np.ndarray] | None = None,
) -> dict[int, np.ndarray]:
    """Mirror features.oce7_features_from_64k verbatim while sharing bandpass/Hilbert/FFT across cutoffs."""
    if features_mod is None:
        features_mod, _ = (loader.features, loader.protocol)
    fs = float(features_mod.FS)
    x_norm = features_mod.robust_norm(features_mod.center_segment(x))
    bpfo_hz = float(bpfo_order) * float(shaft_hz)
    bpfi_hz = float(bpfi_order) * float(shaft_hz)

    if precomputed_sos is None:
        precomputed_sos = [
            signal.butter(4, [low / (fs / 2.0), high / (fs / 2.0)], btype="bandpass", output="sos")
            for low, high in bands
        ]

    cutoff_list = [int(c) for c in cutoffs]
    per_cutoff_band_rows: dict[int, list[dict[str, float]]] = {c: [] for c in cutoff_list}

    for sos in precomputed_sos:
        xb = signal.sosfiltfilt(sos, x_norm)
        env = np.abs(signal.hilbert(xb))
        env = env - np.mean(env)
        spec = np.fft.rfft(env)
        freq = np.fft.rfftfreq(len(env), 1.0 / fs)
        power = np.abs(spec) ** 2

        or_per = features_mod._specific_lag_corr(env, bpfo_hz)
        ir_per = features_mod._specific_lag_corr(env, bpfi_hz)

        for c in cutoff_list:
            keep = freq <= float(c)
            f = freq[keep]
            p = power[keep]
            or_h = np.nanmean([features_mod._peak_snr_db(f, p, k * bpfo_hz, shaft_hz) for k in (1, 2, 3)])
            ir_h = np.nanmean([features_mod._peak_snr_db(f, p, k * bpfi_hz, shaft_hz) for k in (1, 2, 3)])
            ir_sb = np.nanmean([features_mod._sideband_score_db(f, p, k * bpfi_hz, shaft_hz) for k in (1, 2, 3)])
            per_cutoff_band_rows[c].append({
                "or_harmonic_db": float(or_h),
                "ir_harmonic_db": float(ir_h),
                "or_periodicity": float(or_per),
                "ir_periodicity": float(ir_per),
                "ir_sideband_db": float(ir_sb),
            })

    results: dict[int, np.ndarray] = {}
    for c in cutoff_list:
        band_rows = per_cutoff_band_rows[c]
        out: dict[str, float] = {}
        for key in ("or_harmonic_db", "ir_harmonic_db", "or_periodicity", "ir_periodicity", "ir_sideband_db"):
            v = np.asarray([r[key] for r in band_rows], dtype=float)
            out[f"{key}_med"] = float(np.nanmedian(v))
            out[f"{key}_iqr"] = float(np.nanpercentile(v, 75) - np.nanpercentile(v, 25))
        feat = np.asarray([out[k] for k in features_mod.FEATURES], dtype=np.float64)
        if feat.shape != (7,) or not np.isfinite(feat).all():
            raise RuntimeError(f"HOLD_E3_OCE7_FEATURE cutoff={c} feat={feat}")
        results[c] = feat
    return results


def oce7_features_param(
    x: np.ndarray,
    shaft_hz: float,
    bpfo_order: float,
    bpfi_order: float,
    bands: list[list[float]] | tuple[tuple[float, float], ...],
    cutoff_hz: float,
) -> np.ndarray:
    """Public single-cutoff parameterized feature extractor."""
    features_mod, _ = (loader.features, loader.protocol)
    res = oce7_features_param_multi_cutoff(
        x, shaft_hz, bpfo_order, bpfi_order, bands, [int(round(cutoff_hz))], features_mod=features_mod
    )
    return res[int(round(cutoff_hz))]


def _rows_to_str_dicts(ent_preds: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [
        {
            "bearing": str(r["bearing"]),
            "condition": str(r["condition"]),
            "y": str(int(r["y"])),
            "p_H": repr(float(r["p_H"])),
            "p_IR": repr(float(r["p_IR"])),
            "p_OR": repr(float(r["p_OR"])),
        }
        for r in ent_preds
    ]


def _check_b0_600_parity(
    b0_600_rows: list[dict[str, Any]],
    features_mod,
    protocol,
    rt,
    subset_only: bool = False,
) -> dict[str, Any]:
    ref_feat_rows = protocol.validate_feature_rows(
        loader.read_csv_rows("artifacts/features/paderborn_features.csv")
    )
    ref_map = {
        (r["bearing"], r["condition"], int(r["rep"])): np.array([r[fn] for fn in features_mod.FEATURE_NAMES], dtype=np.float64)
        for r in ref_feat_rows
    }
    max_diff = 0.0
    for r in b0_600_rows:
        key = (r["bearing"], r["condition"], int(r["rep"]))
        actual = np.array([float(r[fn]) for fn in features_mod.FEATURE_NAMES], dtype=np.float64)
        diff = float(np.max(np.abs(actual - ref_map[key])))
        if diff > max_diff:
            max_diff = diff

    if subset_only:
        return {
            "max_abs_feature_diff": max_diff,
            "feature_parity_passed": max_diff <= 1e-6,
            "decisions_checked": False,
            "subset_records_checked": len(b0_600_rows),
        }

    ev_rows = loader.read_csv_rows("artifacts/predictions/paderborn_evidence.csv")
    bearings = sorted({r["bearing"] for r in ev_rows})
    ref_ocee_dec = {
        (r["bearing"], r["condition"]): int(np.argmax([float(r[k]) for k in ("p_H", "p_IR", "p_OR")]))
        for r in ev_rows if r["method"] == "OCE7_MINUS_R"
    }
    ref_h_dec = {
        (r["bearing"], r["condition"]): int(np.argmax([float(r[k]) for k in ("p_H", "p_IR", "p_OR")]))
        for r in ev_rows if r["method"] == "OCE7_2D"
    }
    _, ep_ocee, _, _, sum_ocee = protocol.run_lobo(b0_600_rows, "OCE5", nested=False)
    _, ep_h, _, _, sum_h = protocol.run_lobo(b0_600_rows, "HARMONIC_CORE", nested=False)
    act_ocee_dec = {
        (r["bearing"], r["condition"]): int(np.argmax([r["p_H"], r["p_IR"], r["p_OR"]]))
        for r in ep_ocee
    }
    act_h_dec = {
        (r["bearing"], r["condition"]): int(np.argmax([r["p_H"], r["p_IR"], r["p_OR"]]))
        for r in ep_h
    }
    decisions_identical = (act_ocee_dec == ref_ocee_dec) and (act_h_dec == ref_h_dec)
    return {
        "max_abs_feature_diff": max_diff,
        "decisions_identical": bool(decisions_identical),
        "b0_600_ocee_mean_percent": float(100.0 * sum_ocee["Mean"]),
        "b0_600_h_mean_percent": float(100.0 * sum_h["Mean"]),
    }


def evaluate_e3_grid(
    grid_rows: dict[tuple[str, int], list[dict[str, Any]]],
    features_mod,
    protocol,
    rt,
    parity_info: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    bearings = sorted(protocol.BEARING_LABELS)
    w_fixed = rt.cluster_weights("fixed")
    cutoff_invariance: dict[str, bool] = {}
    observations: list[dict[str, Any]] = []
    now_iso = datetime.now(timezone.utc).isoformat()

    for band_id in BAND_GRID:
        arrs = {}
        for c in CUTOFFS_MAIN:
            rows_c = sorted(grid_rows[(band_id, c)], key=lambda r: (r["bearing"], r["condition"], int(r["rep"])))
            arrs[c] = np.array([[float(r[fn]) for fn in features_mod.FEATURE_NAMES] for r in rows_c], dtype=np.float64)
        inv_ok = bool(np.array_equal(arrs[450], arrs[600]) and np.array_equal(arrs[600], arrs[800]))
        cutoff_invariance[band_id] = inv_ok
        if not inv_ok:
            max_450_600 = float(np.max(np.abs(arrs[450] - arrs[600])))
            max_600_800 = float(np.max(np.abs(arrs[600] - arrs[800])))
            observations.append({
                "id": f"E3_CUTOFF_INV_{band_id}",
                "experiment": "E3",
                "finding": f"Cutoff invariance failed on {band_id}: max|450-600|={max_450_600:.3e}, max|600-800|={max_600_800:.3e}",

                "reported_at": now_iso,
            })

    cells: list[dict[str, Any]] = []
    ent_csv_rows: list[dict[str, Any]] = []
    main_ocee_means: list[float] = []
    main_h_means: list[float] = []
    n_ocee_gt_h = 0

    for band_id in BAND_GRID:
        for cutoff in ALL_CUTOFFS:
            is_ctrl = cutoff in CUTOFF_CONTROL
            rows_cfg = grid_rows[(band_id, cutoff)]
            _, ep_ocee, _, _, _ = protocol.run_lobo(rows_cfg, "OCE5", nested=False)
            _, ep_h, _, _, _ = protocol.run_lobo(rows_cfg, "HARMONIC_CORE", nested=False)

            for r in ep_ocee:
                ent_csv_rows.append({"band_id": band_id, "cutoff_hz": cutoff, "variant": "OCE5", **r})
            for r in ep_h:
                ent_csv_rows.append({"band_id": band_id, "cutoff_hz": cutoff, "variant": "HARMONIC_CORE", **r})

            m_ocee = rt.paderborn_confusions(_rows_to_str_dicts(ep_ocee), bearings)[None]
            m_h = rt.paderborn_confusions(_rows_to_str_dicts(ep_h), bearings)[None]

            ocee_obj, d_o_c, d_o_m, p_o_c, p_o_m = compute_method_and_draws(
                m_ocee, w_fixed, rt.macro_f1, f"OCEE ({band_id}, {cutoff}Hz)"
            )
            h_obj, d_h_c, d_h_m, p_h_c, p_h_m = compute_method_and_draws(
                m_h, w_fixed, rt.macro_f1, f"H ({band_id}, {cutoff}Hz)"
            )
            paired_obj = compute_paired(
                "OCEE",
                "H",
                "reproduce_tables.cluster_weights('fixed')",
                p_o_c,
                p_o_m,
                d_o_c,
                d_o_m,
                p_h_c,
                p_h_m,
                d_h_c,
                d_h_m,
            )
            cells.append({
                "band_id": band_id,
                "cutoff_hz": cutoff,
                "control": bool(is_ctrl),
                "ocee": ocee_obj,
                "harmonic_core": h_obj,
                "paired_ocee_minus_h": paired_obj,
            })

            if not is_ctrl:
                main_ocee_means.append(p_o_m)
                main_h_means.append(p_h_m)
                if p_o_m > p_h_m:
                    n_ocee_gt_h += 1
                if p_o_m < 80.59:
                    observations.append({
                        "id": f"E3_BELOW_H_{band_id}_{cutoff}",
                        "experiment": "E3",
                        "finding": f"Main cell ({band_id}, {cutoff}Hz) OCEE Mean={p_o_m:.2f}% < paper H (80.59%)",

                        "reported_at": now_iso,
                    })

    summary = {
        "ocee_mean_min": float(np.min(main_ocee_means)),
        "ocee_mean_median": float(np.median(main_ocee_means)),
        "ocee_mean_max": float(np.max(main_ocee_means)),
        "h_mean_min": float(np.min(main_h_means)),
        "h_mean_median": float(np.median(main_h_means)),
        "h_mean_max": float(np.max(main_h_means)),
        "n_cells_ocee_gt_h": int(n_ocee_gt_h),
        "n_main_cells": 21,
        "ocee_mean_by_band_600hz": {
            c["band_id"]: c["ocee"]["point_percent"]["Mean"]
            for c in cells if c["cutoff_hz"] == 600
        },
        "h_mean_by_band_600hz": {
            c["band_id"]: c["harmonic_core"]["point_percent"]["Mean"]
            for c in cells if c["cutoff_hz"] == 600
        },
        "control_300hz_ocee_means": {
            c["band_id"]: c["ocee"]["point_percent"]["Mean"]
            for c in cells if c["control"]
        },
        "control_300hz_h_means": {
            c["band_id"]: c["harmonic_core"]["point_percent"]["Mean"]
            for c in cells if c["control"]
        },
    }

    e3_obj = {
        "status": "done",
        "bands": BAND_GRID,
        "cutoffs_main": CUTOFFS_MAIN,
        "cutoff_control": CUTOFF_CONTROL,
        "parity": {
            "max_abs_feature_diff": float(parity_info["max_abs_feature_diff"]),
            "decisions_identical": bool(parity_info["decisions_identical"]),
        },
        "cells": cells,
        "cutoff_invariance": cutoff_invariance,
        "summary": summary,
    }
    return e3_obj, ent_csv_rows, observations


def _load_existing_feature_cache(cache_path: Path, feature_names: tuple[str, ...]) -> dict[tuple[str, int], list[dict[str, Any]]]:
    grid: dict[tuple[str, int], list[dict[str, Any]]] = {(b, c): [] for b in BAND_GRID for c in ALL_CUTOFFS}
    with cache_path.open("r", encoding="utf-8-sig", newline="") as fp:
        for r in csv.DictReader(fp):
            item: dict[str, Any] = {
                "bearing": r["bearing"],
                "condition": r["condition"],
                "rep": int(r["rep"]),
                "y": int(r["y"]),
            }
            for fn in feature_names:
                item[fn] = float(r[fn])
            grid[(r["band_id"], int(r["cutoff_hz"]))].append(item)
    for k, rows in grid.items():
        if len(rows) != 1368:
            raise ValueError(f"Incomplete feature cache cell {k}: {len(rows)} != 1368")
    return grid




def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", "--paderborn-root", dest="data_root", type=Path, default=None,
                    help="Root folder containing extracted Paderborn .mat recordings")
    ap.add_argument("--dry-run-fold0", action="store_true",
                    help="Single-bearing (fold 0 = K001) dry run: verify inventory, B0/600 parity, cutoff invariance, on held-bearing features without writing final E3 artifacts")
    ap.add_argument("--reuse-feature-cache", action="store_true",
                    help="Refit from the saved carrier-grid features")
    args = ap.parse_args()


    t0 = time.perf_counter()
    loader.reset_recorded_inputs()
    features_mod, protocol = (loader.features, loader.protocol)
    rt = loader.reproduce_tables
    feature_cache_path = loader.OUTPUT / "analysis_E3_features.csv"

    if args.reuse_feature_cache and not feature_cache_path.exists():
        feature_cache_path = loader.ROOT / "artifacts/features/carrier_grid.csv"

    if args.reuse_feature_cache and feature_cache_path.exists() and not args.dry_run_fold0:
        print(f"[E3] Loading existing deterministic feature cache: {feature_cache_path}")
        inventory = inventory_paderborn(args.data_root.resolve()) if args.data_root else None
        if feature_cache_path.parent == loader.OUTPUT:
            loader.verify_cache(feature_cache_path, __file__, inventory)
        elif loader.sha256_file(feature_cache_path) != "7f4fc05db2f6c61734dc158041cbf9828f6a4b2e5cad4191953d89e94890d437":
            raise ValueError("Changed carrier grid input")
        grid_rows = _load_existing_feature_cache(feature_cache_path, features_mod.FEATURE_NAMES)
    else:
        if args.data_root is None:
            raise SystemExit("ERROR: --data-root is required unless --reuse-feature-cache is specified.")
        data_root = args.data_root.expanduser().resolve()
        if not data_root.exists():
            raise FileNotFoundError(f"Paderborn --data-root does not exist: {data_root}")

        manifest = inventory_paderborn(data_root)
        print(f"[E3] Inventory verified: {len(manifest)} Paderborn .mat recordings under {data_root}")

        if args.dry_run_fold0:
            fold0_bearing = sorted(protocol.BEARING_LABELS)[0]
            manifest = [r for r in manifest if r["bearing"] == fold0_bearing]
            print(f"[E3 DRY-RUN-FOLD0] Testing fold0 bearing={fold0_bearing} ({len(manifest)} recordings) across 7 bands x 4 cutoffs...")

        sos_bank = _precompute_sos_bank(float(features_mod.FS))
        grid_rows = {(b, c): [] for b in BAND_GRID for c in ALL_CUTOFFS}
        flat_feat_rows: list[dict[str, Any]] = []

        for idx, rec in enumerate(manifest, 1):
            x = _load_paderborn_waveform(Path(rec["path"]), rec.get("key", "paderborn"))
            shaft_hz = float(rec["shaft_hz"])
            bpfo_ord = float(rec["bpfo_order"])
            bpfi_ord = float(rec["bpfi_order"])
            for band_id, bands in BAND_GRID.items():
                res_by_c = oce7_features_param_multi_cutoff(
                    x,
                    shaft_hz,
                    bpfo_ord,
                    bpfi_ord,
                    bands,
                    ALL_CUTOFFS,
                    features_mod=features_mod,
                    precomputed_sos=sos_bank[band_id],
                )
                for c in ALL_CUTOFFS:
                    vec = res_by_c[c]
                    row_core: dict[str, Any] = {
                        "bearing": rec["bearing"],
                        "condition": rec["condition"],
                        "rep": int(rec["rep"]),
                        "y": int(rec["y"]),
                    }
                    for fn, val in zip(features_mod.FEATURE_NAMES, vec):
                        row_core[fn] = float(val)
                    grid_rows[(band_id, c)].append(row_core)
                    if not args.dry_run_fold0:
                        flat_feat_rows.append({"band_id": band_id, "cutoff_hz": c, **row_core})
            if idx % 100 == 0 or idx == len(manifest):
                print(f"[E3] Extracted {idx}/{len(manifest)} recordings ({time.perf_counter() - t0:.1f}s)", flush=True)

        if args.dry_run_fold0:
            parity = _check_b0_600_parity(grid_rows[("B0", 600)], features_mod, protocol, rt, subset_only=True)
            inv_map = {}
            for band_id in BAND_GRID:
                a450 = np.array([[r[fn] for fn in features_mod.FEATURE_NAMES] for r in grid_rows[(band_id, 450)]])
                a600 = np.array([[r[fn] for fn in features_mod.FEATURE_NAMES] for r in grid_rows[(band_id, 600)]])
                a800 = np.array([[r[fn] for fn in features_mod.FEATURE_NAMES] for r in grid_rows[(band_id, 800)]])
                inv_map[band_id] = bool(np.array_equal(a450, a600) and np.array_equal(a600, a800))
            if parity["max_abs_feature_diff"] > 1e-6 or not all(inv_map.values()):
                raise RuntimeError(f"E3 DRY-RUN-FOLD0 FAILED: parity={parity}, cutoff_invariance={inv_map}")
            dry_obj = {
                "mode": "dry_run_fold0",
                "fold0_bearing": fold0_bearing,
                "records_tested": len(manifest),
                "parity_subset": parity,
                "cutoff_invariance": inv_map,
                "wall_seconds": round(time.perf_counter() - t0, 3),
            }
            loader.write_json("analysis_E3_dryrun_fold0.json", dry_obj)
            print(f"[E3 DRY-RUN-FOLD0] PASS in {dry_obj['wall_seconds']:.2f}s | "
                  f"max_abs_diff={parity['max_abs_feature_diff']:.3e} | inv={all(inv_map.values())}")
            return 0

        loader.write_csv("analysis_E3_features.csv", flat_feat_rows)
        ident = loader.cache_identity(feature_cache_path, __file__, manifest)
        loader.write_json(feature_cache_path.name + ".identity.json", ident)
        loader.verify_cache(feature_cache_path, __file__)

    # Check the published reference features
    parity = _check_b0_600_parity(grid_rows[("B0", 600)], features_mod, protocol, rt, subset_only=False)
    if parity["max_abs_feature_diff"] > 1e-6 or not parity["decisions_identical"]:
        fail_payload = {"status": "failed", "parity": parity, "wall_seconds": round(time.perf_counter() - t0, 3)}
        loader.write_json("analysis_E3_parity_FAILURE.json", fail_payload)
        raise RuntimeError(f"Feature reference mismatch: {json.dumps(parity)}")

    e3_obj, ent_csv_rows, observations = evaluate_e3_grid(grid_rows, features_mod, protocol, rt, parity)
    loader.write_csv("analysis_E3_entity_predictions.csv", ent_csv_rows)
    loader.write_json("analysis_E3_cutoff_invariance.json", {
        "theoretical_max_frequency_hz": float((3.0 * features_mod.PB_BPFI_ORDER + 1.0) * 25.0 * 1.08),
        "cutoffs_tested_hz": CUTOFFS_MAIN,
        "exact_array_equal": e3_obj["cutoff_invariance"],
        "all_invariant": all(e3_obj["cutoff_invariance"].values()),
    })

    if not all(e3_obj["cutoff_invariance"].values()):
        loader.write_json("analysis_E3_invariance_FAILURE.json", {
            "status": "failed", "cells": e3_obj["cells"], "observations": observations,
            "cutoff_invariance": e3_obj["cutoff_invariance"],
        })
        raise RuntimeError("E3 cutoff invariance failed; see analysis_E3_invariance_FAILURE.json")

    e3_fragment = {
        **e3_obj,
        "observations": observations,
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "inputs": loader.get_recorded_inputs(),
    }
    loader.write_json("analysis_E3.json", e3_fragment)

    s = e3_obj["summary"]
    print(
        f"[E3] DONE in {e3_fragment['wall_seconds']:.1f}s | parity max_diff={parity['max_abs_feature_diff']:.3e} "
        f"| cutoff_inv_all={all(e3_obj['cutoff_invariance'].values())}"
    )
    print(
        f"     Main 21 cells OCEE Mean: min={s['ocee_mean_min']:.2f}%, med={s['ocee_mean_median']:.2f}%, "
        f"max={s['ocee_mean_max']:.2f}% | H Mean: min={s['h_mean_min']:.2f}%, med={s['h_mean_median']:.2f}%, "
        f"max={s['h_mean_max']:.2f}% | OCEE>H: {s['n_cells_ocee_gt_h']}/21"
    )
    if observations:
        for item in observations:
            print(item["finding"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
