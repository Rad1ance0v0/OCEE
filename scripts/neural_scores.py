"""Recover neural model scores and paired bearing-level comparisons from probabilities."""
from typing import Any
import numpy as np
import analysis_io as loader
from paired_evidence import CONDITIONS, compute_method_and_draws, compute_paired


def _build_e5_results_and_paired(
    ent_rows: list[dict[str, Any]],
    log_rows: list[dict[str, Any]],
    seeds: list[int],
    rt,
    ses_cache_meta: tuple[str, str],
    osc_cache_meta: tuple[str, str],
) -> dict[str, Any]:
    ev_rows = loader.read_csv_rows("artifacts/predictions/paderborn_evidence.csv")
    neu_rows = loader.read_csv_rows("artifacts/predictions/paderborn_neural.csv")
    bearings = sorted({r["bearing"] for r in ev_rows})
    w_fixed = rt.cluster_weights("fixed")
    w_desc = "reproduce_tables.cluster_weights('fixed')"

    ref_pack: dict[str, tuple[np.ndarray, float, np.ndarray, np.ndarray]] = {}
    for key, subset in [
        ("OCEE", [r for r in ev_rows if r["method"] == "OCE7_MINUS_R"]),
        ("H", [r for r in ev_rows if r["method"] == "OCE7_2D"]),
    ]:
        mat = rt.paderborn_confusions(subset, bearings)[None]
        _, d_c, d_m, p_c, p_m = compute_method_and_draws(mat, w_fixed, rt.macro_f1, key)
        ref_pack[key] = (p_c, p_m, d_c, d_m)

    pcr_mats = np.stack([
        rt.paderborn_confusions(
            [r for r in neu_rows if r["method"] == "PCR_OIPN_PM" and int(r["seed"]) == s], bearings
        )
        for s in seeds
    ])
    _, d_pcr_c, d_pcr_m, p_pcr_c, p_pcr_m = compute_method_and_draws(pcr_mats, w_fixed, rt.macro_f1, "PCR-OIPN (PM)")
    ref_pack["PCR"] = (p_pcr_c, p_pcr_m, d_pcr_c, d_pcr_m)

    def _summarize_neural(method_key: str, label: str, def_ref: str, cache_meta: tuple[str, str]):
        seed_mats = []
        per_seed_dict: dict[str, dict[str, float]] = {}
        for s in seeds:
            sub = [
                {
                    "bearing": str(r["bearing"]),
                    "condition": str(r["condition"]),
                    "y": str(int(r["y"])),
                    "p_H": repr(float(r["p_H"])),
                    "p_IR": repr(float(r["p_IR"])),
                    "p_OR": repr(float(r["p_OR"])),
                }
                for r in ent_rows
                if r["method"] == method_key and int(r["seed"]) == s
            ]
            cm = rt.paderborn_confusions(sub, bearings)  # (4, 18, 3, 3)
            seed_mats.append(cm)
            fractions = rt.macro_f1(cm.sum(1))
            f1s = 100.0 * fractions  # (4,)
            per_seed_dict[str(s)] = {
                "P0": float(f1s[0]),
                "P1": float(f1s[1]),
                "P2": float(f1s[2]),
                "P3": float(f1s[3]),
                "Mean": float(100.0 * fractions.mean()),
            }
        stacked = np.stack(seed_mats, axis=0)  # (3, 4, 18, 3, 3)
        method_obj, d_c, d_m, p_c, p_m = compute_method_and_draws(stacked, w_fixed, rt.macro_f1, label)

        # Cross-check against reproduce_tables.method_summary
        rt_sum, _ = rt.method_summary(stacked, w_fixed)
        assert abs(rt_sum["point_percent"][-1] - method_obj["point_percent"]["Mean"]) < 1e-9

        mlogs = [r for r in log_rows if r["method"] == method_key]
        neural_obj = {
            "label": label,
            "definition_ref": def_ref,
            "per_seed": per_seed_dict,
            "method": method_obj,
            "training": {
                "median_best_epoch": float(np.median([float(r["best_epoch"]) for r in mlogs])),
                "mean_source_val_f1": float(100.0 * np.mean([float(r["best_source_val_recording_macro_f1"]) for r in mlogs])),
                "n_params": int(mlogs[0]["n_params"]),
                "total_wall_hours": float(sum(float(r["wall_s"]) for r in mlogs) / 3600.0),
                "cache_file": cache_meta[0],
                "cache_sha256": cache_meta[1],
            },
        }
        return neural_obj, (p_c, p_m, d_c, d_m)

    ses_obj, ses_pack = _summarize_neural(
        "SES_CNN_PM", "SES-CNN (PM) [15]", "scripts/neural_baselines.py: SESCNN", ses_cache_meta
    )
    osc_obj, osc_pack = _summarize_neural(
        "OSC_SDG_PM", "OSC-SDG (PM) [16]", "scripts/neural_baselines.py: OSC-SDG", osc_cache_meta
    )

    paired: dict[str, Any] = {}
    for m_key, m_pack in [("SES_CNN_PM", ses_pack), ("OSC_SDG_PM", osc_pack)]:
        mp_c, mp_m, md_c, md_m = m_pack
        for r_key in ("OCEE", "H", "PCR"):
            rp_c, rp_m, rd_c, rd_m = ref_pack[r_key]
            paired[f"{m_key}_minus_{r_key}"] = compute_paired(
                m_key, r_key, w_desc, mp_c, mp_m, md_c, md_m, rp_c, rp_m, rd_c, rd_m
            )

    e5_obj = {
        "status": "done",
        "seeds": [int(s) for s in seeds],
        "ses_cnn_pm": ses_obj,
        "osc_sdg_pm": osc_obj,
        "paired": paired,
    }
    return e5_obj



def main():
    loader.reset_recorded_inputs()
    rows = loader.read_csv_rows("artifacts/neural/entity_predictions.csv")
    logs = loader.read_csv_rows("artifacts/neural/training_log.csv")
    methods = ("SES_CNN_PM", "OSC_SDG_PM")
    seeds = [42, 2024, 2026]
    expected = {(m, str(s), b) for m in methods for s in seeds for b in loader.protocol.BEARING_LABELS}
    if len(logs) != len(expected) or {(r["method"], r["seed"], r["fold"]) for r in logs} != expected:
        raise ValueError("Incomplete training grid")
    keys = {(r["method"], r["seed"], r["bearing"], r["condition"]) for r in rows}
    if len(rows) != 4 * len(expected) or keys != {k + (c,) for k in expected for c in CONDITIONS}:
        raise ValueError("Incomplete probability grid")
    summary = _build_e5_results_and_paired(rows, logs, seeds, loader.reproduce_tables,
                                              (None, None), (None, None))
    for method in methods:
        result = summary[method.lower()]
        for key in ("cache_file", "cache_sha256"):
            result["training"].pop(key)
        print(result["method"]["display"])
    for contrast in summary["paired"].values():
        print(contrast["display"])
    loader.write_json("neural_scores.json", summary)


if __name__ == "__main__":
    main()
