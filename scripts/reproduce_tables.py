"""Recompute the paper's Tables 1-3 from saved entity probabilities.

No model fitting, waveform access, target calibration, or hardcoded result generation.
Only the final comparison reads expected/submitted_tables.json.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("P0", "P1", "P2", "P3")
SEEDS = ("42", "2024", "2026")
PROBABILITIES = ("p_H", "p_IR", "p_OR")
NEURAL = (
    ("resnet1d18", "RESNET1D18_ERM", "ResNet1D-18"),
    ("tcn", "TCN_ERM", "TCN"),
    ("wdcnn", "WDCNN_ERM", "WDCNN"),
    ("ucl_sdg", "UCL_SDG_PM", "UCL-SDG (PM)"),
    ("dwcn_sdgfd", "DWCN_SDGFD_PM", "DWCN-SDGFD (PM)"),
    ("pcr_oipn", "PCR_OIPN_PM", "PCR-OIPN (PM)"),
)
EVIDENCE = ("OCE7_2D", "OCE7_MINUS_R", "OCE7_FULL")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def validate_predictions(rows: list[dict[str, str]]) -> None:
    if not rows:
        raise ValueError("Empty prediction selection")
    for i, row in enumerate(rows):
        probabilities = np.asarray([float(row[k]) for k in PROBABILITIES])
        if row["y"] not in ("0", "1", "2"):
            raise ValueError(f"Invalid three-class label at selected row {i}")
        if (not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0)
                or np.any(probabilities > 1) or not np.isclose(probabilities.sum(), 1, atol=1e-6, rtol=0)):
            raise ValueError(f"Invalid class probabilities at selected row {i}")


def macro_f1(confusions: np.ndarray) -> np.ndarray:
    """Three-class macro-F1; a class with zero denominator contributes zero."""
    values = np.asarray(confusions, dtype=np.float64)
    tp = np.diagonal(values, axis1=-2, axis2=-1)
    denominator = values.sum(-1) + values.sum(-2)
    return np.divide(2 * tp, denominator, out=np.zeros_like(tp), where=denominator != 0).mean(-1)


def paderborn_confusions(rows: list[dict[str, str]], bearings: list[str]) -> np.ndarray:
    """One confusion contribution per condition and physical bearing (4,18,3,3)."""
    validate_predictions(rows)
    if len(bearings) != 18 or len(set(bearings)) != 18:
        raise ValueError("Expected 18 distinct physical bearings")
    expected = {(c, b) for c in CONDITIONS for b in bearings}
    indexed = {(r["condition"], r["bearing"]): r for r in rows}
    if len(indexed) != len(rows) or set(indexed) != expected:
        raise ValueError("Duplicate, missing, or unexpected bearing-condition predictions")
    values = np.zeros((4, 18, 3, 3), dtype=np.float64)
    labels = []
    for bi, bearing in enumerate(bearings):
        label_set = {indexed[(c, bearing)]["y"] for c in CONDITIONS}
        if len(label_set) != 1:
            raise ValueError(f"Class label changes across conditions for {bearing}")
        labels.append(int(next(iter(label_set))))
        for ci, condition in enumerate(CONDITIONS):
            row = indexed[(condition, bearing)]
            pred = int(np.argmax([float(row[k]) for k in PROBABILITIES]))
            values[ci, bi, int(row["y"]), pred] = 1
    if np.bincount(labels, minlength=3).tolist() != [6, 5, 7]:
        raise ValueError("Paderborn class composition must be 6 H, 5 IR, 7 OR")
    return values


def external_macro_f1(rows: list[dict[str, str]], entity_key: str, expected_n: int) -> float:
    validate_predictions(rows)
    if len(rows) != expected_n or len({r[entity_key] for r in rows}) != expected_n:
        raise ValueError("External group must contain distinct entity/configuration predictions")
    values = np.zeros((3, 3), dtype=np.float64)
    for row in rows:
        values[int(row["y"]), np.argmax([float(row[k]) for k in PROBABILITIES])] += 1
    return float(macro_f1(values))


def cluster_weights(kind: str) -> np.ndarray:
    """Recover the original saved-statistics draw schedule (PCG64, 10,000 draws)."""
    if kind == "fixed":
        rng = np.random.Generator(np.random.PCG64(20260922))
        return rng.multinomial(18, [1 / 18] * 18, size=10000)
    if kind == "nested":
        rng = np.random.Generator(np.random.PCG64(20260923))
        draws = rng.choice(18, size=(10000, 18), replace=True)
        return np.eye(18, dtype=np.float64)[draws].sum(1)
    raise ValueError(f"Unknown draw schedule: {kind}")


def method_summary(matrices: np.ndarray, weights: np.ndarray) -> tuple[dict, np.ndarray]:
    # axes: seed, condition, bearing, true class, predicted class
    per_seed_condition = macro_f1(matrices.sum(2))
    per_seed = np.column_stack((per_seed_condition, per_seed_condition.mean(1)))
    points = per_seed.mean(0)
    sds = per_seed.std(axis=0, ddof=1) if len(matrices) > 1 else None
    bootstrap = macro_f1(np.einsum("wb,scbij->wscij", weights, matrices)).mean(1).mean(1)
    ci = np.percentile(bootstrap, [2.5, 97.5], method="linear")
    return {
        "point_percent": (100 * points).tolist(),
        "sample_sd_percent": None if sds is None else (100 * sds).tolist(),
        "mean_ci95_percent": (100 * ci).tolist(),
        "seed_count": len(matrices),
    }, bootstrap


def recompute(prediction_dir: Path) -> dict:
    neural = read_csv(prediction_dir / "paderborn_neural.csv")
    evidence = read_csv(prediction_dir / "paderborn_evidence.csv")
    nested = read_csv(prediction_dir / "paderborn_nested.csv")
    sensitivity = read_csv(prediction_dir / "paderborn_metadata.csv")
    hust = read_csv(prediction_dir / "hust.csv")
    cwru = read_csv(prediction_dir / "cwru.csv")
    bearings = sorted({r["bearing"] for r in evidence})
    fixed_weights, nested_weights = cluster_weights("fixed"), cluster_weights("nested")
    matrices = {}
    summaries, bootstraps = {}, {}
    for key, source_name, label in NEURAL:
        matrices[key] = np.stack([paderborn_confusions([
            r for r in neural if r["method"] == source_name and r["seed"] == seed
        ], bearings) for seed in SEEDS])
        summaries[key], bootstraps[key] = method_summary(matrices[key], fixed_weights)
        summaries[key]["label"] = label
    for key, source_name, label in [
        ("harmonic_core", "OCE7_2D", "Harmonic core H"),
        ("ocee", "OCE7_MINUS_R", "OCEE H+S+Q (Ours)"),
    ]:
        matrices[key] = paderborn_confusions([r for r in evidence if r["method"] == source_name], bearings)[None]
        summaries[key], bootstraps[key] = method_summary(matrices[key], fixed_weights)
        summaries[key]["label"] = label
    matrices["nested_selector"] = paderborn_confusions(nested, bearings)[None]
    summaries["nested_selector"], bootstraps["nested_selector"] = method_summary(matrices["nested_selector"], nested_weights)
    summaries["nested_selector"]["label"] = "Evidence-family selector (nested source-P0)"
    # Keep the paper's displayed row order.
    table1 = {k: summaries[k] for k in [*[k for k, _, _ in NEURAL], "harmonic_core", "nested_selector", "ocee"]}

    table2, metadata_paired = {}, {}
    for error_percent in (-2, -1, 0, 1, 2):
        row = {}
        for mode in ("SHAFT_SCALE", "ORDER_JOINT"):
            selected = [r for r in sensitivity if r["mode"] == mode and float(r["epsilon"]) == error_percent / 100]
            cm = paderborn_confusions(selected, bearings)
            summary, bootstrap = method_summary(cm[None], fixed_weights)
            row[mode] = {"mean_percent": summary["point_percent"][-1], "ci95_percent": summary["mean_ci95_percent"]}
            metadata_paired[f"{mode}:{error_percent}"] = (100 * np.percentile(bootstrap - bootstraps["ocee"], [2.5, 97.5], method="linear")).tolist()
        table2[str(error_percent)] = row

    table3 = {
        "paderborn": [float(100 * macro_f1(paderborn_confusions([r for r in evidence if r["method"] == method], bearings).sum(1)).mean()) for method in EVIDENCE],
        "hust": [float(100 * np.mean([external_macro_f1([r for r in hust if r["method"] == method and r["load_w"] == load], "entity", 15) for load in ("0", "200", "400")])) for method in EVIDENCE],
        "cwru": [float(100 * np.mean([external_macro_f1([r for r in cwru if r["method"] == method and r["branch"] == branch], "config", 7) for branch in ("FE6203", "DE6205")])) for method in ("ORDER_HARMONIC_2D_COMMON2", "OCE5_COMMON2", "OCE7_COMMON2")],
    }
    # A paired contrast must use the SAME bearing draws for both methods.
    _, pcr_nested_draws = method_summary(matrices["pcr_oipn"], nested_weights)
    return {
        "table1": table1, "table2": table2, "table3": table3,
        "paired_checks": {
            "fixed_ocee_minus_pcr_ci95_pp": (100 * np.percentile(bootstraps["ocee"] - bootstraps["pcr_oipn"], [2.5, 97.5], method="linear")).tolist(),
            "nested_minus_pcr_ci95_pp": (100 * np.percentile(bootstraps["nested_selector"] - pcr_nested_draws, [2.5, 97.5], method="linear")).tolist(),
            "metadata_minus_exact_ci95_pp": metadata_paired,
        },
        "settings": {"bootstrap_draws": 10000, "fixed_rng_seed": 20260922, "nested_rng_seed": 20260923, "rng": "PCG64", "sd_ddof": 1, "class_order": ["H", "IR", "OR"], "seed_order": list(SEEDS), "condition_order": list(CONDITIONS), "bearing_order": bearings, "numpy_version": np.__version__, "model_training_performed": False},
    }


def numeric_cells(results: dict) -> dict:
    tables = {"1": {}, "2": {}, "3": {}}
    for key, row in results["table1"].items():
        values = []
        for i, value in enumerate(row["point_percent"]):
            values.append(value)
            if row["sample_sd_percent"] is not None:
                values.append(row["sample_sd_percent"][i])
        tables["1"][key] = values + row["mean_ci95_percent"]
    for key, row in results["table2"].items():
        tables["2"][key] = [v for mode in ("SHAFT_SCALE", "ORDER_JOINT") for v in [row[mode]["mean_percent"], *row[mode]["ci95_percent"]]]
    tables["3"] = results["table3"]
    return {t: {k: [float(f"{v:.2f}") for v in row] for k, row in rows.items()} for t, rows in tables.items()}


def compare_expected(results: dict, expected: dict) -> dict:
    computed = numeric_cells(results)
    checks = []
    for table, rows in expected["tables"].items():
        for name, displayed in rows.items():
            actual = computed.get(table, {}).get(name)
            checks.append({"table": int(table), "row": name, "pass": actual == displayed, "submitted": displayed, "recomputed": actual})
    return {"all_pass": all(c["pass"] for c in checks), "numeric_cell_count": sum(len(c["submitted"]) for c in checks), "checks": checks}


def verify_input_integrity(root: Path) -> None:
    manifest = json.loads((root / "artifacts/predictions/source_manifest.json").read_text(encoding="utf-8"))
    for item in manifest["derived_files"]:
        actual = hashlib.sha256((root / item["file"]).read_bytes()).hexdigest()
        if actual != item["sha256"]:
            raise ValueError(f"Prediction artifact hash mismatch: {item['file']}")


def write_outputs(results: dict, comparison: dict, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, value in [("recomputed_results.json", results), ("verification.json", comparison)]:
        (directory / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    def csv_out(name, header, rows):
        with (directory / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream); writer.writerow(header); writer.writerows(rows)
    rows = []
    for row in results["table1"].values():
        cells = []
        for i, point in enumerate(row["point_percent"]):
            cells.append(f"{point:.2f}" if row["sample_sd_percent"] is None else f"{point:.2f} +/- {row['sample_sd_percent'][i]:.2f}")
        ci = row["mean_ci95_percent"]
        rows.append([row["label"], *cells, f"[{ci[0]:.2f}, {ci[1]:.2f}]"])
    csv_out("table1.csv", ["Method", *CONDITIONS, "Mean", "95% bearing-cluster CI"], rows)
    rows = []
    for err, row in results["table2"].items():
        cells = []
        for mode in ("SHAFT_SCALE", "ORDER_JOINT"):
            entry = row[mode]; ci = entry["ci95_percent"]
            cells.append(f"{entry['mean_percent']:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]")
        rows.append([f"{int(err):+d}%" if int(err) else "0%", *cells])
    csv_out("table2.csv", ["Error", "Shaft-rate scale", "Joint-order scale"], rows)
    csv_out("table3.csv", ["Dataset", "Harmonic core H", "OCEE H+S+Q", "H+S+Q+R"], [[k, *[f"{v:.2f}" for v in row]] for k, row in results["table3"].items()])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/tables")
    args = parser.parse_args(argv)
    verify_input_integrity(ROOT)
    results = recompute(ROOT / "artifacts/predictions")
    expected = json.loads((ROOT / "expected/submitted_tables.json").read_text(encoding="utf-8"))
    comparison = compare_expected(results, expected)
    write_outputs(results, comparison, args.output_dir)
    print(json.dumps({"all_pass": comparison["all_pass"], "numeric_cells_verified": comparison["numeric_cell_count"], "output_dir": str(args.output_dir.resolve()), "model_training_performed": False}, indent=2))
    return 0 if comparison["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
