#!/usr/bin/env python
"""Re-fit fixed/nested OCEE from raw Paderborn data or saved deterministic features."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ocee.features import oce7_features_from_64k, PB_BPFO_ORDER, PB_BPFI_ORDER, FEATURE_NAMES
from ocee.protocol import (read_feature_cache, run_lobo, BEARING_LABELS, CONDITIONS,
                           TARGET_REPS, CANDIDATES)

def write_csv(path, rows):
    if not rows: return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def inventory_paderborn(folder):
    """Identify the exact 1368-record grid; exclude the corrupted repetition globally."""
    by_stem = {v[0]: k for k, v in CONDITIONS.items()}
    found = {}
    for p in sorted(folder.rglob("*.mat")):
        parts = p.stem.split("_")
        if len(parts) != 5: continue
        stem, bearing = "_".join(parts[:3]), parts[3]
        if stem not in by_stem or bearing not in BEARING_LABELS: continue
        try: rep = int(parts[4])
        except ValueError: continue
        if rep not in TARGET_REPS: continue
        key = (bearing, by_stem[stem], rep)
        if key in found: raise ValueError(f"Duplicate recording: {key}")
        found[key] = p.resolve()
    expected = {(b, c, r) for b in BEARING_LABELS for c in CONDITIONS for r in TARGET_REPS}
    if set(found) != expected:
        raise ValueError(f"Incomplete raw grid: found {len(found)} of {len(expected)}; missing {sorted(expected-set(found))[:10]}")
    return [{"bearing": b, "condition": c, "rep": r, "y": BEARING_LABELS[b],
             "path": str(found[b, c, r]), "key": "paderborn", "shaft_hz": CONDITIONS[c][1],
             "bpfo_order": PB_BPFO_ORDER, "bpfi_order": PB_BPFI_ORDER}
            for b, c, r in sorted(found)]

def extract(rows, manifest_folder):
    features = []
    for i, row in enumerate(rows, 1):
        path = Path(row["path"])
        if not path.is_absolute(): path = manifest_folder / path
        if path.suffix.lower() == ".npy":
            x = np.load(path, allow_pickle=False)
        elif path.suffix.lower() == ".mat":
            m = loadmat(path)
            if row.get("key", "paderborn") == "paderborn":
                data = m[path.stem]
                temp = {k: data[k][0, 0] for k in data.dtype.names}
                x = np.asarray(temp["Y"][0, 6]["Data"][0], dtype=np.float64).squeeze().reshape(-1)
            else:
                x = np.asarray(m[row["key"]], dtype=float).squeeze()
        else:
            raise ValueError("Use a 64 kHz .npy signal or MATLAB recording")
        if np.asarray(x).ndim != 1: raise ValueError("Manifest channel must resolve to one vibration vector")
        shaft = float(row.get("shaft_hz") or CONDITIONS[row["condition"]][1])
        bpfo = float(row.get("bpfo_order") or PB_BPFO_ORDER)
        bpfi = float(row.get("bpfi_order") or PB_BPFI_ORDER)
        # Require the reported exact metadata for the primary benchmark.
        if (shaft, bpfo, bpfi) != (CONDITIONS[row["condition"]][1], PB_BPFO_ORDER, PB_BPFI_ORDER):
            raise ValueError("Primary runner requires exact Paderborn metadata")
        z = oce7_features_from_64k(x, shaft, bpfo, bpfi)
        features.append({k: row[k] for k in ("bearing", "condition", "rep", "y")} | dict(zip(FEATURE_NAMES, z)))
        if i % 100 == 0 or i == len(rows): print(f"Features {i}/{len(rows)}", flush=True)
    return features

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--feature-cache", type=Path)
    source.add_argument("--paderborn-root", type=Path)
    source.add_argument("--manifest", type=Path, help="CSV: bearing,condition,rep,y,path,key; optional shaft_hz,bpfo_order,bpfi_order")
    ap.add_argument("--variant", choices=list(CANDIDATES), default="OCE5")
    ap.add_argument("--nested", action="store_true", help="Use source-P0 inner LOBO selection; separate analysis, not fixed OCEE")
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    out = args.output_dir.resolve(); out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()): raise ValueError("Use an empty output directory to preserve previous runs")
    if args.feature_cache:
        rows = read_feature_cache(args.feature_cache)
        provenance = {"input": "saved deterministic feature cache", "sha256": hashlib.sha256(args.feature_cache.read_bytes()).hexdigest()}
    else:
        if args.paderborn_root:
            manifest = inventory_paderborn(args.paderborn_root.resolve())
            base = args.paderborn_root.resolve()
        else:
            with args.manifest.open(encoding="utf-8-sig", newline="") as f: manifest = list(csv.DictReader(f))
            base = args.manifest.resolve().parent
        rows = extract(manifest, base)
        write_csv(out / "features.csv", rows)
        provenance = {"input": "raw 64 kHz waveforms", "records": len(rows)}
    rp, ep, selection, inner, summary = run_lobo(rows, args.variant, args.nested)
    for name, data in [("recording_predictions", rp), ("entity_predictions", ep),
                       ("selection", selection), ("inner_selection_scores", inner)]:
        write_csv(out / (name + ".csv"), data)
    report = {"mode": "nested" if args.nested else args.variant, "provenance": provenance,
              "metric_scale": "fraction", "metrics": summary,
              "sklearn_version": __import__("sklearn").__version__, "numpy_version": np.__version__}
    (out / "run.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))

if __name__ == "__main__": main()
