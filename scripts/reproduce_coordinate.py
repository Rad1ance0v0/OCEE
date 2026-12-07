"""Fit and score the P0-to-P1 coordinate controls in Section 3.4."""
import argparse
import hashlib
import json
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from ocee.coordinate_probe import BEARINGS, CONDITIONS, FEATURES, MODES, extract_features, load_vibration

INPUTS = ROOT / 'artifacts/coordinate_probe'
KEYS = ['bearing', 'condition', 'mode', 'repetition']


def read_waveforms(root):
    """Extract the three coordinate views from each intact 64 kHz recording."""
    records = []
    for bearing, (condition, metadata) in product(BEARINGS, CONDITIONS.items()):
        stem = f"{metadata['stem']}_{bearing}"
        paths = sorted(root.rglob(f'{stem}_*.mat'))
        if len(paths) != 20 or {p.stem for p in paths} != {f'{stem}_{i}' for i in range(1, 21)}:
            raise ValueError(f'Expected 20 unique recordings for {stem} under {root}')
        for path in paths:
            vibration = load_vibration(path)
            for mode in MODES:
                values = extract_features(vibration, condition, mode)
                row = dict(bearing=bearing, condition=condition, mode=mode, repetition=int(path.stem.split('_')[-1]))
                records.append({**row, **{col: values[col] for col in FEATURES}})
    return pd.DataFrame(records)


def score(features, splits):
    grid = set(product(BEARINGS, CONDITIONS, MODES, range(1, 21)))
    if len(features) != len(grid) or set(features[KEYS].itertuples(index=False, name=None)) != grid:
        raise ValueError('Expected the complete 17-bearing × 2-condition × 3-mode × 20-recording grid')
    if not np.isfinite(features[list(FEATURES)].to_numpy(dtype=float)).all():
        raise ValueError('Coordinate descriptors must be finite')
    if set(splits.run) != set(range(5, 105)):
        raise ValueError('Expected split IDs 005–104')
    results = []
    for run, group in splits.groupby('run'):
        held = set(group.held_bearing)
        if len(group) != 6 or len(held) != 6 or not held.issubset(BEARINGS):
            raise ValueError(f'Invalid held-bearing list for split {run}')
        for mode in MODES:
            selected = features[features['mode'].eq(mode)]
            train = selected[selected.condition.eq('P0') & ~selected.bearing.isin(held)]
            test = selected[selected.condition.eq('P1') & selected.bearing.isin(held)]
            scaler = StandardScaler().fit(train[list(FEATURES)])
            x_train = scaler.transform(train[list(FEATURES)])
            x_test = scaler.transform(test[list(FEATURES)])
            head_auc = []
            for head, prefix in enumerate(('KI', 'KA')):
                y_train = train.bearing.str.startswith(prefix).astype(int)
                y_test = test.bearing.str.startswith(prefix).astype(int)
                clf = LogisticRegression(C=1.0, class_weight='balanced', max_iter=5000, random_state=20260830 + head)
                clf.fit(x_train, y_train)
                head_auc.append(roc_auc_score(y_test, clf.predict_proba(x_test)[:, 1]))
            results.append({'run': int(run), 'mode': mode, 'macro_auroc_percent': 100 * float(np.mean(head_auc))})
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paderborn-root', type=Path, help='Extract from the original 64 kHz MAT recordings instead of using the feature cache')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/coordinate_probe')
    args = parser.parse_args()
    manifest = json.loads((INPUTS / 'provenance.json').read_text(encoding='utf-8'))
    needed = ['splits.csv'] if args.paderborn_root else ['splits.csv', 'features.csv']
    for name in needed:
        if hashlib.sha256((INPUTS / name).read_bytes()).hexdigest() != manifest['files'][name]:
            raise ValueError(f'Input checksum mismatch for {name}')
    features = read_waveforms(args.paderborn_root) if args.paderborn_root else pd.read_csv(INPUTS / 'features.csv')
    rows = score(features, pd.read_csv(INPUTS / 'splits.csv'))
    means = rows.groupby('mode').macro_auroc_percent.mean().to_dict()
    expected = {'true_order': 94.01, 'frozen_p0_hz': 62.67, 'pseudo_order': 56.35}
    match = {k: round(v, 2) for k, v in means.items()} == expected
    result = {'splits': 100, 'macro_auroc_percent': means, 'matches_paper_at_printed_precision': match}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.output_dir / 'per_split.csv', index=False)
    (args.output_dir / 'summary.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))
    return 0 if match else 1


if __name__ == '__main__':
    raise SystemExit(main())
