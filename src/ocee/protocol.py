"""The Paderborn Artificial18 entity-disjoint evaluation protocol."""
from pathlib import Path
import csv
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score
from .features import FEATURE_NAMES

TRAIN_REPS = (1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13)
VAL_REPS = (14, 15, 16, 17)
TARGET_REPS = tuple(i for i in range(1, 21) if i != 2)
CONDITIONS = {"P0": ("N15_M07_F10", 25.), "P1": ("N09_M07_F10", 15.),
              "P2": ("N15_M01_F10", 25.), "P3": ("N15_M07_F04", 25.)}
BEARING_LABELS = {**{f"K00{i}": 0 for i in range(1, 7)},
                  **{b: 1 for b in ("KI01", "KI03", "KI05", "KI07", "KI08")},
                  **{b: 2 for b in ("KA01", "KA03", "KA05", "KA06", "KA07", "KA08", "KA09")}}
CANDIDATES = {"HARMONIC_CORE": (0, 1), "OCE5": (0, 1, 4, 5, 6),
              "PLUS_PERIODICITY": (0, 1, 2, 3, 4, 5, 6),
              "MINUS_S": (0, 1, 2, 3, 5, 6), "MINUS_Q": (0, 1, 2, 3, 4)}

def fit_lr(x, y):
    scaler = StandardScaler().fit(np.asarray(x, dtype=float))
    model = LogisticRegression(C=1., class_weight="balanced", solver="lbfgs",
                               max_iter=5000, random_state=0)
    model.fit(scaler.transform(x), np.asarray(y, dtype=int))
    if model.classes_.tolist() != [0, 1, 2]:
        raise ValueError("All three source classes are required")
    return scaler, model

def metrics(y, probabilities):
    pred = np.asarray(probabilities).argmax(axis=1)
    class_f1 = f1_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {"macro_f1": float(class_f1.mean()), "min_class_f1": float(class_f1.min()),
            "accuracy": float(accuracy_score(y, pred))}

def select_candidate(scores):
    # Same rounding and lexical tie-break as REVIEW_01.
    return sorted(scores, key=lambda r: (-round(r["macro_f1"], 10),
        -round(r["min_class_f1"], 10), -round(r["accuracy"], 10),
        len(CANDIDATES[r["candidate"]]), r["candidate"]))[0]["candidate"]

def read_feature_cache(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return validate_feature_rows(rows)

def validate_feature_rows(rows):
    expected = {(b, c, r) for b in BEARING_LABELS for c in CONDITIONS for r in TARGET_REPS}
    converted = []
    keys = []
    for row in rows:
        out = {"bearing": row["bearing"], "condition": row["condition"],
               "rep": int(row["rep"]), "y": int(row["y"])}
        out.update({name: float(row[name]) for name in FEATURE_NAMES})
        key = (out["bearing"], out["condition"], out["rep"])
        if out["bearing"] not in BEARING_LABELS or out["y"] != BEARING_LABELS[out["bearing"]]:
            raise ValueError(f"Invalid class/bearing mapping: {key}")
        if not np.isfinite([out[n] for n in FEATURE_NAMES]).all():
            raise ValueError(f"Nonfinite features: {key}")
        keys.append(key); converted.append(out)
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("Feature grid must contain exactly 18 bearings x 4 conditions x 19 recordings, with repetition 2 excluded")
    return sorted(converted, key=lambda r: (r["bearing"], r["condition"], r["rep"]))

def run_lobo(rows, variant="OCE5", nested=False):
    """Refit source scalers/LR; deterministic transforms may be cached in advance.

    Source/target access is enforced for fitting and nested selection. All 17
    source bearings supply only P0 train repetitions. Validation uses source P0
    repetitions 14--17 only; held-bearing P0--P3 never enter model selection.
    """
    rows = validate_feature_rows(rows)
    x = np.array([[r[n] for n in FEATURE_NAMES] for r in rows], dtype=float)
    y = np.array([r["y"] for r in rows]); bearing = np.array([r["bearing"] for r in rows])
    condition = np.array([r["condition"] for r in rows]); rep = np.array([r["rep"] for r in rows])
    recording_predictions, entity_predictions, selection, inner_scores = [], [], [], []
    for outer in BEARING_LABELS:
        sources = [b for b in BEARING_LABELS if b != outer]
        source_train = (condition == "P0") & (bearing != outer) & np.isin(rep, TRAIN_REPS)
        if source_train.sum() != 204:
            raise ValueError("Each source fold must have 204 training recordings")
        chosen = variant
        if nested:
            candidate_scores = []
            for candidate, idx in CANDIDATES.items():
                inner_probs, inner_y = [], []
                for inner in sources:
                    fit_mask = source_train & (bearing != inner)
                    val_mask = (bearing == inner) & (condition == "P0") & np.isin(rep, VAL_REPS)
                    if fit_mask.sum() != 192 or val_mask.sum() != 4:
                        raise ValueError("Incorrect inner source split")
                    scaler, model = fit_lr(x[fit_mask][:, idx], y[fit_mask])
                    inner_probs.append(model.predict_proba(scaler.transform(x[val_mask][:, idx])).mean(axis=0))
                    inner_y.append(BEARING_LABELS[inner])
                score = {"outer_held": outer, "candidate": candidate, **metrics(inner_y, inner_probs)}
                candidate_scores.append(score); inner_scores.append(score)
            chosen = select_candidate(candidate_scores)
        selection.append({"outer_held": outer, "candidate": chosen})
        idx = CANDIDATES[chosen]
        scaler, model = fit_lr(x[source_train][:, idx], y[source_train])
        for cond in CONDITIONS:
            mask = (bearing == outer) & (condition == cond)
            probabilities = model.predict_proba(scaler.transform(x[mask][:, idx]))
            p = probabilities.mean(axis=0)
            entity_predictions.append({"bearing": outer, "condition": cond, "y": BEARING_LABELS[outer],
                                       "p_H": p[0], "p_IR": p[1], "p_OR": p[2]})
            for record_index, prob in zip(np.flatnonzero(mask), probabilities):
                recording_predictions.append({"bearing": outer, "condition": cond,
                    "rep": int(rep[record_index]), "y": int(y[record_index]),
                    "p_H": prob[0], "p_IR": prob[1], "p_OR": prob[2]})
    summary = {}
    for cond in CONDITIONS:
        subset = [r for r in entity_predictions if r["condition"] == cond]
        summary[cond] = metrics([r["y"] for r in subset], [[r[k] for k in ("p_H", "p_IR", "p_OR")] for r in subset])["macro_f1"]
    summary["Mean"] = float(np.mean(list(summary.values())))
    return recording_predictions, entity_predictions, selection, inner_scores, summary
