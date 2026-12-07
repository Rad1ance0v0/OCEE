"""Full-recording spectral features for the 17-bearing coordinate-control probe."""
import math
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import loadmat

FS = 64000.0
CONDITIONS = {"P0": {"stem":"N15_M07_F10", "shaft_hz":25.0}, "P1": {"stem":"N09_M07_F10", "shaft_hz":15.0}}
BPFO_ORDER = 76.35 / 25.0
BPFI_ORDER = 123.64 / 25.0
PSEUDO_BPFO_ORDER = BPFO_ORDER + 0.37
PSEUDO_BPFI_ORDER = BPFI_ORDER + 0.37
CARRIER_BANDS = [(500.0, 3000.0), (3000.0, 6000.0), (6000.0, 10000.0)]
MODES = ("true_order", "frozen_p0_hz", "pseudo_order")
BEARINGS = ("K001", "K002", "K003", "K004", "K005", "K006", "KI04", "KI14", "KI16", "KI17", "KI18", "KI21", "KA04", "KA15", "KA16", "KA22", "KA30")
FEATURES = ("ir_harmonic_db_med", "or_harmonic_db_med", "ir_periodicity_med", "or_periodicity_med", "ir_sideband_db_med", "ir_harmonic_db_iqr", "or_harmonic_db_iqr")

def load_vibration(path: Path) -> np.ndarray:
    m = loadmat(path)
    key = path.stem
    if key not in m:
        raise KeyError(f"{path}: variable {key!r} missing")
    data = m[key]
    temp = {k: data[k][0, 0] for k in data.dtype.names}
    x = np.asarray(temp["Y"][0, 6]["Data"][0], dtype=np.float64).squeeze()
    return x.reshape(-1)


def _integer_shaft_mask(freq: np.ndarray, shaft_hz: float, half_width_hz: float = 0.5):
    max_h = int(np.ceil(freq.max() / shaft_hz))
    mask = np.zeros_like(freq, dtype=bool)
    for k in range(1, max_h + 1):
        mask |= np.abs(freq - k * shaft_hz) <= half_width_hz
    return mask


def _peak_snr_db(
    freq: np.ndarray,
    power: np.ndarray,
    target_hz: float,
    shaft_hz: float,
) -> float:
    tol = max(1.0, 0.02 * target_hz)
    target = np.abs(freq - target_hz) <= tol
    target &= ~_integer_shaft_mask(freq, shaft_hz, 0.5)

    local = np.abs(freq - target_hz) <= max(8.0, 0.08 * target_hz)
    bg = local & ~target & ~_integer_shaft_mask(freq, shaft_hz, 0.5)

    if not np.any(target) or np.sum(bg) < 5:
        return float("nan")

    peak = float(np.max(power[target]))
    base = float(np.median(power[bg]))
    eps = np.finfo(float).tiny
    return 10.0 * math.log10((peak + eps) / (base + eps))


def _specific_lag_corr(x: np.ndarray, f_hz: float) -> float:
    x = np.asarray(x, dtype=float)
    x = x - np.mean(x)
    sd = np.std(x)
    if sd <= 1e-12:
        return 0.0
    x = x / sd
    lag = int(round(FS / f_hz))
    if lag <= 0 or lag >= len(x) - 10:
        return float("nan")
    return float(np.mean(x[:-lag] * x[lag:]))


def _sideband_score_db(
    freq: np.ndarray,
    power: np.ndarray,
    center_hz: float,
    shaft_hz: float,
) -> float:
    vals = []
    for sb in (center_hz - shaft_hz, center_hz + shaft_hz):
        if sb > 0:
            vals.append(_peak_snr_db(freq, power, sb, shaft_hz))
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def target_frequencies(mode: str, condition: str) -> tuple[float, float, float]:
    true_shaft = CONDITIONS[condition]["shaft_hz"]

    if mode == "true_order":
        shaft = true_shaft
        bpfo = BPFO_ORDER * true_shaft
        bpfi = BPFI_ORDER * true_shaft
    elif mode == "frozen_p0_hz":
        shaft = 25.0
        bpfo = 76.35
        bpfi = 123.64
    elif mode == "pseudo_order":
        shaft = true_shaft
        bpfo = PSEUDO_BPFO_ORDER * true_shaft
        bpfi = PSEUDO_BPFI_ORDER * true_shaft
    else:
        raise ValueError(mode)

    return shaft, bpfo, bpfi


def extract_features(x: np.ndarray, condition: str, mode: str) -> dict:
    shaft_hz, bpfo_hz, bpfi_hz = target_frequencies(mode, condition)

    med = np.median(x)
    mad = np.median(np.abs(x - med))
    scale = 1.4826 * mad if mad > 1e-12 else np.std(x)
    if scale <= 1e-12:
        scale = 1.0
    x = (x - med) / scale

    band_rows = []
    for low, high in CARRIER_BANDS:
        sos = signal.butter(
            4,
            [low / (FS / 2), high / (FS / 2)],
            btype="bandpass",
            output="sos",
        )
        xb = signal.sosfiltfilt(sos, x)
        env = np.abs(signal.hilbert(xb))
        env = env - np.mean(env)

        spec = np.fft.rfft(env)
        freq = np.fft.rfftfreq(len(env), 1.0 / FS)
        power = np.abs(spec) ** 2

        keep = freq <= 600.0
        f = freq[keep]
        p = power[keep]

        or_h = np.nanmean([
            _peak_snr_db(f, p, k * bpfo_hz, shaft_hz)
            for k in (1, 2, 3)
        ])
        ir_h = np.nanmean([
            _peak_snr_db(f, p, k * bpfi_hz, shaft_hz)
            for k in (1, 2, 3)
        ])
        ir_sb = np.nanmean([
            _sideband_score_db(f, p, k * bpfi_hz, shaft_hz)
            for k in (1, 2, 3)
        ])

        band_rows.append(
            {
                "or_harmonic_db": float(or_h),
                "ir_harmonic_db": float(ir_h),
                "or_periodicity": _specific_lag_corr(env, bpfo_hz),
                "ir_periodicity": _specific_lag_corr(env, bpfi_hz),
                "ir_sideband_db": float(ir_sb),
            }
        )

    def a(key):
        return np.asarray([r[key] for r in band_rows], dtype=float)

    out = {}
    for key in [
        "or_harmonic_db",
        "ir_harmonic_db",
        "or_periodicity",
        "ir_periodicity",
        "ir_sideband_db",
    ]:
        v = a(key)
        out[f"{key}_med"] = float(np.nanmedian(v))
        out[f"{key}_iqr"] = float(
            np.nanpercentile(v, 75) - np.nanpercentile(v, 25)
        )
    return out
