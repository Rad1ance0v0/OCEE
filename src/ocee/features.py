"""Deterministic carrier-band and fault-order feature extraction."""
import math
import numpy as np
from scipy import signal

FS=64_000.0

PARENT_SUPPORT=196_608

CARRIER_BANDS=((500.0,3000.0),(3000.0,6000.0),(6000.0,10000.0))

FEATURES=(
    "ir_harmonic_db_med","or_harmonic_db_med",
    "ir_periodicity_med","or_periodicity_med",
    "ir_sideband_db_med","ir_harmonic_db_iqr","or_harmonic_db_iqr"
)

PB_BPFO_ORDER=76.35/25.0

PB_BPFI_ORDER=123.64/25.0

def center_segment(x,n=PARENT_SUPPORT):
    x=np.asarray(x,dtype=np.float64).reshape(-1)
    if len(x)<n: raise RuntimeError(f"HOLD_SHORT_SIGNAL {len(x)} < {n}")
    s=(len(x)-n)//2
    return x[s:s+n].copy()

def robust_norm(x):
    x=np.asarray(x,dtype=np.float64)
    med=float(np.median(x)); mad=float(np.median(np.abs(x-med)))
    scale=1.4826*mad if mad>1e-12 else float(np.std(x))
    if not np.isfinite(scale) or scale<=1e-12: raise RuntimeError("HOLD_BAD_ROBUST_SCALE")
    z=(x-med)/scale
    if not np.isfinite(z).all(): raise RuntimeError("HOLD_NONFINITE_ROBUST")
    return z

def _integer_shaft_mask(freq,shaft_hz,half_width_hz=0.5):
    max_h=int(np.ceil(freq.max()/shaft_hz));mask=np.zeros_like(freq,dtype=bool)
    for k in range(1,max_h+1): mask |= np.abs(freq-k*shaft_hz)<=half_width_hz
    return mask

def _peak_snr_db(freq,power,target_hz,shaft_hz):
    tol=max(1.0,0.02*target_hz)
    target=(np.abs(freq-target_hz)<=tol) & (~_integer_shaft_mask(freq,shaft_hz,0.5))
    local=np.abs(freq-target_hz)<=max(8.0,0.08*target_hz)
    bg=local & (~target) & (~_integer_shaft_mask(freq,shaft_hz,0.5))
    if not np.any(target) or np.sum(bg)<5: return float("nan")
    peak=float(np.max(power[target]));base=float(np.median(power[bg]));eps=np.finfo(float).tiny
    return 10.0*math.log10((peak+eps)/(base+eps))

def _specific_lag_corr(x,f_hz):
    x=np.asarray(x,dtype=float);x=x-np.mean(x);sd=np.std(x)
    if sd<=1e-12:return 0.0
    x=x/sd;lag=int(round(FS/f_hz))
    if lag<=0 or lag>=len(x)-10:return float("nan")
    return float(np.mean(x[:-lag]*x[lag:]))

def _sideband_score_db(freq,power,center_hz,shaft_hz):
    vals=[]
    for sb in (center_hz-shaft_hz,center_hz+shaft_hz):
        if sb>0: vals.append(_peak_snr_db(freq,power,sb,shaft_hz))
    vals=[v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")

def oce7_features_from_64k(x,shaft_hz,bpfo_order,bpfi_order):
    x=robust_norm(center_segment(x))
    bpfo_hz=float(bpfo_order)*float(shaft_hz)
    bpfi_hz=float(bpfi_order)*float(shaft_hz)
    band_rows=[]
    for low,high in CARRIER_BANDS:
        sos=signal.butter(4,[low/(FS/2),high/(FS/2)],btype="bandpass",output="sos")
        xb=signal.sosfiltfilt(sos,x)
        env=np.abs(signal.hilbert(xb));env=env-np.mean(env)
        spec=np.fft.rfft(env);freq=np.fft.rfftfreq(len(env),1.0/FS);power=np.abs(spec)**2
        keep=freq<=600.0;f=freq[keep];p=power[keep]
        or_h=np.nanmean([_peak_snr_db(f,p,k*bpfo_hz,shaft_hz) for k in (1,2,3)])
        ir_h=np.nanmean([_peak_snr_db(f,p,k*bpfi_hz,shaft_hz) for k in (1,2,3)])
        ir_sb=np.nanmean([_sideband_score_db(f,p,k*bpfi_hz,shaft_hz) for k in (1,2,3)])
        band_rows.append({
            "or_harmonic_db":float(or_h),"ir_harmonic_db":float(ir_h),
            "or_periodicity":_specific_lag_corr(env,bpfo_hz),
            "ir_periodicity":_specific_lag_corr(env,bpfi_hz),
            "ir_sideband_db":float(ir_sb),
        })
    def a(k):return np.asarray([r[k] for r in band_rows],dtype=float)
    out={}
    for key in ("or_harmonic_db","ir_harmonic_db","or_periodicity","ir_periodicity","ir_sideband_db"):
        v=a(key)
        out[f"{key}_med"]=float(np.nanmedian(v))
        out[f"{key}_iqr"]=float(np.nanpercentile(v,75)-np.nanpercentile(v,25))
    feat=np.asarray([out[k] for k in FEATURES],dtype=np.float64)
    if feat.shape!=(7,) or not np.isfinite(feat).all():
        raise RuntimeError(f"HOLD_OCE7_FEATURE {feat}")
    return feat

FEATURE_NAMES = ("H_IR", "H_OR", "R_IR", "R_OR", "S_IR", "Q_IR", "Q_OR")
OCEE_INDICES = (0, 1, 4, 5, 6)

def ocee_features(x, shaft_hz, bpfo_order=PB_BPFO_ORDER, bpfi_order=PB_BPFI_ORDER):
    """Return the five-dimensional H+S+Q vector from a >=3.072 s, 64 kHz signal.

    Callers must supply shaft/characteristic-order metadata. This function does
    not infer speed, resample waveforms, or fit to a target distribution.
    """
    if shaft_hz <= 0 or bpfo_order <= 0 or bpfi_order <= 0:
        raise ValueError("Kinematic metadata must be strictly positive")
    return oce7_features_from_64k(x, shaft_hz, bpfo_order, bpfi_order)[list(OCEE_INDICES)]
