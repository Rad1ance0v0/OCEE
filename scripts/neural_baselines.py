import sys; sys.dont_write_bytecode = True
"""Reproduce the neural baselines analysis."""

from run_ocee import inventory_paderborn
from neural_scores import _build_e5_results_and_paired
from angular_inputs import angular_envelope_spectra, PADERBORN_BSF_ORDER, balanced_sampler, softmax_np
import argparse
import copy
import csv
import math
import json
from collections import Counter
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import signal
from scipy.io import loadmat
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_io as loader
from paired_evidence import (
    CONDITIONS,
    compute_method_and_draws,
    compute_paired,
)

SEEDS_DEFAULT: list[int] = [42, 2024, 2026]
PAPER_OCEE_MEAN_PERCENT = 88.43559218559217
PAPER_H_MEAN_PERCENT = 80.58658933658934

SES_CACHE_NAME = "analysis_cache_E5_ses.npz"
OSC_CACHE_NAME = "analysis_cache_E5_osc.npz"
PRED_CSV_NAME = "analysis_E5_entity_predictions.csv"
LOG_CSV_NAME = "analysis_E5_training_log.csv"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def _load_paderborn_waveform(path: Path, key: str = "paderborn") -> np.ndarray:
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
        raise ValueError(f"Unsupported waveform suffix: {path}")
    if x.ndim != 1:
        raise ValueError(f"Expected 1D vibration signal, got shape {x.shape}")
    return x




# =============================================================================
# §7.1 SES-CNN (PM) [15]: Deterministic Standardized Envelope Spectrum + 2D CNN
# =============================================================================

def build_ses_kurtogram_candidates(fs: float = 64000.0) -> list[tuple[float, float, np.ndarray]]:
    """Candidate bands B = {[a, a+W] : W in {4000,2000,1000}, a = 500 + k*W/2 <= 20000 - W}.

    Sorted by (a, W) ascending so strict '>' breaks ties by smaller a, then smaller W.
    """
    raw: list[tuple[float, float]] = []
    for w in (4000.0, 2000.0, 1000.0):
        step = w / 2.0
        k = 0
        while True:
            a = 500.0 + k * step
            if a + w > 20000.0 + 1e-9:
                break
            raw.append((a, w))
            k += 1
    raw.sort(key=lambda pair: (pair[0], pair[1]))
    nyq = fs / 2.0
    return [
        (a, w, signal.butter(4, [a / nyq, (a + w) / nyq], btype="bandpass", output="sos"))
        for a, w in raw
    ]


def build_ses_order_rows(bpfo_order: float, bpfi_order: float, bsf_order: float) -> list[tuple[float, str, int]]:
    """15 harmonic order rows (SHAFT, FTF, BSF, BPFO, BPFI x k=1,2,3) sorted ascending by k*c."""
    base_orders = [
        ("SHAFT", 1.0),
        ("FTF", float(bpfo_order) / 8.0),
        ("BSF", float(bsf_order)),
        ("BPFO", float(bpfo_order)),
        ("BPFI", float(bpfi_order)),
    ]
    rows = [(k * c, name, k) for name, c in base_orders for k in (1, 2, 3)]
    rows.sort(key=lambda t: t[0])
    assert len(rows) == 15
    return rows


def ses_image(
    x: np.ndarray,
    shaft_hz: float,
    features_mod,
    bsf_order: float,
    candidates: list[tuple[float, float, np.ndarray]] | None = None,
    order_rows: list[tuple[float, str, int]] | None = None,
) -> tuple[np.ndarray, float, float, float]:
    """Compute deterministic float32[15, 64] SES image + selected (a, W, K)."""
    fs = float(features_mod.FS)
    parent = features_mod.robust_norm(features_mod.center_segment(x))
    if candidates is None:
        candidates = build_ses_kurtogram_candidates(fs)
    if order_rows is None:
        order_rows = build_ses_order_rows(features_mod.PB_BPFO_ORDER, features_mod.PB_BPFI_ORDER, bsf_order)

    eps = np.finfo(float).tiny
    best_k = -float("inf")
    best_a, best_w = 0.0, 0.0
    best_analytic: np.ndarray | None = None

    for a, w, sos in candidates:
        xb = signal.sosfiltfilt(sos, parent)
        c_sig = signal.hilbert(xb)
        abs2 = np.abs(c_sig) ** 2
        m2 = float(np.mean(abs2))
        m4 = float(np.mean(abs2 * abs2))
        kurt = (m4 / (m2 * m2 + eps)) - 2.0
        # Candidates are pre-sorted by (a, W) ascending -> strict '>' enforces tie-break by smaller a, then W
        if kurt > best_k:
            best_k = float(kurt)
            best_a = float(a)
            best_w = float(w)
            best_analytic = c_sig

    assert best_analytic is not None
    env = np.abs(best_analytic)
    env = env - np.mean(env)
    n_pts = len(env)
    amp = np.abs(np.fft.rfft(env)) / float(n_pts)
    freq = np.fft.rfftfreq(n_pts, 1.0 / fs)

    u = np.linspace(-0.2, 0.2, 64, dtype=np.float64)
    img = np.empty((15, 64), dtype=np.float64)
    for row_i, (ord_val, _, _) in enumerate(order_rows):
        f0 = ord_val * float(shaft_hz)
        f_grid = f0 * (1.0 + u)
        img[row_i] = np.interp(f_grid, freq, amp)

    ref_mask = (freq >= 0.5 * float(shaft_hz)) & (freq <= 600.0)
    med_ref = float(np.median(amp[ref_mask]))
    img = np.log1p(img / (med_ref + eps))
    mn, mx = float(img.min()), float(img.max())
    if mx > mn:
        img = (img - mn) / (mx - mn)
    else:
        img = np.zeros_like(img)

    out = img.astype(np.float32)
    if out.shape != (15, 64) or not np.all(np.isfinite(out)):
        raise RuntimeError(f"HOLD_SES_IMAGE shape={out.shape}")
    return out, best_a, best_w, best_k


class SESCNN(nn.Module):
    """Frozen 2D CNN architecture for SES-CNN (PM)."""

    def __init__(self, n_classes: int = 3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((1, 2)),  # 15x64 -> 15x32
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((1, 2)),  # -> 15x16
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 2)),  # -> 7x8
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 8, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


# =============================================================================
# §7.2 OSC-SDG (PM) [16]: CASCM + 1D CNN Backbone + UAIMS + UACM
# =============================================================================

def cascm_order_spectra(
    x: np.ndarray,
    shaft_hz: float,
    features_mod,
    angular_envelope_spectra_fn,
) -> np.ndarray:
    """Compute deterministic CASCM (PM) window-level corrected order spectra [n_win, 1024]."""
    parent = features_mod.robust_norm(features_mod.center_segment(x))
    rpm = 60.0 * float(shaft_hz)
    w_full = angular_envelope_spectra_fn(parent, rpm)  # [n_win, 2048]
    expected_wins = 37 if abs(rpm - 1500.0) < 1e-6 else (7 if abs(rpm - 900.0) < 1e-6 else None)
    if expected_wins is not None and w_full.shape[0] != expected_wins:
        raise RuntimeError(f"HOLD_OSC_WINDOWS rpm={rpm}: got {w_full.shape[0]}, expected {expected_wins}")
    if w_full.shape[1] < 1024:
        raise RuntimeError(f"HOLD_OSC_BINS {w_full.shape}")

    w1024 = w_full[:, :1024].astype(np.float64)
    eps = np.finfo(float).tiny
    med = np.median(w1024[:, 1:1024], axis=1, keepdims=True)
    s = np.log1p(w1024 / (med + eps))
    s[:, 0] = 0.0
    out = s.astype(np.float32)
    if not np.all(np.isfinite(out)):
        raise RuntimeError("HOLD_NONFINITE_CASCM")
    return out


class OSCSDGNet(nn.Module):
    """Frozen 1D CNN backbone f + linear head g + L2-normalized projection head h."""

    def __init__(self, n_classes: int = 3) -> None:
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=15, padding=7),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=9, padding=4),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.g = nn.Linear(128, n_classes)
        self.h = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 64),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.f(x)

    def project(self, z: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.h(z), p=2, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Inference path: g(f(x)) only (no mixup or projection head)."""
        return self.g(self.f(x))


def _normalized_entropy(logits: torch.Tensor) -> torch.Tensor:
    probs = F.softmax(logits.detach(), dim=1).clamp_min(1e-12)
    ent = -(probs * probs.log()).sum(dim=1) / math.log(3.0)
    return ent.clamp(0.0, 1.0)


def _uaims_mixup(
    x: torch.Tensor,
    y: torch.Tensor,
    u: torch.Tensor,
) -> torch.Tensor:
    """Uncertainty-Aware Intra-class Mixup (UAIMS)."""
    bsz = x.shape[0]
    y_cpu = y.detach().cpu().tolist()
    partner_idx = list(range(bsz))
    by_class: dict[int, list[int]] = {}
    for idx, cls in enumerate(y_cpu):
        by_class.setdefault(cls, []).append(idx)
    for idx, cls in enumerate(y_cpu):
        peers = [j for j in by_class[cls] if j != idx]
        if peers:
            pick = int(torch.randint(0, len(peers), (1,)).item())
            partner_idx[idx] = peers[pick]
        else:
            partner_idx[idx] = idx
    p_tensor = torch.tensor(partner_idx, dtype=torch.long, device=x.device)
    beta = torch.rand(bsz, device=x.device) * 0.5  # U(0, 0.5)
    lam = (1.0 - u * beta).view(bsz, 1, 1)
    return lam * x + (1.0 - lam) * x[p_tensor]


def _uacm_loss(
    emb_x: torch.Tensor,
    emb_tilde: torch.Tensor,
    y: torch.Tensor,
    u_x: torch.Tensor,
    u_tilde: torch.Tensor,
) -> torch.Tensor:
    """Uncertainty-Aware Supervised Contrastive Loss (UACM).

    Each anchor in the 2B view {x_i, x_tilde_i} uses its own detached normalized
    predictive entropy u_a: tau_a = 0.1 * (1 + u_a), w_a = 1 + u_a.
    """
    bsz2 = 2 * y.shape[0]
    emb = torch.cat([emb_x, emb_tilde], dim=0)  # (2B, 64), L2-normalized
    y2 = torch.cat([y, y], dim=0)  # (2B,)
    u2 = torch.cat([u_x, u_tilde], dim=0).detach()  # (2B,)

    sim = torch.matmul(emb, emb.T)  # (2B, 2B) cosine similarity
    tau = (0.1 * (1.0 + u2)).unsqueeze(1)  # (2B, 1)
    weights = 1.0 + u2  # (2B,)

    self_mask = torch.eye(bsz2, dtype=torch.bool, device=emb.device)
    logits = (sim / tau).masked_fill(self_mask, float("-inf"))
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)

    pos_mask = (y2.unsqueeze(0) == y2.unsqueeze(1)) & (~self_mask)
    pos_counts = pos_mask.sum(dim=1).clamp_min(1).float()
    log_prob_pos = log_prob.masked_fill(~pos_mask, 0.0).sum(dim=1)
    ell = -(log_prob_pos / pos_counts)
    return (weights * ell).sum() / weights.sum()


# =============================================================================
# Datasets, Deterministic Caching, Training & Protocol-Matched Evaluation
# =============================================================================

class _TensorDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
        self.x = torch.as_tensor(x, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return self.x[idx], self.y[idx]


@torch.no_grad()
def _predict_probs(model: nn.Module, x: np.ndarray, batch_size: int, device: torch.device, softmax_np_fn) -> np.ndarray:
    model.eval()
    outs = []
    n = len(x)
    for start in range(0, n, batch_size):
        xb = torch.as_tensor(x[start:start + batch_size], dtype=torch.float32, device=device)
        outs.append(model(xb).cpu().numpy())
    return softmax_np_fn(np.concatenate(outs, axis=0))


def _recording_macro_f1(probs: np.ndarray, rec_ids: np.ndarray, y: np.ndarray) -> float:
    """Aggregate window/view probabilities by recording ID, then compute 3-class macro-F1."""
    uniq_rids = np.unique(rec_ids)
    rec_y = np.empty(len(uniq_rids), dtype=int)
    rec_pred = np.empty(len(uniq_rids), dtype=int)
    for i, rid in enumerate(uniq_rids):
        m = rec_ids == rid
        ys = np.unique(y[m])
        if len(ys) != 1:
            raise RuntimeError(f"HOLD_RECORD_LABEL_MIX rec_id={rid}")
        rec_y[i] = int(ys[0])
        rec_pred[i] = int(np.argmax(probs[m].mean(axis=0)))
    return float(f1_score(rec_y, rec_pred, labels=[0, 1, 2], average="macro", zero_division=0))


def _aggregate_to_entity_probs(
    probs: np.ndarray,
    rec_ids: np.ndarray,
    expected_reps: int = 19,
) -> np.ndarray:
    """Window/view probs -> mean per recording -> mean across 19 recordings -> (3,)."""
    uniq_rids = np.unique(rec_ids)
    if len(uniq_rids) != expected_reps:
        raise RuntimeError(f"Expected {expected_reps} unique recordings per target condition, got {len(uniq_rids)}")
    rec_probs = np.stack([probs[rec_ids == rid].mean(axis=0) for rid in uniq_rids], axis=0)
    return rec_probs.mean(axis=0)


def train_ses_fold(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    rid_val: np.ndarray,
    seed: int,
    device: torch.device,
    balanced_sampler_fn,
    softmax_np_fn,
    epochs: int = 100,
    draws_per_epoch: int = 384,
    batch_size: int = 64,
    val_every: int = 5,
    patience: int = 3,
    verbose: bool = False,
) -> tuple[SESCNN, dict[str, Any]]:
    set_seed(seed)
    model = SESCNN(n_classes=3).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sampler = balanced_sampler_fn(y_tr, draws_per_epoch, seed)
    dl = DataLoader(
        _TensorDataset(x_tr[:, None, :, :], y_tr),
        batch_size=batch_size,
        sampler=sampler,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    x_val_4d = x_val[:, None, :, :]
    best_state = None
    best_score = -1.0
    best_epoch = 0
    bad = 0
    hist = []

    for ep in range(1, epochs + 1):
        model.train()
        losses = []
        for xb, yb in dl:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yb)
            if not torch.isfinite(loss):
                raise RuntimeError(f"HOLD_NONFINITE_LOSS SES-CNN ep={ep}")
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))

        if ep != 1 and (ep % val_every != 0) and ep != epochs:
            continue
        vp = _predict_probs(model, x_val_4d, batch_size, device, softmax_np_fn)
        score = _recording_macro_f1(vp, rid_val, y_val)
        hist.append({"epoch": ep, "loss": float(np.mean(losses)), "val_rec_macro_f1": score})
        if verbose:
            print(f"    [SES val ep={ep:03d}] loss={hist[-1]['loss']:.4f} rec_F1={100.0 * score:.2f}%", flush=True)
        if score > best_score + 1e-9:
            best_score = score
            best_epoch = ep
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    return model, {
        "best_epoch": int(best_epoch),
        "best_source_val_recording_macro_f1": float(best_score),
        "n_params": count_params(model),
        "history": hist,
    }


def train_osc_fold(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    rid_val: np.ndarray,
    seed: int,
    device: torch.device,
    balanced_sampler_fn,
    softmax_np_fn,
    epochs: int = 60,
    draws_per_epoch: int = 1536,
    batch_size: int = 64,
    val_every: int = 5,
    patience: int = 3,
    verbose: bool = False,
) -> tuple[OSCSDGNet, dict[str, Any]]:
    set_seed(seed)
    model = OSCSDGNet(n_classes=3).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sampler = balanced_sampler_fn(y_tr, draws_per_epoch, seed)
    dl = DataLoader(
        _TensorDataset(x_tr[:, None, :], y_tr),
        batch_size=batch_size,
        sampler=sampler,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    x_val_3d = x_val[:, None, :]
    best_state = None
    best_score = -1.0
    best_epoch = 0
    bad = 0
    hist = []

    for ep in range(1, epochs + 1):
        model.train()
        losses = []
        for xb, yb in dl:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)

            # Single forward pass on x for both logits and detached entropy u_x (avoids double BN stat update)
            z_x = model.encode(xb)
            logits_x = model.g(z_x)
            u_x = _normalized_entropy(logits_x)

            x_tilde = _uaims_mixup(xb, yb, u_x)
            z_tilde = model.encode(x_tilde)
            logits_tilde = model.g(z_tilde)
            u_tilde = _normalized_entropy(logits_tilde)

            emb_x = model.project(z_x)
            emb_tilde = model.project(z_tilde)
            l_con = _uacm_loss(emb_x, emb_tilde, yb, u_x, u_tilde)
            loss = 0.5 * (F.cross_entropy(logits_x, yb) + F.cross_entropy(logits_tilde, yb)) + 0.5 * l_con
            if not torch.isfinite(loss):
                raise RuntimeError(f"HOLD_NONFINITE_LOSS OSC-SDG ep={ep}")
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))

        if ep != 1 and (ep % val_every != 0) and ep != epochs:
            continue
        vp = _predict_probs(model, x_val_3d, batch_size, device, softmax_np_fn)
        score = _recording_macro_f1(vp, rid_val, y_val)
        hist.append({"epoch": ep, "loss": float(np.mean(losses)), "val_rec_macro_f1": score})
        if verbose:
            print(f"    [OSC val ep={ep:03d}] loss={hist[-1]['loss']:.4f} rec_F1={100.0 * score:.2f}%", flush=True)
        if score > best_score + 1e-9:
            best_score = score
            best_epoch = ep
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    return model, {
        "best_epoch": int(best_epoch),
        "best_source_val_recording_macro_f1": float(best_score),
        "n_params": count_params(model),
        "history": hist,
    }


def precompute_caches(
    data_root: Path,
    features_mod,
    protocol,
    helpers: dict[str, Any],
    build_ses: bool,
    build_osc: bool,
    force: bool = False,
) -> None:
    ses_path = loader.OUTPUT / SES_CACHE_NAME
    osc_path = loader.OUTPUT / OSC_CACHE_NAME
    need_ses = build_ses and (force or not ses_path.exists())
    need_osc = build_osc and (force or not osc_path.exists())
    if not need_ses and not need_osc:
        print("[E5 CACHE] Both requested deterministic caches already exist; skipping precompute.")
        return

    t0 = time.perf_counter()
    manifest = helpers["inventory_paderborn"](data_root.expanduser().resolve())
    assert len(manifest) == 1368, f"Expected 1368 Paderborn records, got {len(manifest)}"

    candidates = build_ses_kurtogram_candidates(float(features_mod.FS)) if need_ses else None
    order_rows = (
        build_ses_order_rows(features_mod.PB_BPFO_ORDER, features_mod.PB_BPFI_ORDER, helpers["PADERBORN_BSF_ORDER"])
        if need_ses
        else None
    )

    ses_imgs, ses_a, ses_w, ses_k = [], [], [], []
    ses_b, ses_c, ses_rep, ses_y, ses_rid = [], [], [], [], []

    osc_chunks, osc_b, osc_c, osc_rep, osc_y, osc_rid = [], [], [], [], [], []

    for rec_idx, rec in enumerate(manifest):
        x = _load_paderborn_waveform(Path(rec["path"]), rec.get("key", "paderborn"))
        shaft_hz = float(rec["shaft_hz"])

        if need_ses:
            img, a_sel, w_sel, k_sel = ses_image(
                x, shaft_hz, features_mod, helpers["PADERBORN_BSF_ORDER"], candidates, order_rows
            )
            ses_imgs.append(img)
            ses_a.append(a_sel)
            ses_w.append(w_sel)
            ses_k.append(k_sel)
            ses_b.append(rec["bearing"])
            ses_c.append(rec["condition"])
            ses_rep.append(int(rec["rep"]))
            ses_y.append(int(rec["y"]))
            ses_rid.append(rec_idx)

        if need_osc:
            spec = cascm_order_spectra(x, shaft_hz, features_mod, helpers["angular_envelope_spectra"])
            nw = spec.shape[0]
            osc_chunks.append(spec)
            osc_b.extend([rec["bearing"]] * nw)
            osc_c.extend([rec["condition"]] * nw)
            osc_rep.extend([int(rec["rep"])] * nw)
            osc_y.extend([int(rec["y"])] * nw)
            osc_rid.extend([rec_idx] * nw)

        if (rec_idx + 1) % 100 == 0 or (rec_idx + 1) == len(manifest):
            print(f"[E5 CACHE] Processed {rec_idx + 1}/{len(manifest)} recordings ({time.perf_counter() - t0:.1f}s)", flush=True)

    if need_ses:
        x_ses = np.stack(ses_imgs, axis=0).astype(np.float32)
        assert x_ses.shape == (1368, 15, 64) and np.all(np.isfinite(x_ses))
        np.savez(
            ses_path,
            X=x_ses,
            bearing=np.asarray(ses_b),
            condition=np.asarray(ses_c),
            rep=np.asarray(ses_rep, dtype=np.int32),
            y=np.asarray(ses_y, dtype=np.int64),
            rec_id=np.asarray(ses_rid, dtype=np.int32),
            band_a=np.asarray(ses_a, dtype=np.float32),
            band_w=np.asarray(ses_w, dtype=np.float32),
            kurtosis=np.asarray(ses_k, dtype=np.float32),
        )
        loader.write_json(ses_path.name + ".identity.json", loader.cache_identity(ses_path, __file__, manifest))
        print(f"[E5 CACHE] Saved {ses_path.name} shape={x_ses.shape} sha256={loader.sha256_file(ses_path)[:16]}")

    if need_osc:
        x_osc = np.concatenate(osc_chunks, axis=0).astype(np.float32)
        expected_n_win = 18 * 19 * (3 * 37 + 7)  # 40,356
        assert x_osc.shape == (expected_n_win, 1024) and np.all(np.isfinite(x_osc))
        assert np.all(x_osc[:, 0] == 0.0)
        np.savez(
            osc_path,
            X=x_osc,
            bearing=np.asarray(osc_b),
            condition=np.asarray(osc_c),
            rep=np.asarray(osc_rep, dtype=np.int32),
            y=np.asarray(osc_y, dtype=np.int64),
            rec_id=np.asarray(osc_rid, dtype=np.int32),
        )
        loader.write_json(osc_path.name + ".identity.json", loader.cache_identity(osc_path, __file__, manifest))
        print(f"[E5 CACHE] Saved {osc_path.name} shape={x_osc.shape} sha256={loader.sha256_file(osc_path)[:16]}")


def _load_existing_csv(name: str) -> list[dict[str, Any]]:
    p = loader.OUTPUT / name
    if not p.exists():
        return []
    with p.open("r", encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))






def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", "--paderborn-root", dest="data_root", type=Path, default=None,
                    help="Root folder containing extracted Paderborn .mat recordings")
    ap.add_argument("--method", choices=["all", "ses", "osc"], default="all")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS_DEFAULT))
    ap.add_argument("--device", default="auto", help="auto | cuda | cpu")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--precompute-only", action="store_true",
                    help="Only compute and verify deterministic SES/OSC .npz caches")
    ap.add_argument("--force-precompute", action="store_true",
                    help="Overwrite existing .npz caches from raw waveforms")
    ap.add_argument("--dry-run-fold0", action="store_true",
                    help="1-fold smoke (default outer=KA01, seed=42)")
    ap.add_argument("--dry-run-bearing", default="KA01", help="Held bearing for --dry-run-fold0 (default: KA01)")
    ap.add_argument("--resume", action="store_true",
                    help="Resume from completed (method, seed, fold) entries in existing E5 CSVs")
    args = ap.parse_args()

    if args.batch_size != 64 or len(set(args.seeds)) != len(args.seeds) or not set(args.seeds) <= set(SEEDS_DEFAULT):
        ap.error("Formal and partial folds require batch size 64 and unique preregistered seeds")


    t0 = time.perf_counter()
    loader.reset_recorded_inputs()
    features_mod, protocol = (loader.features, loader.protocol)
    rt = loader.reproduce_tables
    helpers = dict(inventory_paderborn=inventory_paderborn, angular_envelope_spectra=angular_envelope_spectra,
                   PADERBORN_BSF_ORDER=PADERBORN_BSF_ORDER, balanced_sampler=balanced_sampler, softmax_np=softmax_np)

    run_ses = args.method in ("all", "ses")
    run_osc = args.method in ("all", "osc")
    ses_path = loader.OUTPUT / SES_CACHE_NAME
    osc_path = loader.OUTPUT / OSC_CACHE_NAME

    if (run_ses and (args.force_precompute or not ses_path.exists())) or (
        run_osc and (args.force_precompute or not osc_path.exists())
    ):
        if args.data_root is None:
            raise SystemExit("ERROR: --data-root is required to build missing E5 deterministic .npz caches.")
        precompute_caches(args.data_root, features_mod, protocol, helpers, run_ses, run_osc, force=args.force_precompute)
    inventory = helpers["inventory_paderborn"](args.data_root.resolve()) if args.data_root else None
    for enabled, path in ((run_ses, ses_path), (run_osc, osc_path)):
        if enabled:
            loader.verify_cache(path, __file__, inventory)
    if args.precompute_only:
        print(f"[E5] Precompute-only finished in {time.perf_counter() - t0:.1f}s.")
        return 0

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"[E5] Device={device} | batch_size={args.batch_size} | method={args.method} | dry_run_fold0={args.dry_run_fold0}")

    bearings = sorted(protocol.BEARING_LABELS)
    if args.dry_run_fold0:
        if args.dry_run_bearing not in protocol.BEARING_LABELS:
            raise ValueError(f"Unknown bearing for --dry-run-bearing: {args.dry_run_bearing}")
        folds = [args.dry_run_bearing]
        seeds = [42]
    else:
        folds = bearings
        seeds = [int(s) for s in args.seeds]

    ent_rows: list[dict[str, Any]] = []
    log_rows: list[dict[str, Any]] = []
    done_keys: set[tuple[str, int, str]] = set()

    run_identity = {
        "script": loader.sha256_file(Path(__file__)),
        "loader": loader.sha256_file(Path(loader.__file__)),
        "code": loader.code_digest(),
        "device": str(device),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "batch_size": args.batch_size,
    }
    identity_file = "analysis_E5_run_identity.json"
    identity_path = loader.OUTPUT / identity_file
    has_history = any((loader.OUTPUT / n).exists() for n in (PRED_CSV_NAME, LOG_CSV_NAME))
    if args.resume and has_history and not args.dry_run_fold0:
        if not identity_path.is_file():
            raise ValueError("Existing predictions lack a run identity")
        prior_identity = json.loads(identity_path.read_text(encoding="utf-8"))
        if prior_identity["run"] != run_identity:
            raise ValueError("Incompatible E5 run identity")
        cache_hashes = prior_identity["caches"]
    else:
        cache_hashes = {}
    for enabled, path in ((run_ses, ses_path), (run_osc, osc_path)):
        if enabled:
            digest = loader.sha256_file(path)
            if path.name in cache_hashes and cache_hashes[path.name] != digest:
                raise ValueError(f"Changed E5 cache: {path.name}")
            cache_hashes[path.name] = digest

    if args.resume and not args.dry_run_fold0:
        log_rows = _load_existing_csv(LOG_CSV_NAME)
        done_keys = {(r["method"], int(r["seed"]), r["fold"]) for r in log_rows}
        ent_rows = [
            r for r in _load_existing_csv(PRED_CSV_NAME)
            if (r["method"], int(r["seed"]), r["bearing"]) in done_keys
        ]
        canonical = {(m, s, b) for m in ("SES_CNN_PM", "OSC_SDG_PM")
                     for s in SEEDS_DEFAULT for b in bearings}
        if not done_keys <= canonical or len(done_keys) != len(log_rows):
            raise ValueError("Invalid or duplicate E5 log unit")
        pred_keys = Counter((r["method"], int(r["seed"]), r["bearing"], r["condition"]) for r in ent_rows)
        complete = {k for k in done_keys if all(pred_keys[k + (c,)] == 1 for c in CONDITIONS)
                    and sum(n for pk, n in pred_keys.items() if pk[:3] == k) == len(CONDITIONS)}
        done_keys = complete
        log_rows = [r for r in log_rows if (r["method"], int(r["seed"]), r["fold"]) in complete]
        ent_rows = [r for r in ent_rows if (r["method"], int(r["seed"]), r["bearing"]) in complete]
        print(f"[E5] Resuming with {len(done_keys)} completed (method, seed, fold) units.")

    if not args.dry_run_fold0:
        # Commit an empty generation before replacing identity on a fresh start.
        if not args.resume:
            loader.write_csv(LOG_CSV_NAME, [], fieldnames=["method","seed","fold","best_epoch","best_source_val_recording_macro_f1","n_params","wall_s"])
            loader.write_csv(PRED_CSV_NAME, [], fieldnames=["method","seed","bearing","condition","y","p_H","p_IR","p_OR"])
        loader.write_json(identity_file, {"run": run_identity, "caches": cache_hashes})

    dry_report: dict[str, Any] = {"mode": "dry_run_fold0", "outer_bearing": folds[0], "seed": seeds[0], "methods": {}}

    def _run_method(method_key: str, cache_path: Path, is_osc: bool) -> None:
        data = np.load(cache_path, allow_pickle=False)
        X = data["X"]
        b_arr = data["bearing"]
        c_arr = data["condition"]
        rep_arr = data["rep"]
        y_arr = data["y"]
        rid_arr = data["rec_id"]

        meta_keys = list(zip(b_arr.tolist(), c_arr.tolist(), rep_arr.tolist()))
        expected = {(b, c, r): (7 if c == "P1" else 37) if is_osc else 1
                    for b in bearings for c in CONDITIONS for r in protocol.TARGET_REPS}
        if Counter(meta_keys) != expected or len(X) != len(meta_keys):
            raise ValueError("Wrong E5 recording grid or per-record window counts")
        if X.shape[1:] != ((1024,) if is_osc else (15, 64)) or not np.isfinite(X).all():
            raise ValueError("Invalid E5 features")
        if y_arr.tolist() != [protocol.BEARING_LABELS[b] for b in b_arr]:
            raise ValueError("Wrong E5 labels")
        if len(rid_arr) != len(meta_keys) or len(set(zip(meta_keys, rid_arr.tolist()))) != len(expected) or len(set(rid_arr.tolist())) != len(expected):
            raise ValueError("Recording IDs must map bijectively to parent keys")

        for seed in seeds:
            for outer in folds:
                if (method_key, seed, outer) in done_keys:
                    continue
                ft0 = time.perf_counter()
                tr_mask = (c_arr == "P0") & (b_arr != outer) & np.isin(rep_arr, protocol.TRAIN_REPS)
                va_mask = (c_arr == "P0") & (b_arr != outer) & np.isin(rep_arr, protocol.VAL_REPS)

                # Zero-leakage assertions
                assert not np.any(b_arr[tr_mask] == outer), "LEAKAGE: held bearing in train!"
                assert not np.any(b_arr[va_mask] == outer), "LEAKAGE: held bearing in val!"
                assert set(c_arr[tr_mask].tolist()) == {"P0"}, "LEAKAGE: non-P0 in train!"
                assert set(c_arr[va_mask].tolist()) == {"P0"}, "LEAKAGE: non-P0 in val!"
                if is_osc:
                    assert int(tr_mask.sum()) == 204 * 37, f"Expected 7548 OSC train windows, got {int(tr_mask.sum())}"
                    assert int(va_mask.sum()) == 68 * 37, f"Expected 2516 OSC val windows, got {int(va_mask.sum())}"
                else:
                    assert int(tr_mask.sum()) == 204, f"Expected 204 SES train images, got {int(tr_mask.sum())}"
                    assert int(va_mask.sum()) == 68, f"Expected 68 SES val images, got {int(va_mask.sum())}"

                if is_osc:
                    model, meta = train_osc_fold(
                        X[tr_mask], y_arr[tr_mask], X[va_mask], y_arr[va_mask], rid_arr[va_mask],
                        seed=seed, device=device, balanced_sampler_fn=helpers["balanced_sampler"],
                        softmax_np_fn=helpers["softmax_np"], epochs=60, draws_per_epoch=1536,
                        batch_size=args.batch_size, val_every=5, patience=3, verbose=args.dry_run_fold0,
                    )
                else:
                    model, meta = train_ses_fold(
                        X[tr_mask], y_arr[tr_mask], X[va_mask], y_arr[va_mask], rid_arr[va_mask],
                        seed=seed, device=device, balanced_sampler_fn=helpers["balanced_sampler"],
                        softmax_np_fn=helpers["softmax_np"], epochs=100, draws_per_epoch=384,
                        batch_size=args.batch_size, val_every=5, patience=3, verbose=args.dry_run_fold0,
                    )

                # Target evaluation ONLY AFTER model is trained and frozen
                fold_preds = []
                for cond in CONDITIONS:
                    t_mask = (b_arr == outer) & (c_arr == cond)
                    x_tgt = X[t_mask][:, None, :] if is_osc else X[t_mask][:, None, :, :]
                    probs = _predict_probs(model, x_tgt, args.batch_size, device, helpers["softmax_np"])
                    ent_p = _aggregate_to_entity_probs(probs, rid_arr[t_mask], expected_reps=19)
                    row = {
                        "method": method_key,
                        "seed": int(seed),
                        "bearing": outer,
                        "condition": cond,
                        "y": int(protocol.BEARING_LABELS[outer]),
                        "p_H": float(ent_p[0]),
                        "p_IR": float(ent_p[1]),
                        "p_OR": float(ent_p[2]),
                    }
                    fold_preds.append(row)

                wall_s = time.perf_counter() - ft0
                log_row = {
                    "method": method_key,
                    "seed": int(seed),
                    "fold": outer,
                    "best_epoch": int(meta["best_epoch"]),
                    "best_source_val_recording_macro_f1": float(meta["best_source_val_recording_macro_f1"]),
                    "n_params": int(meta["n_params"]),
                    "wall_s": round(wall_s, 3),
                }
                print(
                    f"[E5 {method_key}] seed={seed} fold={outer} best_ep={meta['best_epoch']} "
                    f"val_F1={100.0 * meta['best_source_val_recording_macro_f1']:.2f}% wall={wall_s:.1f}s",
                    flush=True,
                )

                if args.dry_run_fold0:
                    dry_report["methods"][method_key] = {
                        "training_meta": meta,
                        "log": log_row,
                        "target_entity_predictions": fold_preds,
                    }
                else:
                    ent_rows.extend(fold_preds)
                    log_rows.append(log_row)
                    done_keys.add((method_key, seed, outer))
                    # Incremental flush after every fold for crash resilience
                    loader.write_csv(PRED_CSV_NAME, ent_rows, fieldnames=["method", "seed", "bearing", "condition", "y", "p_H", "p_IR", "p_OR"])
                    loader.write_csv(LOG_CSV_NAME, log_rows, fieldnames=["method", "seed", "fold", "best_epoch", "best_source_val_recording_macro_f1", "n_params", "wall_s"])

    if run_ses:
        _run_method("SES_CNN_PM", ses_path, is_osc=False)
    if run_osc:
        _run_method("OSC_SDG_PM", osc_path, is_osc=True)

    if args.dry_run_fold0:
        dry_report["wall_seconds"] = round(time.perf_counter() - t0, 3)
        loader.write_json("analysis_E5_dryrun_fold0.json", dry_report)
        print(f"[E5 DRY-RUN-FOLD0] COMPLETE in {dry_report['wall_seconds']:.1f}s -> analysis_E5_dryrun_fold0.json.")
        return 0

    # Consolidate full E5 fragment only when both methods and all 3 canonical seeds are complete
    expected_units = 2 * len(SEEDS_DEFAULT) * 18
    if args.method == "all" and set(seeds) == set(SEEDS_DEFAULT) and len(done_keys) == expected_units:
        ses_meta = (SES_CACHE_NAME, loader.sha256_file(ses_path))
        osc_meta = (OSC_CACHE_NAME, loader.sha256_file(osc_path))
        e5_obj = _build_e5_results_and_paired(
            ent_rows, log_rows, SEEDS_DEFAULT, rt, ses_meta, osc_meta
        )
        fragment = {
            **e5_obj,
            "wall_seconds": round(time.perf_counter() - t0, 3),
            "inputs": loader.get_recorded_inputs(),
        }
        loader.write_json("analysis_E5.json", fragment)
        print(f"[E5] FULL RUN COMPLETE -> analysis_E5.json")
        print(f"     SES-CNN (PM): {e5_obj['ses_cnn_pm']['method']['display']}")
        print(f"     OSC-SDG (PM): {e5_obj['osc_sdg_pm']['method']['display']}")
        for pk, pv in e5_obj["paired"].items():
            print(f"     paired {pk}: {pv['display']}")
    else:
        print(f"[E5] Partial run saved ({len(done_keys)}/{expected_units} units in {PRED_CSV_NAME}). Re-run with --method all --resume to finalize analysis_E5.json.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
