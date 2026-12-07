"""Angular resampling and minibatch utilities for the protocol-matched neural models."""
import numpy as np
from scipy.signal import hilbert
import torch
from torch.utils.data import WeightedRandomSampler

BPFO_ORDER = 76.35 / 25
BPFI_ORDER = 123.64 / 25
ratio = (BPFI_ORDER - BPFO_ORDER) / (BPFI_ORDER + BPFO_ORDER)
PADERBORN_BSF_ORDER = (1 - ratio ** 2) / (2 * ratio)


def angular_envelope_spectra(parent, rpm):
    samples = np.asarray(parent, dtype=np.float64).reshape(-1)
    if len(samples) != 196608 or not np.isfinite(samples).all() or rpm <= 0:
        raise ValueError("Expected a finite 3.072 s segment at 64 kHz and positive RPM")
    shaft_hz = rpm / 60
    revolutions = (len(samples) - 1) / 64000 * shaft_hz
    count = int(np.floor(revolutions * 1024)) + 1
    positions = np.arange(count, dtype=float) / 1024 / shaft_hz * 64000
    angular = np.interp(positions, np.arange(len(samples)), samples)
    width = 40 * 1024
    if count < width:
        raise ValueError("Segment covers fewer than 40 revolutions")
    spectra = []
    for offset in range(0, count - width + 1, 1024):
        envelope = np.abs(hilbert(angular[offset:offset + width]))
        magnitude = np.abs(np.fft.rfft(envelope)) / (width / 2)
        spectra.append(magnitude[:2048].astype(np.float32))
    return np.stack(spectra)


def balanced_sampler(y, num_samples, seed):
    _, indices, counts = np.unique(y, return_inverse=True, return_counts=True)
    weights = torch.as_tensor(1.0 / counts[indices], dtype=torch.double)
    generator = torch.Generator().manual_seed(int(seed))
    return WeightedRandomSampler(weights, int(num_samples), replacement=True, generator=generator)


def softmax_np(logits):
    values = np.asarray(logits, dtype=float)
    exp_values = np.exp(values - values.max(axis=1, keepdims=True))
    return exp_values / exp_values.sum(axis=1, keepdims=True)
