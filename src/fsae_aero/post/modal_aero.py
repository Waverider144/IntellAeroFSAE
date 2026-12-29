"""Phase 3A: Unsteady modal decomposition (POD / Exact DMD) and Curle aero-acoustics."""

from __future__ import annotations

import math
from typing import Any
import numpy as np
from scipy import signal


def snapshot_pod(
    snapshots: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    n_modes: int = 6,
) -> dict[str, Any]:
    """Perform Sirovich Snapshot POD on (n_dof, n_snapshots) fluctuating matrix."""
    X = np.asarray(snapshots, dtype=float)
    if X.ndim != 2 or X.shape[1] < 2:
        raise ValueError("Expected snapshots of shape (n_dof, n_snapshots >= 2)")
    mean_field = X.mean(axis=1, keepdims=True)
    Xp = X - mean_field
    if weights is not None:
        w_sqrt = np.sqrt(np.maximum(np.asarray(weights, dtype=float), 0.0))[:, None]
        Xw = Xp * w_sqrt
    else:
        w_sqrt = None
        Xw = Xp

    U, svals, Vt = np.linalg.svd(Xw, full_matrices=False)
    k = min(int(n_modes), len(svals))
    energies = svals**2
    tot_e = max(float(energies.sum()), 1e-30)
    energy_ratio = energies[:k] / tot_e
    cum_energy = np.cumsum(energy_ratio)
    modes = U[:, :k] if w_sqrt is None else np.divide(U[:, :k], w_sqrt, out=np.zeros_like(U[:, :k]), where=w_sqrt > 1e-30)
    time_coeffs = np.diag(svals[:k]) @ Vt[:k, :]
    return {
        "n_modes": k,
        "singular_values": svals[:k].round(6).tolist(),
        "energy_ratio": energy_ratio.round(6).tolist(),
        "cumulative_energy": cum_energy.round(6).tolist(),
        "modes": modes,
        "time_coeffs": time_coeffs,
    }


def exact_dmd(
    snapshots: np.ndarray,
    *,
    dt: float,
    rank: int = 6,
    delay: int = 2,
) -> dict[str, Any]:
    """Compute Exact Dynamic Mode Decomposition with optional Hankel time-delay embedding."""
    X = np.asarray(snapshots, dtype=float)
    if X.ndim != 2 or X.shape[1] < 3 or dt <= 0:
        raise ValueError("Expected snapshots (n_dof, m >= 3) and dt > 0")
    n_dof, m_snap = X.shape
    Xp = X - X.mean(axis=1, keepdims=True)
    d = min(max(1, int(delay)), max(1, m_snap - 2))
    if d > 1:
        cols = m_snap - d + 1
        H = np.vstack([Xp[:, s : s + cols] for s in range(d)])
    else:
        H = Xp
    X1, X2 = H[:, :-1], H[:, 1:]
    U, svals, Vt = np.linalg.svd(X1, full_matrices=False)
    valid = svals > 1e-12 * max(float(svals[0]), 1e-12)
    r = min(int(rank), int(np.sum(valid)), X1.shape[1])
    if r == 0:
        return {"frequencies_hz": [], "growth_rates": [], "amplitudes": [], "modes": np.zeros((n_dof, 0))}
    U_r = U[:, :r]
    S_inv = np.diag(1.0 / svals[:r])
    V_r = Vt[:r, :].T
    A_tilde = U_r.T @ X2 @ V_r @ S_inv
    eigvals, W = np.linalg.eig(A_tilde)
    modes_full = X2 @ V_r @ S_inv @ W
    b_amp, *_ = np.linalg.lstsq(modes_full, H[:, 0], rcond=None)
    modes = modes_full[:n_dof, :]

    lam = np.where(np.abs(eigvals) > 1e-30, eigvals, 1e-30 + 0j)
    log_lam = np.log(lam)
    freqs_hz = np.imag(log_lam) / (2.0 * math.pi * dt)
    growth = np.real(log_lam) / dt
    amps = np.abs(b_amp)

    # Sort descending by modal amplitude, keeping non-negative frequencies for display
    pos = np.flatnonzero(freqs_hz >= -1e-9)
    order = pos[np.argsort(amps[pos])[::-1]] if len(pos) else np.argsort(amps)[::-1]
    return {
        "frequencies_hz": np.abs(freqs_hz[order]).round(4).tolist(),
        "growth_rates": growth[order].round(4).tolist(),
        "amplitudes": amps[order].round(6).tolist(),
        "modes": modes[:, order],
    }


def surface_pressure_psd(
    p_series: np.ndarray,
    *,
    fs: float,
    nperseg: int | None = None,
    p_ref: float = 20e-6,
) -> dict[str, Any]:
    """Compute Welch PSD and Sound Pressure Level (SPL dB) of surface pressure fluctuations."""
    p = np.asarray(p_series, dtype=float)
    if p.ndim != 1 or len(p) < 8 or fs <= 0:
        raise ValueError("Expected 1D pressure series (len >= 8) and fs > 0")
    p_fluct = p - float(np.mean(p))
    seg = min(len(p_fluct), nperseg or max(8, len(p_fluct) // 2))
    freqs, psd = signal.welch(p_fluct, fs=fs, nperseg=seg)
    psd_safe = np.maximum(psd, 1e-30)
    spl_db = 10.0 * np.log10(psd_safe / (p_ref**2))
    p_rms = float(np.sqrt(np.mean(p_fluct**2)))
    oaspl_db = float(20.0 * np.log10(max(p_rms, 1e-30) / p_ref))
    peak_idx = int(np.argmax(psd[1:]) + 1) if len(psd) > 1 else 0
    return {
        "freqs_hz": freqs.round(3).tolist(),
        "psd_pa2_hz": psd.round(6).tolist(),
        "spl_db": spl_db.round(3).tolist(),
        "peak_freq_hz": float(freqs[peak_idx]),
        "oaspl_db": round(oaspl_db, 2),
    }


def curle_acoustic_power(
    p_surface_history: np.ndarray,
    *,
    dt: float,
    rho0: float = 1.225,
    c0: float = 343.0,
    i_ref: float = 1e-12,
) -> dict[str, Any]:
    """Evaluate Curle rigid-wall dipole acoustic intensity I_Curle = mean((dp/dt)^2)/(12*pi*rho0*c0^3)."""
    p_hist = np.asarray(p_surface_history, dtype=float)
    if p_hist.ndim != 2 or p_hist.shape[1] < 2 or dt <= 0:
        raise ValueError("Expected (n_facets, n_steps >= 2) pressure history and dt > 0")
    dp_dt = np.gradient(p_hist, dt, axis=1)
    coeff = 1.0 / (12.0 * math.pi * rho0 * (c0**3))
    i_curle = coeff * np.mean(dp_dt**2, axis=1)
    lw_db = 10.0 * np.log10(np.maximum(i_curle, 1e-30) / i_ref)
    return {
        "I_curle_W_m2": i_curle,
        "Lw_db": lw_db,
        "peak_Lw_db": round(float(np.max(lw_db)), 2),
        "mean_Lw_db": round(float(np.mean(lw_db)), 2),
    }
