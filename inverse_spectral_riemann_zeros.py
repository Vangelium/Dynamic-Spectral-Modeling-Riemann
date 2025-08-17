#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Inverse Spectral Estimation of Riemann Zeros — Prototype Module
================================================================

Goal
----
Given arithmetic data for ψ(x) on a range x ∈ [X_min, X_max], build a signal in t=log x
whose oscillatory content is dominated by the zeta zero ordinates γ, and **estimate**
those γ via spectral methods:

1) Baseline FFT peak-picking.
2) High-resolution Matrix Pencil / ESPRIT (no SciPy required).

This module is a *prototype* for a predictive pipeline: from ψ(x) → {γ̂}. It can
run in two modes:
  A) "synthetic" — generate ψ from known zeros (sanity + unit tests)
  B) "arithmetic" — compute ψ(x) from prime powers via a sieve (ground truth only
     depends on integers).

Outputs
-------
- CSV with recovered peaks and nearest known zeros for comparison (if available).
- Matplotlib figures (optional) for spectrum visualization.

Usage (CLI)
-----------
$ python inverse_spectral_riemann_zeros.py --mode arithmetic \
    --xmin 100 --xmax 300000 --m 20000 --topk 12 --plot 1

$ python inverse_spectral_riemann_zeros.py --mode synthetic \
    --xmin 100 --xmax 300000 --m 20000 --topk 12 --plot 1 --nzeros 30

Design notes
------------
- We construct r(x) = x - ψ(x) - log(2π) - ½ log(1 - x^{-2}). For x>1, explicit
  formula gives r(x) ≈ Σ_ρ 2 Re(x^ρ / ρ). With t=log x, write x^ρ = e^{(1/2+ iγ)t}.
- Define y(t) = x^{-1/2} r(x). Then y(t) is approximately a *real* mixture of
  sinusoids at frequencies {γ}, with known amplitude/phase structure.
- We apply a smooth window in t to reduce leakage (Fejér / triangular in t).
- FFT gives a coarse spectrum; Matrix Pencil/ESPRIT refines frequency estimates.

Caveats
-------
- Resolution fundamentally limited by Δt = t_max - t_min. A rule-of-thumb is
  Δγ ≈ 2π / Δt (Rayleigh). ESPRIT may super-resolve if SNR is high.
- Real mixtures imply ±γ pairs; we post-filter to γ>0.
- This is a research prototype; many numerical safeguards can be improved.

Author: collaborative draft (2025-08-17)
"""

from __future__ import annotations
import argparse
import csv
import math
import cmath
from dataclasses import dataclass
from typing import Iterable, Tuple, List, Optional

import numpy as np
try:
    import mpmath as mp
    MP_AVAILABLE = True
except Exception:  # mpmath is optional for zeros reference
    MP_AVAILABLE = False

# ------------------------------- Utilities ------------------------------- #

def triangular_window(n: int) -> np.ndarray:
    """Fejér (triangular) window of length n, symmetric, max 1.
    W[k] = 1 - |(2k-(n-1))|/(n-1), for k=0..n-1 .
    """
    if n < 2:
        return np.ones(n)
    idx = np.arange(n)
    return 1.0 - np.abs(2*idx - (n-1)) / (n-1)


def hann_window(n: int) -> np.ndarray:
    """Hann window as an alternative smoother window."""
    if n < 2:
        return np.ones(n)
    idx = np.arange(n)
    return 0.5*(1 - np.cos(2*np.pi*idx/(n-1)))


# ------------------------- Chebyshev psi via sieve ------------------------ #

def primes_upto(n: int) -> List[int]:
    """Simple sieve of Eratosthenes returning all primes ≤ n."""
    if n < 2:
        return []
    sieve = np.ones(n+1, dtype=bool)
    sieve[:2] = False
    limit = int(n**0.5)
    for p in range(2, limit+1):
        if sieve[p]:
            sieve[p*p:n+1:p] = False
    return np.nonzero(sieve)[0].tolist()


def psi_step_array(X: int) -> np.ndarray:
    """Return array Psi[0..X] with ψ(n) for all n ≤ X using prime powers.
    ψ(x) = sum_{p^k ≤ x} log p. We build an array marking each prime power.
    """
    Psi = np.zeros(X+1, dtype=float)
    primes = primes_upto(X)
    for p in primes:
        logp = math.log(p)
        pk = p
        while pk <= X:
            Psi[pk] += logp
            if pk > X // p:
                break
            pk *= p
    # cumulative sum to get ψ(n)
    np.cumsum(Psi, out=Psi)
    return Psi


# ---------------------- Build oscillatory signal y(t) --------------------- #

def build_signal_from_psi(x_grid: np.ndarray, psi_at_int: np.ndarray,
                          window: str = "fejer") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Given an x-grid (not necessarily integer) and full ψ(n) for n up to X_max,
    build the residual r(x) and y(t) = x^{-1/2} * r(x), plus the applied window w.

    Returns (t_grid, y_tapered, w) with t = log x.
    """
    X_max = len(psi_at_int) - 1
    # Sample ψ on the grid via floor(x)
    x_floor = np.minimum(np.floor(x_grid).astype(int), X_max)
    psi_samples = psi_at_int[x_floor]
    # Residual r(x) ≈ Σ 2 Re(x^ρ/ρ)
    r = x_grid - psi_samples - np.log(2*math.pi) - 0.5*np.log1p(-x_grid**-2)
    y = r / np.sqrt(x_grid)
    t = np.log(x_grid)
    # apply window in t
    order = np.argsort(t)
    t = t[order]
    y = y[order]
    n = len(t)
    if window == "fejer":
        w = triangular_window(n)
    elif window == "hann":
        w = hann_window(n)
    else:
        w = np.ones(n)
    y_win = y * w
    return t, y_win, w


# -------------------------- FFT peak estimation --------------------------- #

def fft_peaks(t: np.ndarray, y: np.ndarray, topk: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute FFT of y(t) sampled at *uniform* t; return top-k positive frequency peaks.
    If t is not uniform, we first resample y to a uniform grid in t using linear interp.
    Returns (gammas_est, amplitudes, spectrum_freqs_all) where spectrum is for debugging.
    """
    # enforce uniform sampling in t
    n = len(t)
    t0, t1 = float(t[0]), float(t[-1])
    tu = np.linspace(t0, t1, n)
    yu = np.interp(tu, t, y)
    dt = (t1 - t0) / (n-1)
    # FFT
    Y = np.fft.rfft(yu)
    freqs = np.fft.rfftfreq(n, d=dt)  # angular frequency /(2π) -> cycles per t
    # Convert to angular frequency ω = 2π f, then γ = ω (since t is the variable)
    omega = 2*np.pi*freqs
    mag = np.abs(Y)
    # Ignore DC (index 0)
    idx = np.argsort(mag[1:])[-topk:][::-1] + 1
    gammas = omega[idx]
    amps = mag[idx]
    return gammas, amps, omega


# --------------------- Matrix Pencil / ESPRIT estimator ------------------- #

def esprit_frequencies(t: np.ndarray, y: np.ndarray, r: int) -> np.ndarray:
    """Estimate angular frequencies (γ) by ESPRIT on a uniform sample in t.
    Model: y_k ≈ Σ_{m=1}^r A_m e^{i γ_m k Δt} + conj.,
    but since y is real we fit a complex exponential model and then keep γ>0.

    Steps:
      - Interpolate to uniform t-grid.
      - Form Hankel matrices Y0, Y1 with window L.
      - SVD rank-r truncation.
      - Solve the pencil via least squares; eigenvalues λ ≈ e^{i γ Δt}.
      - Convert to γ = angle(λ)/Δt > 0.
    """
    n = len(t)
    t0, t1 = float(t[0]), float(t[-1])
    tu = np.linspace(t0, t1, n)
    yu = np.interp(tu, t, y)
    dt = (t1 - t0) / (n-1)
    # Build Hankel data
    L = n // 3  # window length; heuristic
    K = n - L
    if L < r + 2 or K < r + 2:
        raise ValueError("Time series too short for chosen model order r.")
    H0 = np.empty((L, K), dtype=complex)
    H1 = np.empty((L, K), dtype=complex)
    # use complexification by Hilbert transform proxy via quadrature phase (optional):
    # here we keep it real and let SVD manage; we could improve by analytic signal.
    for i in range(L):
        H0[i, :] = yu[i:i+K]
        H1[i, :] = yu[i+1:i+K+1]
    # SVD and rank-r projection
    U, S, Vh = np.linalg.svd(H0, full_matrices=False)
    Ur = U[:, :r]
    Sr = np.diag(S[:r])
    Vr = Vh.conj().T[:, :r]
    # Solve least squares for the shift operator
    A = Ur.conj().T @ H1 @ Vr @ np.linalg.inv(Sr)
    # Eigenvalues correspond to λ ≈ e^{i γ Δt}
    eigvals = np.linalg.eigvals(A)
    # Map to γ; keep positive frequencies
    gammas = np.angle(eigvals) / dt
    # post-filter to γ>0 and finite
    gammas = np.array([g for g in gammas if np.isfinite(g) and g > 0])
    # sort
    gammas.sort()
    return gammas


# ------------------------ Reference zeros (mpmath) ------------------------ #

def first_gammas(n: int) -> np.ndarray:
    if not MP_AVAILABLE:
        raise RuntimeError("mpmath not available for zetazero().")
    out = []
    for k in range(1, n+1):
        rho = mp.zetazero(k)  # 1/2 + i*γ
        out.append(float(mp.im(rho)))
    return np.array(out)


# ----------------------------- Orchestration ------------------------------ #
@dataclass
class EstimateResult:
    gammas_est: np.ndarray
    amps_or_rank: np.ndarray
    method: str


def run_pipeline(mode: str,
                 X_min: int, X_max: int, M: int,
                 window: str,
                 topk: int = 12,
                 esprit_r: int = 12,
                 nzeros_synth: int = 30,
                 compare_first: int = 12,
                 seed: int = 1234) -> Tuple[np.ndarray, List[EstimateResult], Optional[np.ndarray]]:
    """Build y(t) from either arithmetic ψ or synthetic ψ, then estimate γ by two methods.
    Returns (true_gammas (optional), [results], t_grid).
    """
    rng = np.random.default_rng(seed)

    # Build grid in x and t
    t0 = math.log(max(2, X_min))
    t1 = math.log(X_max)
    t_grid = np.linspace(t0, t1, M)
    x_grid = np.exp(t_grid)

    if mode == "arithmetic":
        Psi = psi_step_array(int(X_max))
        t, y, w = build_signal_from_psi(x_grid, Psi, window=window)
        true_g = None
    elif mode == "synthetic":
        # Synthesize ψ from a finite set of zeros to have a clean testbed
        if MP_AVAILABLE:
            gammas_true = first_gammas(nzeros_synth)
        else:
            # fallback: simulate roughly linearly spaced
            gammas_true = np.linspace(14.1347, 250.0, nzeros_synth)
        # amplitudes from explicit coefficient structure (up to scale)
        # a(γ) ∝ 1/sqrt(x) * 2 * [ .5 cos(γt) + γ sin(γt) ] / ( .25 + γ^2 )
        # Here, build r(x) then y(t) exactly as definition
        xg = x_grid
        r = np.zeros_like(xg)
        for g in gammas_true:
            denom = 0.25 + g*g
            term = (xg**0.5) * ( (0.5*np.cos(g*np.log(xg)) + g*np.sin(g*np.log(xg))) / denom )
            r += 2.0 * term
        # Restore y(t) as if r(x) ≈ Σ 2 Re(x^ρ/ρ) and y = r / sqrt(x)
        y = r / np.sqrt(xg)
        t = np.log(xg)
        # add tiny noise for realism
        y += 1e-6 * rng.standard_normal(len(y))
        # window
        if window == "fejer":
            w = triangular_window(len(y))
        elif window == "hann":
            w = hann_window(len(y))
        else:
            w = np.ones_like(y)
        y = y * w
        true_g = gammas_true
    else:
        raise ValueError("mode must be 'arithmetic' or 'synthetic'")

    # Estimators
    g_fft, amps, _ = fft_peaks(t, y, topk=topk)
    res_fft = EstimateResult(gammas_est=g_fft, amps_or_rank=amps, method="fft_peaks")

    try:
        g_esprit = esprit_frequencies(t, y, r=esprit_r)
        # keep the largest 'topk' by magnitude proximity to fft set (heuristic)
        if len(g_esprit) > topk:
            g_esprit = g_esprit[:topk]
        res_esprit = EstimateResult(gammas_est=g_esprit, amps_or_rank=np.array([esprit_r]), method="esprit")
        results = [res_fft, res_esprit]
    except Exception as e:
        # fall back to FFT only
        results = [res_fft]

    return true_g, results, t


# ----------------------------- Report helpers ----------------------------- #

def nearest_match_metrics(ests: np.ndarray, truths: np.ndarray, kkeep: int) -> List[Tuple[int, float, float]]:
    """For each of the first kkeep truths, find nearest estimate and report (n, γ_true, γ_est)."""
    out = []
    if truths is None:
        return out
    kkeep = min(kkeep, len(truths))
    for i in range(kkeep):
        gtrue = truths[i]
        j = int(np.argmin(np.abs(ests - gtrue)))
        out.append((i+1, float(gtrue), float(ests[j])))
    return out


def write_csv(path: str, rows: List[Tuple]):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["index", "gamma_true", "gamma_est", "method"])
        for (i, gt, ge, method) in rows:
            w.writerow([i, gt, ge, method])


# --------------------------------- CLI ----------------------------------- #

def main():
    p = argparse.ArgumentParser(description="Inverse spectral estimation of Riemann zeros (prototype)")
    p.add_argument("--mode", choices=["arithmetic", "synthetic"], default="arithmetic")
    p.add_argument("--xmin", type=int, default=100)
    p.add_argument("--xmax", type=int, default=300000)
    p.add_argument("--m", type=int, default=20000, help="number of samples in t=log x")
    p.add_argument("--window", choices=["fejer", "hann", "rect"], default="fejer")
    p.add_argument("--topk", type=int, default=12)
    p.add_argument("--esprit_r", type=int, default=12)
    p.add_argument("--nzeros", type=int, default=30, help="synthetic mode: number of zeros")
    p.add_argument("--compare_first", type=int, default=12)
    p.add_argument("--plot", type=int, default=0)
    p.add_argument("--outcsv", type=str, default="recovered_gammas.csv")
    args = p.parse_args()

    true_g, results, _ = run_pipeline(mode=args.mode,
                                      X_min=args.xmin, X_max=args.xmax, M=args.m,
                                      window=args.window,
                                      topk=args.topk, esprit_r=args.esprit_r,
                                      nzeros_synth=args.nzeros, compare_first=args.compare_first)

    # Prepare rows for CSV (match versus true if available)
    rows = []
    for res in results:
        if true_g is not None:
            matches = nearest_match_metrics(res.gammas_est, true_g, args.compare_first)
            for (i, gt, ge) in matches:
                rows.append((i, gt, ge, res.method))
        else:
            # no ground truth: still record top-k estimates with -1 as true
            for i, ge in enumerate(res.gammas_est[:args.compare_first], start=1):
                rows.append((i, -1.0, float(ge), res.method))

    write_csv(args.outcsv, rows)

    if args.plot:
        import matplotlib.pyplot as plt
        # Quick spectrum plot via FFT for visualization
        # Rebuild a uniform grid and FFT again for plot
        t0 = math.log(max(2, args.xmin))
        t1 = math.log(args.xmax)
        tu = np.linspace(t0, t1, args.m)
        # Re-run arith/synth quickly to get y (dup logic kept simple)
        if args.mode == "arithmetic":
            Psi = psi_step_array(int(args.xmax))
            _, y, _ = build_signal_from_psi(np.exp(tu), Psi, window=args.window)
        else:
            if MP_AVAILABLE:
                gammas_true = first_gammas(args.nzeros)
            else:
                gammas_true = np.linspace(14.1347, 250.0, args.nzeros)
            xg = np.exp(tu)
            r = np.zeros_like(xg)
            for g in gammas_true:
                denom = 0.25 + g*g
                term = (xg**0.5) * ( (0.5*np.cos(g*np.log(xg)) + g*np.sin(g*np.log(xg))) / denom )
                r += 2.0 * term
            y = (r / np.sqrt(xg)) * (triangular_window(len(xg)) if args.window=="fejer" else np.ones_like(xg))
        # FFT
        dt = (t1 - t0) / (args.m - 1)
        Y = np.fft.rfft(y)
        freqs = np.fft.rfftfreq(len(y), d=dt)
        omega = 2*np.pi*freqs
        mag = np.abs(Y)
        plt.figure()
        plt.plot(omega, mag)
        plt.xlabel(r"angular frequency $\gamma$")
        plt.ylabel("|FFT(y)|")
        plt.title("Spectrum of y(t) with window={}".format(args.window))
        # Overlay true zeros if available
        if true_g is not None:
            for g in true_g[:args.compare_first]:
                plt.axvline(g, linestyle='--', alpha=0.4)
        plt.tight_layout()
        plt.show()

    print(f"Wrote {args.outcsv} with {len(rows)} rows. Mode={args.mode}. True_gammas={'yes' if true_g is not None else 'no'}")


if __name__ == "__main__":
    main()