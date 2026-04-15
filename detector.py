"""
Pan-Tompkins adaptive QRS detector.

Implements the complete algorithm from:
  Pan, J. & Tompkins, W. J. (1985). A Real-Time QRS Detection Algorithm.
  IEEE Transactions on Biomedical Engineering, 32(3), 230-236.

The detector covers:
  - Preprocessing pipeline (LPF → HPF → derivative → squaring → MWI)
  - Peak candidate extraction with refractory period
  - Adaptive threshold update (SPKI / NPKI state machine)
  - RR interval tracking and search-back for missed beats
  - T-wave rejection based on slope comparison
  - Pipeline delay compensation + local R refinement on band-passed signal

Public API
----------
    from detector import detect_qrs_pan_tompkins
    qrs_indices = detect_qrs_pan_tompkins(raw_signal, fs=128.0)
"""

from __future__ import annotations

import numpy as np
from typing import List

from Filter import (
    low_pass_difference_equation,
    high_pass_difference_equation,
    pipeline_delay,
)
from utils import Derivative, Squaring, MovingWindowIntegration


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _find_local_peaks(signal: np.ndarray, refractory: int = 1) -> List[int]:
    """
    Find ALL strict local maxima (signal[i] > both neighbours).

    The `refractory` parameter is accepted for backward compatibility but is
    intentionally ignored here — refractory enforcement is done in the
    adaptive decision loop AFTER a peak has been *accepted* as a QRS.

    Skipping by refractory at this stage would allow tiny noise peaks to
    consume the window and prevent nearby true QRS peaks from being found.
    """
    peaks: List[int] = []
    n = len(signal)
    for i in range(1, n - 1):
        if signal[i] > signal[i - 1] and signal[i] > signal[i + 1]:
            peaks.append(i)
    return peaks


def _local_r_refinement(
    candidate_idx: int,
    raw_signal: np.ndarray,
    delay: int,
    search_window: int,
) -> int:
    """
    Stage 4 — Peak alignment.

    1. Subtract pipeline delay to map from the integrated-signal timeline
       back to the original-signal timeline.
    2. Find the true R-peak as the **positive maximum** of the raw ECG signal
       within ±search_window around the delay-corrected position.

    Searching in the raw signal (not the band-passed signal) avoids the
    ambiguity caused by the HPF response inverting polarity around the QRS:
    the raw signal has a clear positive spike at the R-peak.

    Parameters
    ----------
    candidate_idx : int
        Peak index in the *integrated* signal.
    raw_signal : np.ndarray
        Original ECG signal.
    delay : int
        Total processing delay in samples (from Filter.pipeline_delay).
    search_window : int
        Half-width of the local search window in samples.

    Returns
    -------
    int
        Refined R-peak index in the *original* signal timeline.
    """
    shifted = candidate_idx - delay
    lo = max(0, shifted - search_window)
    hi = min(len(raw_signal) - 1, shifted + search_window)
    if lo >= hi:
        return max(0, shifted)
    local = int(np.argmax(raw_signal[lo : hi + 1]))
    return lo + local


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def preprocess(signal, fs: float) -> dict:
    """
    Run the Pan-Tompkins preprocessing pipeline and return all stages.

    Parameters
    ----------
    signal : array-like
        Raw ECG signal.
    fs : float
        Sampling frequency in Hz.

    Returns
    -------
    dict with keys:
        raw        – original signal as np.ndarray
        low_pass   – output of Pan-Tompkins LPF
        band_pass  – output of LPF + HPF cascade
        derivative – discrete derivative
        squared    – element-wise square
        integrated – moving-window integration (150 ms window)
    """
    sig = np.asarray(signal, dtype=np.float64)
    lp = np.array(low_pass_difference_equation(sig.tolist(), fs=fs))
    bp = np.array(high_pass_difference_equation(lp.tolist(), fs=fs))
    deriv = np.array(Derivative(bp.tolist()))
    squared = np.array(Squaring(deriv.tolist()))
    win = round(0.150 * fs)  # Pan-Tompkins: 150 ms window
    integrated = np.array(MovingWindowIntegration(squared.tolist(), window_size=win))
    return {
        "raw": sig,
        "low_pass": lp,
        "band_pass": bp,
        "derivative": deriv,
        "squared": squared,
        "integrated": integrated,
        "integration_window": win,
    }


def detect_qrs_pan_tompkins(signal, fs: float) -> np.ndarray:
    """
    Detect QRS complexes using the Pan-Tompkins adaptive algorithm.

    Parameters
    ----------
    signal : array-like
        Raw ECG signal (continuous recording).
    fs : float
        Sampling frequency in Hz.

    Returns
    -------
    qrs_indices : np.ndarray, dtype int64
        Sample indices of detected R-peaks in the **original signal timeline**
        (delay-corrected and locally refined against the raw signal).
    """
    stages = preprocess(signal, fs)
    integrated = stages["integrated"]
    raw = stages["raw"]
    win = stages["integration_window"]

    n = len(integrated)
    delay = pipeline_delay(fs, integration_window=win)
    search_win = round(0.080 * fs)  # ±80 ms local R search

    # ------------------------------------------------------------------
    # Refractory period: 200 ms absolute refractory after a QRS
    # ------------------------------------------------------------------
    refractory = round(0.200 * fs)

    # ------------------------------------------------------------------
    # Initialisation: estimate SPKI / NPKI from the first 2 seconds
    # ------------------------------------------------------------------
    init_end = min(round(2.0 * fs), n)
    init_peaks = _find_local_peaks(integrated[:init_end], refractory)

    # Initialize with more sensitivity: higher SPKI factor, lower NPKI
    if init_peaks:
        SPKI = float(np.max(integrated[init_peaks])) * 0.35
        NPKI = float(np.mean(integrated[init_peaks])) * 0.25
    else:
        SPKI = float(np.max(integrated[:init_end])) * 0.35 if init_end > 0 else 0.1
        NPKI = SPKI * 0.25

    # Threshold at 40% of the way from NPKI to SPKI (more sensitive than 25%)
    THRESHOLD_I1 = NPKI + 0.4 * (SPKI - NPKI)
    THRESHOLD_I2 = 0.5 * THRESHOLD_I1

    # ------------------------------------------------------------------
    # Extract all peak candidates from the full signal
    # ------------------------------------------------------------------
    all_peaks = _find_local_peaks(integrated, refractory)

    # ------------------------------------------------------------------
    # Adaptive decision loop
    # ------------------------------------------------------------------
    RR_BUFFER = 8          # number of RR intervals kept for running mean
    rr_intervals: List[float] = []
    qrs_in_integrated: List[int] = []  # accepted peaks (integrated timeline)
    last_qrs_idx = -refractory

    i = 0
    while i < len(all_peaks):
        idx = all_peaks[i]
        peak_val = float(integrated[idx])

        # --------------------------------------------------------------
        # Refractory period: hard-skip any candidate within 200 ms of
        # the last ACCEPTED QRS (not just any local peak).
        # Only noise peaks below threshold update NPKI; they do NOT
        # reset the refractory window.
        # --------------------------------------------------------------
        if idx - last_qrs_idx < refractory:
            i += 1
            continue

        # --------------------------------------------------------------
        # Search-back: if elapsed > 1.66 × mean_RR, scan the gap with
        # the lower threshold THRESHOLD_I2
        # --------------------------------------------------------------
        if qrs_in_integrated and rr_intervals:
            mean_rr = sum(rr_intervals[-RR_BUFFER:]) / len(rr_intervals[-RR_BUFFER:])
            elapsed = idx - last_qrs_idx
            if elapsed > 1.66 * mean_rr:
                candidates_in_gap = [
                    p for p in all_peaks
                    if last_qrs_idx < p < idx and integrated[p] > THRESHOLD_I2
                ]
                if candidates_in_gap:
                    back_idx = max(candidates_in_gap, key=lambda p: integrated[p])
                    qrs_in_integrated.append(back_idx)
                    rr_intervals.append(float(back_idx - last_qrs_idx))
                    SPKI = 0.25 * float(integrated[back_idx]) + 0.75 * SPKI
                    last_qrs_idx = back_idx

        # --------------------------------------------------------------
        # T-wave rejection: peak within 360 ms of the previous QRS
        # --------------------------------------------------------------
        if qrs_in_integrated:
            dist = idx - last_qrs_idx
            if dist < round(0.360 * fs):
                slope_win = max(1, round(0.025 * fs))
                curr_slope = peak_val / slope_win
                prev_slope = float(integrated[last_qrs_idx]) / slope_win
                if curr_slope < 0.5 * prev_slope:
                    # Classify as T-wave: update noise estimate
                    NPKI = 0.125 * peak_val + 0.875 * NPKI
                    THRESHOLD_I1 = NPKI + 0.4 * (SPKI - NPKI)
                    THRESHOLD_I2 = 0.5 * THRESHOLD_I1
                    i += 1
                    continue

        # --------------------------------------------------------------
        # Main decision
        # --------------------------------------------------------------
        if peak_val >= THRESHOLD_I1:
            qrs_in_integrated.append(idx)
            if last_qrs_idx >= 0 and last_qrs_idx != -refractory:
                rr_intervals.append(float(idx - last_qrs_idx))
            SPKI = 0.125 * peak_val + 0.875 * SPKI
            last_qrs_idx = idx
        else:
            NPKI = 0.125 * peak_val + 0.875 * NPKI

        THRESHOLD_I1 = NPKI + 0.4 * (SPKI - NPKI)
        THRESHOLD_I2 = 0.5 * THRESHOLD_I1
        i += 1

    # ------------------------------------------------------------------
    # Stage 4 — Delay correction + local R-peak refinement
    # ------------------------------------------------------------------
    refined: List[int] = []
    for idx in sorted(set(qrs_in_integrated)):
        r = _local_r_refinement(idx, raw, delay, search_win)
        refined.append(r)

    return np.array(sorted(set(refined)), dtype=np.int64)
