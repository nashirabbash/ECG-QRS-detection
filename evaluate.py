"""
QRS detection evaluator — Stage 5.

Computes standard AAMI EC57 metrics against reference annotations:

  TP  – True positive  (detected within tolerance of a reference beat)
  FP  – False positive (no matching reference within tolerance)
  FN  – False negative (reference beat with no matching detection)
  Se  – Sensitivity        = TP / (TP + FN)
  PPV – Positive Predictivity = TP / (TP + FP)
  DER – Detection Error Rate  = (FP + FN) / (TP + FN)

Default tolerance: ±150 ms (recommended by AAMI EC57 standard).

CLI usage
---------
    python evaluate.py data/16265 [--duration 60] [--tolerance 0.150]

Module usage
------------
    from evaluate import evaluate, print_metrics

    metrics = evaluate(detected, reference, fs=128.0)
    print_metrics(metrics, label="16265 lead ECG1")
"""

from __future__ import annotations

import argparse
import sys
import numpy as np


def evaluate(
    detected: np.ndarray,
    reference: np.ndarray,
    fs: float,
    tolerance_sec: float = 0.150,
) -> dict:
    """
    Match detected R-peaks against reference annotations.

    Each reference peak can only be matched to one detected peak (greedy
    nearest-neighbour within the tolerance window).

    Parameters
    ----------
    detected : 1-D array-like
        Sample indices of detected R-peaks.
    reference : 1-D array-like
        Sample indices of reference R-peaks.
    fs : float
        Sampling frequency in Hz (used to convert tolerance_sec → samples).
    tolerance_sec : float
        Maximum allowed distance in seconds (default 0.150 s = 150 ms).

    Returns
    -------
    dict with integer keys TP, FP, FN and float keys Se, PPV, DER.
    """
    tol = round(tolerance_sec * fs)
    det = np.sort(np.asarray(detected, dtype=np.int64))
    ref = np.sort(np.asarray(reference, dtype=np.int64))

    matched_ref: set[int] = set()
    tp = 0

    for d in det:
        best_dist = tol + 1
        best_j = -1
        # binary-search window for candidates within tolerance
        lo = int(np.searchsorted(ref, d - tol))
        hi = int(np.searchsorted(ref, d + tol, side="right"))
        for j in range(lo, hi):
            if j in matched_ref:
                continue
            dist = abs(int(d) - int(ref[j]))
            if dist < best_dist:
                best_dist = dist
                best_j = j
        if best_j >= 0:
            matched_ref.add(best_j)
            tp += 1

    fp = len(det) - tp
    fn = len(ref) - tp

    se = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    der = (fp + fn) / (tp + fn) if (tp + fn) > 0 else 0.0

    return {"TP": tp, "FP": fp, "FN": fn, "Se": se, "PPV": ppv, "DER": der}


def print_metrics(metrics: dict, label: str = "") -> None:
    prefix = f"[{label}] " if label else ""
    print(
        f"{prefix}"
        f"TP={metrics['TP']:6d}  FP={metrics['FP']:6d}  FN={metrics['FN']:6d}  "
        f"Se={metrics['Se']:.4f}  PPV={metrics['PPV']:.4f}  DER={metrics['DER']:.4f}"
    )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Pan-Tompkins QRS detector against WFDB annotations."
    )
    parser.add_argument(
        "record",
        help="WFDB record path without extension, e.g. data/16265",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Seconds of signal to process (default: full record)",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.150,
        help="Matching tolerance in seconds (default: 0.150)",
    )
    parser.add_argument(
        "--channel",
        type=int,
        default=0,
        help="ECG channel index to use (default: 0)",
    )
    args = parser.parse_args()

    # Lazy imports so the module is still importable without wfdb
    from continuous_loader import load_signal, load_annotations
    from detector import detect_qrs_pan_tompkins

    print(f"Loading record: {args.record}")
    signal, fs, lead = load_signal(args.record, channel=args.channel)
    ref = load_annotations(args.record)
    print(f"  Lead: {lead}  fs: {fs} Hz  Samples: {len(signal)}  Ref beats: {len(ref)}")

    if args.duration is not None:
        n_samples = round(args.duration * fs)
        signal = signal[:n_samples]
        ref = ref[ref < n_samples]
        print(f"  Trimmed to {args.duration:.1f} s  ({n_samples} samples, {len(ref)} ref beats)")

    print("Running detector…", end=" ", flush=True)
    detected = detect_qrs_pan_tompkins(signal, fs)
    print(f"done  ({len(detected)} detections)")

    metrics = evaluate(detected, ref, fs, tolerance_sec=args.tolerance)
    print_metrics(metrics, label=f"{args.record} {lead}")


if __name__ == "__main__":
    _cli()
