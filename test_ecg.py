"""
Test suite for the Pan-Tompkins ECG processing pipeline.

Covers:
  - LowPassFilter / HighPassFilter Z-domain functions (backward-compat)
  - low_pass_difference_equation: correctness of the fixed formula
  - high_pass_difference_equation: correctness of the fixed formula
  - Derivative / Squaring / MovingWindowIntegration (unchanged utils)
  - pipeline_delay: sanity checks
  - evaluate(): TP/FP/FN metrics
  - detect_qrs_pan_tompkins(): smoke test + basic accuracy on a synthetic signal
"""

import math
import numpy as np
import pytest

from Filter import (
    HighPassFilter,
    LowPassFilter,
    differentialEquation,
    highPassDifferenceEquation,
    low_pass_difference_equation,
    high_pass_difference_equation,
    pipeline_delay,
)
from utils import Derivative, MovingWindowIntegration, Squaring
from evaluate import evaluate


# ===========================================================================
# LowPassFilter / HighPassFilter — Z-domain (backward-compat, no change)
# ===========================================================================

def test_low_pass_filter_known_value():
    # H(z) = ((1 - z^-6)^2) / ((1 - z^-1)^2)  with z=2
    expected = ((1 - 2**-6) ** 2) / ((1 - 2**-1) ** 2)
    assert math.isclose(LowPassFilter(2), expected)


def test_high_pass_filter_known_value():
    # H(z) = (1 - z^-32) / (1 - z^-1)  with z=2
    expected = (1 - 2**-32) / (1 - 2**-1)
    assert math.isclose(HighPassFilter(2), expected)


# ===========================================================================
# low_pass_difference_equation — formula correctness (fixed sign)
# ===========================================================================

def test_lpf_length():
    signal = [0.0] * 50
    out = low_pass_difference_equation(signal, fs=200.0)
    assert len(out) == 50


def test_lpf_zeros_in_zeros_out():
    signal = [0.0] * 50
    out = low_pass_difference_equation(signal, fs=200.0)
    assert all(v == 0.0 for v in out)


def test_lpf_warmup_zeros():
    # Before index d2, there is no full history; output must be 0
    signal = [1.0] * 100
    out = low_pass_difference_equation(signal, fs=200.0)
    d2 = round(0.060 * 200.0)
    assert all(v == 0.0 for v in out[:d2])


def test_lpf_positive_x_n_d2_sign():
    """
    The corrected LPF has +x[n-d2].  A constant input through the filter
    must settle to a positive (non-negative) steady state, not oscillate
    into a large negative region as the old (sign-flipped) version did.
    """
    signal = [1.0] * 500
    out = low_pass_difference_equation(signal, fs=200.0)
    # Steady-state: all values after d2 should be non-negative
    d2 = round(0.060 * 200.0)
    assert all(v >= -1e-9 for v in out[d2:]), (
        "LPF output went negative — x[n-d2] sign is still wrong"
    )


def test_lpf_nonzero_on_step():
    """
    LPF must produce nonzero output on a signal that changes.
    Feed a ramp that starts at 0 then grows, which has a non-zero
    second difference and will produce nonzero output after warmup.
    """
    fs = 200.0
    d2 = round(0.060 * fs)
    # Signal that is constant 0 for first d2 samples then steps to 1
    signal = [0.0] * d2 + [1.0] * 500
    out = low_pass_difference_equation(signal, fs=fs)
    # After the step there should be nonzero activity
    assert any(abs(v) > 1e-9 for v in out[d2:])


# Backward-compat wrapper
def test_differential_equation_wrapper():
    signal = [0.0] * 50
    out = differentialEquation(len(signal), signal, fs=200.0)
    assert len(out) == 50
    assert all(v == 0.0 for v in out)


# ===========================================================================
# high_pass_difference_equation — formula correctness
# ===========================================================================

def test_hpf_length():
    signal = [0.0] * 100
    out = high_pass_difference_equation(signal, fs=200.0)
    assert len(out) == 100


def test_hpf_zeros_in_zeros_out():
    signal = [0.0] * 100
    out = high_pass_difference_equation(signal, fs=200.0)
    assert all(v == 0.0 for v in out)


def test_hpf_warmup_zeros():
    # Running-mean HPF: output is 0 for the first d_mid samples because
    # the delayed tap x[i-d_mid] is not yet available.
    signal = [1.0] * 200
    out = high_pass_difference_equation(signal, fs=200.0)
    d_mid = round(0.080 * 200.0)
    assert all(v == 0.0 for v in out[:d_mid])


def test_hpf_blocks_dc():
    """
    A true high-pass filter must attenuate DC (constant input).
    After a long transient the steady-state output must be near zero.
    """
    signal = [1.0] * 2000
    out = high_pass_difference_equation(signal, fs=200.0)
    # Check last 100 samples after initial transient
    tail = out[-100:]
    assert max(abs(v) for v in tail) < 1.0, (
        "HPF does not attenuate DC — formula is still wrong"
    )


# Backward-compat wrapper
def test_high_pass_difference_equation_wrapper():
    signal = [0.0] * 100
    out = highPassDifferenceEquation(signal, fs=200.0)
    assert len(out) == 100


# ===========================================================================
# pipeline_delay — sanity checks
# ===========================================================================

def test_pipeline_delay_positive():
    assert pipeline_delay(200.0) > 0


def test_pipeline_delay_scales_with_fs():
    d_200 = pipeline_delay(200.0)
    d_400 = pipeline_delay(400.0)
    # Roughly linear: delay at 400 Hz should be about twice that at 200 Hz
    assert 1.5 * d_200 < d_400 < 2.5 * d_200


def test_pipeline_delay_custom_window():
    d_default = pipeline_delay(200.0)
    d_big_window = pipeline_delay(200.0, integration_window=100)
    assert d_big_window > d_default


# ===========================================================================
# Derivative
# ===========================================================================

def test_derivative_length():
    signal = [float(i) for i in range(50)]
    out = Derivative(signal)
    assert len(out) == 50


def test_derivative_zeros_in_zeros_out():
    signal = [0.0] * 50
    out = Derivative(signal)
    assert all(v == 0.0 for v in out)


def test_derivative_warmup_zeros():
    signal = [1.0] * 50
    out = Derivative(signal)
    assert all(v == 0.0 for v in out[:4])


def test_derivative_constant_signal_is_zero():
    signal = [3.5] * 50
    out = Derivative(signal)
    assert all(math.isclose(v, 0.0) for v in out[4:])


def test_derivative_known_value():
    signal = [0.0] * 20
    signal[4] = 8.0
    out = Derivative(signal)
    # y[4] = (2*8 + 0 - 0 - 0) / 8 = 2.0
    assert math.isclose(out[4], 2.0)


# ===========================================================================
# Squaring
# ===========================================================================

def test_squaring_length():
    assert len(Squaring([1.0, -2.0, 3.0])) == 3


def test_squaring_non_negative():
    out = Squaring([-5.0, -1.0, 0.0, 1.0, 5.0])
    assert all(v >= 0.0 for v in out)


def test_squaring_known_values():
    assert Squaring([1.0, -2.0, 3.0, -4.0]) == [1.0, 4.0, 9.0, 16.0]


def test_squaring_zeros():
    assert all(v == 0.0 for v in Squaring([0.0] * 10))


# ===========================================================================
# MovingWindowIntegration
# ===========================================================================

def test_mwi_length():
    assert len(MovingWindowIntegration([1.0] * 50, window_size=10)) == 50


def test_mwi_zeros_in_zeros_out():
    out = MovingWindowIntegration([0.0] * 50, window_size=10)
    assert all(v == 0.0 for v in out)


def test_mwi_known_values():
    signal = [1.0, 2.0, 3.0, 4.0, 5.0]
    out = MovingWindowIntegration(signal, window_size=3)
    assert out[:2] == [0.0, 0.0]
    assert math.isclose(out[2], 2.0)
    assert math.isclose(out[3], 3.0)
    assert math.isclose(out[4], 4.0)


def test_mwi_window_size_1():
    signal = [1.0, 2.0, 3.0]
    out = MovingWindowIntegration(signal, window_size=1)
    for a, b in zip(signal, out):
        assert math.isclose(a, b)


def test_mwi_constant_signal():
    out = MovingWindowIntegration([5.0] * 50, window_size=10)
    assert all(math.isclose(v, 5.0) for v in out[9:])


def test_mwi_warmup_zeros():
    out = MovingWindowIntegration([1.0] * 50, window_size=10)
    assert all(v == 0.0 for v in out[:9])


# ===========================================================================
# evaluate() — TP/FP/FN metrics
# ===========================================================================

def test_evaluate_perfect_detection():
    ref = np.array([100, 200, 300, 400], dtype=np.int64)
    det = ref.copy()
    m = evaluate(det, ref, fs=200.0)
    assert m["TP"] == 4
    assert m["FP"] == 0
    assert m["FN"] == 0
    assert math.isclose(m["Se"], 1.0)
    assert math.isclose(m["PPV"], 1.0)
    assert math.isclose(m["DER"], 0.0)


def test_evaluate_all_missed():
    ref = np.array([100, 200, 300], dtype=np.int64)
    det = np.array([], dtype=np.int64)
    m = evaluate(det, ref, fs=200.0)
    assert m["TP"] == 0
    assert m["FN"] == 3
    assert m["Se"] == 0.0


def test_evaluate_all_false_positive():
    ref = np.array([100, 200], dtype=np.int64)
    det = np.array([500, 600, 700], dtype=np.int64)
    m = evaluate(det, ref, fs=200.0)
    assert m["TP"] == 0
    assert m["FP"] == 3
    assert m["FN"] == 2
    assert m["PPV"] == 0.0


def test_evaluate_within_tolerance():
    ref = np.array([100, 300], dtype=np.int64)
    det = np.array([105, 295], dtype=np.int64)   # 5 samples off at fs=200 → 25 ms < 150 ms
    m = evaluate(det, ref, fs=200.0, tolerance_sec=0.150)
    assert m["TP"] == 2
    assert m["FP"] == 0
    assert m["FN"] == 0


def test_evaluate_outside_tolerance():
    ref = np.array([100], dtype=np.int64)
    det = np.array([200], dtype=np.int64)  # 100 samples at fs=200 → 500 ms > 150 ms
    m = evaluate(det, ref, fs=200.0, tolerance_sec=0.150)
    assert m["TP"] == 0
    assert m["FP"] == 1
    assert m["FN"] == 1


# ===========================================================================
# detect_qrs_pan_tompkins() — synthetic signal smoke test
# ===========================================================================

def _make_synthetic_ecg(fs: float, n_beats: int, bpm: float = 60.0) -> tuple:
    """
    Build a minimal synthetic ECG: Gaussian QRS pulses at a fixed rate.

    Returns (signal, true_r_peaks).
    """
    rr = round(60.0 / bpm * fs)
    total = rr * (n_beats + 1)
    signal = np.zeros(total)
    r_peaks = []
    for k in range(n_beats):
        center = rr * (k + 1)
        r_peaks.append(center)
        width = round(0.010 * fs)  # 10 ms Gaussian width
        for j in range(max(0, center - 4 * width), min(total, center + 4 * width)):
            signal[j] += np.exp(-0.5 * ((j - center) / width) ** 2)
    return signal, np.array(r_peaks, dtype=np.int64)


def test_detect_qrs_returns_array():
    from detector import detect_qrs_pan_tompkins

    fs = 200.0
    sig, _ = _make_synthetic_ecg(fs, n_beats=5, bpm=60.0)
    result = detect_qrs_pan_tompkins(sig, fs)
    assert isinstance(result, np.ndarray)


def test_detect_qrs_finds_most_peaks():
    """Detector must find at least 70% of synthetic beats (loose tolerance)."""
    from detector import detect_qrs_pan_tompkins

    fs = 200.0
    n_beats = 8
    sig, true_peaks = _make_synthetic_ecg(fs, n_beats=n_beats, bpm=70.0)
    detected = detect_qrs_pan_tompkins(sig, fs)
    metrics = evaluate(detected, true_peaks, fs=fs, tolerance_sec=0.150)
    assert metrics["Se"] >= 0.70, (
        f"Sensitivity too low on synthetic signal: Se={metrics['Se']:.3f}"
    )


def test_detect_qrs_no_false_excess():
    """Detector must not produce more than 3× the true beat count (sanity)."""
    from detector import detect_qrs_pan_tompkins

    fs = 200.0
    sig, true_peaks = _make_synthetic_ecg(fs, n_beats=6, bpm=60.0)
    detected = detect_qrs_pan_tompkins(sig, fs)
    assert len(detected) <= 3 * len(true_peaks)


def test_detect_qrs_empty_signal():
    # An all-zero signal has no local peaks (strict inequality in peak finder),
    # so the detector must return an empty array.
    from detector import detect_qrs_pan_tompkins

    result = detect_qrs_pan_tompkins(np.zeros(500), fs=200.0)
    assert len(result) == 0, (
        f"Expected 0 peaks on zero signal, got {len(result)}: {result[:5]}"
    )
