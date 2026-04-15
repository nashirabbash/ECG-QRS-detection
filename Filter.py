"""
ECG preprocessing filters for the Pan-Tompkins QRS detection pipeline.

All difference equations follow:
  Pan, J. & Tompkins, W. J. (1985). A Real-Time QRS Detection Algorithm.
  IEEE Transactions on Biomedical Engineering, 32(3), 230-236.

The original paper was designed for fs = 200 Hz.  Delay parameters scale
proportionally with fs so the same time constants (in ms) are preserved.

Delay summary (at 200 Hz → at arbitrary fs)
--------------------------------------------
  LPF  : group delay ≈ d1 samples  where d1 = round(0.030 * fs)
  HPF  : delay       = d_mid       where d_mid = round(0.080 * fs)
  Total cascade delay ≈ d1 + d_mid  (used for peak alignment)
"""


# ---------------------------------------------------------------------------
# Time-domain difference equations
# ---------------------------------------------------------------------------

def low_pass_difference_equation(signal, fs: float = 200.0) -> list:
    """
    Pan-Tompkins low-pass filter (causal IIR difference equation).

    Transfer function:  H(z) = (1 - z^(-d1))^2 / (1 - z^(-1))^2

    Difference equation:
        y[n] = 2*y[n-1] - y[n-2] + x[n] - 2*x[n-d1] + x[n-d2]

    where  d1 = round(0.030 * fs),  d2 = round(0.060 * fs).
    At 200 Hz: d1 = 6, d2 = 12.

    Reference: Pan & Tompkins (1985), eq. (1).

    Note: the sign of x[n-d2] is **positive** (a previous version of this
    codebase had it negative, which inverted the filter response).
    """
    d1 = round(0.030 * fs)
    d2 = round(0.060 * fs)
    n = len(signal)
    y = [0.0] * n
    for i in range(d2, n):
        y[i] = (
            2.0 * y[i - 1]
            - y[i - 2]
            + signal[i]
            - 2.0 * signal[i - d1]
            + signal[i - d2]   # sign is +, not -
        )
    return y


def high_pass_difference_equation(signal, fs: float = 200.0) -> list:
    """
    Pan-Tompkins high-pass filter via running-average subtraction.

    For each sample n, the output is:
        y[n] = x[n - d_mid]  -  (1/d_full) * sum_{k=0}^{d_full-1} x[n-k]

    i.e. the signal delayed by d_mid minus the causal running mean over the
    past d_full samples.  This is the moving-average high-pass approach
    from Pan & Tompkins (1985).

    Equivalent recursive form:
        rsum[n] = rsum[n-1] + x[n] - x[n-d_full]
        y[n]    = x[n-d_mid] - rsum[n] / d_full

    where  d_mid  = round(0.080 * fs),  d_full = round(0.160 * fs).
    At 200 Hz: d_mid = 16, d_full = 32.

    Properties
    ----------
    - Blocks DC: for constant x, x[n-d_mid] == rsum/d_full, so y[n] = 0.
    - Delay: d_mid samples.

    Reference: Pan & Tompkins (1985), section II-B.

    Note: the previous implementation used H(z) = (1 - z^(-32)) / (1 - z^(-1))
    which is a running-sum integrator, not a high-pass filter.
    """
    d_mid = round(0.080 * fs)
    d_full = round(0.160 * fs)
    n = len(signal)
    y = [0.0] * n
    rsum = 0.0
    for i in range(n):
        rsum += signal[i]
        if i >= d_full:
            rsum -= signal[i - d_full]
        if i >= d_mid:
            y[i] = signal[i - d_mid] - rsum / d_full
    return y


def pipeline_delay(fs: float = 200.0, integration_window: int = None) -> int:
    """
    Total sample delay introduced by the LPF + HPF + derivative + MWI cascade.

    Used to shift detected peak indices back to the original signal timeline.

    Parameters
    ----------
    fs : float
        Sampling frequency in Hz.
    integration_window : int or None
        Moving-window integration length in samples.  If None, defaults to
        round(0.150 * fs) — the Pan-Tompkins 150 ms window.

    Returns
    -------
    delay : int
        Total delay in samples.
    """
    d1 = round(0.030 * fs)       # LPF group delay ≈ d1
    d_mid = round(0.080 * fs)    # HPF delay
    deriv_delay = 2              # 5-tap derivative: centre tap at index 2
    win = integration_window if integration_window is not None else round(0.150 * fs)
    mwi_delay = win // 2
    return d1 + d_mid + deriv_delay + mwi_delay


# ---------------------------------------------------------------------------
# Z-domain transfer functions (kept for unit tests / educational use)
# ---------------------------------------------------------------------------

def LowPassFilter(z):
    """
    Z-domain LPF:  H(z) = ((1 - z^-6)^2) / ((1 - z^-1)^2)

    Evaluated at a single complex value z (e.g. z = e^(j*omega)).
    Not used in the real-time pipeline.
    """
    return ((1 - z ** (-6)) ** 2) / ((1 - z ** (-1)) ** 2)


def HighPassFilter(z):
    """
    Z-domain HPF:  H(z) = (1 - z^(-32)) / (1 - z^(-1))

    Kept for backward compatibility with existing tests.
    Note: this transfer function represents the *old* (incorrect) high-pass;
    the correct Pan-Tompkins HPF has an additional z^(-16) term.
    """
    return (1 - z ** (-32)) / (1 - z ** (-1))


# ---------------------------------------------------------------------------
# Backward-compatible aliases used by gui.py and test_ecg.py
# ---------------------------------------------------------------------------

def differentialEquation(t, x, fs: float = 200.0) -> list:
    """
    Backward-compatible wrapper for low_pass_difference_equation.

    Old signature: differentialEquation(t, x)  where t = len(x).
    """
    return low_pass_difference_equation(list(x)[:t], fs=fs)


def highPassDifferenceEquation(signal, fs: float = 200.0) -> list:
    """Backward-compatible alias for high_pass_difference_equation."""
    return high_pass_difference_equation(signal, fs=fs)
