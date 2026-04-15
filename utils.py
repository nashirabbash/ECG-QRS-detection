def Derivative(signal):
    """Compute the discrete derivative stage used in ECG preprocessing.

    Formula:
    y[t] = (2*x[t] + x[t-1] - x[t-3] - 2*x[t-4]) / 8
    """
    y = [0.0] * len(signal)

    for t in range(4, len(signal)):
        y[t] = (
            2 * signal[t]
            + signal[t - 1]
            - signal[t - 3]
            - 2 * signal[t - 4]
        ) / 8.0
    return y

def Squaring (signal):
    """Compute the squaring stage used in ECG preprocessing.

    Formula:
    y[t] = x[t]^2
    """
    return [x ** 2 for x in signal]

def MovingWindowIntegration(signal, window_size):
    """
    Formula: y[t] = (1/N) * [x(t(N-1)) + x(t(N-2)) + ... + x(t)]
    """
    y = [0.0] * len(signal)
    window_sum = 0.0
    for t in range(len(signal)):
        window_sum += signal[t]
        if t >= window_size:
            window_sum -= signal[t - window_size]
        if t >= window_size - 1:
            y[t] = window_sum / window_size
    return y

def get_BPM_value():
    """Return the BPM value used in the dataset."""
    return 360.0
