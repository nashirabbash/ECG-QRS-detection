"""
Loader for continuous ECG records in WFDB format.

Provides two public functions:
  load_signal(record_path)      -> (signal, sample_rate, lead_name)
  load_annotations(record_path) -> np.ndarray of reference R-peak sample indices

These are the only data sources for which Pan-Tompkins evaluation metrics are
valid.  Beat-segment datasets (e.g. MIT-BIH CSV beat snippets) do NOT provide
a continuous time context, so RR intervals and BPM derived from them are
physiologically meaningless.

Sample usage
------------
    from continuous_loader import load_signal, load_annotations

    signal, fs, lead = load_signal("data/16265")
    r_ref = load_annotations("data/16265")
    print(f"fs={fs} Hz, {len(signal)} samples, {len(r_ref)} reference peaks")
"""

import numpy as np
import wfdb

# Beat annotation symbols from WFDB/MIT-BIH standard.
# Excludes rhythm labels ('+'), noise ('~'), pacemaker ('|'), etc.
BEAT_SYMBOLS = frozenset(
    'N L R B A a J S V r F e j n E / f Q ?'.split()
)


def load_signal(record_path: str, channel: int = 0) -> tuple:
    """
    Load a WFDB record and return one ECG channel as a NumPy array.

    Parameters
    ----------
    record_path : str
        Path to the WFDB record *without* file extension, e.g. ``"data/16265"``.
    channel : int
        Zero-based channel index to load (default 0 → first lead).

    Returns
    -------
    signal : np.ndarray, shape (N,)
        Physical-unit ECG signal (mV).  NaN values (missing samples) are
        replaced with 0.0.
    sample_rate : float
        Sampling frequency in Hz.
    lead_name : str
        Name of the loaded lead (e.g. ``"ECG1"``).
    """
    record = wfdb.rdrecord(record_path, channels=[channel])
    signal = record.p_signal[:, 0].astype(np.float64)
    # Replace any NaNs that may arise from format-212 edge bytes
    signal = np.where(np.isfinite(signal), signal, 0.0)
    return signal, float(record.fs), record.sig_name[0]


def load_annotations(record_path: str, extension: str = "atr") -> np.ndarray:
    """
    Load WFDB beat annotations and return reference R-peak sample indices.

    Non-beat markers (rhythm annotations ``+``, noise ``~``, pacemaker ``|``,
    etc.) are filtered out so only genuine QRS complexes are returned.

    Parameters
    ----------
    record_path : str
        Path to the WFDB record without extension.
    extension : str
        Annotation file extension (default ``"atr"``).

    Returns
    -------
    r_peaks : np.ndarray, shape (M,)
        Sample indices of reference R-peaks, sorted ascending.
    """
    ann = wfdb.rdann(record_path, extension)
    mask = np.array([s in BEAT_SYMBOLS for s in ann.symbol])
    return ann.sample[mask].astype(np.int64)
