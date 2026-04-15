from pathlib import Path

import pandas as pd


DEFAULT_DATASET_PATH = Path("archive/mitbih_train.csv")
SIGNAL_LENGTH = 187
LABEL_COLUMN_INDEX = 187


def read_dataset(file_path=DEFAULT_DATASET_PATH):
    return pd.read_csv(file_path, header=None)


def get_dataset(file_path=DEFAULT_DATASET_PATH):
    return read_dataset(file_path)


def get_signal_from_row(dataset, row_index=0, signal_length=SIGNAL_LENGTH):
    row = dataset.iloc[row_index, :signal_length]
    return row.astype(float).tolist()


def get_label_from_row(dataset, row_index=0, label_column=LABEL_COLUMN_INDEX):
    return int(float(dataset.iloc[row_index, label_column]))


def get_signal_for_duration(
    dataset,
    start_row: int = 0,
    duration_sec: float = 60.0,
    sample_rate: float = 360.0,
    signal_length: int = SIGNAL_LENGTH,
) -> list:
    """Concatenate rows until the signal covers `duration_sec` seconds."""
    target_samples = int(duration_sec * sample_rate)
    signal: list = []
    total_rows = len(dataset)
    row = start_row
    while len(signal) < target_samples and row < total_rows:
        signal.extend(get_signal_from_row(dataset, row, signal_length))
        row += 1
    return signal[:target_samples]
