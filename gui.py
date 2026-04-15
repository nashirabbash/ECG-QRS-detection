"""
ECG Processing GUI — Pan-Tompkins pipeline visualiser.

Two data modes are supported:

  beat_snippet    — CSV beat-segment dataset (MIT-BIH 187-sample rows).
                    Preprocessing stages are shown, but BPM is marked
                    INVALID because the signal is not a continuous recording.

  continuous      — WFDB record (.hea / .dat / .atr).
                    Full Pan-Tompkins adaptive detector is used and BPM
                    is computed from genuine RR intervals.

Use "Load Beat Dataset (CSV)" or "Load Continuous Record (WFDB)" from the
File menu to switch modes.
"""

import tkinter as tk
from tkinter import filedialog, ttk, messagebox
from typing import List, Optional
import os

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import numpy as np

from Filter import low_pass_difference_equation, high_pass_difference_equation
from utils import Derivative, MovingWindowIntegration, Squaring


# ---------------------------------------------------------------------------
# Signal processing helpers
# ---------------------------------------------------------------------------

def _process_stages(signal: List[float], fs: float) -> dict:
    """Run the corrected Pan-Tompkins preprocessing pipeline."""
    integration_window = round(0.150 * fs)  # 150 ms, fs-derived — not hardcoded
    low_pass = low_pass_difference_equation(list(signal), fs=fs)
    band_pass = high_pass_difference_equation(low_pass, fs=fs)
    derivative = Derivative(band_pass)
    squared = Squaring(derivative)
    integrated = MovingWindowIntegration(squared, integration_window)
    return {
        "raw": list(signal),
        "low_pass": low_pass,
        "band_pass": band_pass,
        "derivative": derivative,
        "squared": squared,
        "integrated": integrated,
    }


def _detect_r_peaks_simple(
    integrated: List[float],
    sample_rate: float = 360.0,
    min_distance_sec: float = 0.4,
) -> List[int]:
    """
    Simple threshold-based R-peak detector.
    Used only in beat_snippet mode (where adaptive detection is not valid
    anyway due to artificially concatenated signal).
    """
    if not integrated:
        return []
    min_distance = int(min_distance_sec * sample_rate)
    peak_value = max(integrated)
    if peak_value == 0:
        return []
    threshold = peak_value * 0.4
    peaks: List[int] = []
    i = 1
    while i < len(integrated) - 1:
        if (
            integrated[i] > threshold
            and integrated[i] >= integrated[i - 1]
            and integrated[i] >= integrated[i + 1]
        ):
            if not peaks or (i - peaks[-1]) >= min_distance:
                peaks.append(i)
        i += 1
    return peaks


def _calculate_bpm(r_peaks: List[int], sample_rate: float = 360.0) -> float:
    if len(r_peaks) < 2:
        return 0.0
    intervals = [r_peaks[k + 1] - r_peaks[k] for k in range(len(r_peaks) - 1)]
    return (sample_rate / (sum(intervals) / len(intervals))) * 60.0


def _make_canvas(parent, figsize=(10, 4)) -> tuple:
    fig = Figure(figsize=figsize, dpi=100)
    fig.patch.set_facecolor("#1e1e2e")
    canvas = FigureCanvasTkAgg(fig, master=parent)
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=4, pady=4)
    return fig, canvas


def _style_ax(ax):
    ax.set_facecolor("#1e1e2e")
    ax.tick_params(colors="#cccccc")
    ax.set_xlabel("Time (s)", color="#cccccc")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444466")
    ax.grid(True, alpha=0.2, color="#666688")


DISPLAY_DURATION_SEC = 10.0


# ---------------------------------------------------------------------------
# Main application class
# ---------------------------------------------------------------------------

class ECGApp:
    def __init__(self, root: tk.Tk, sample_rate: float = 360.0):
        self.root = root
        self.root.title("ECG Processing — Pan-Tompkins")
        self.sample_rate = sample_rate

        # Data state
        self._dataset = None          # pandas DataFrame (beat_snippet mode)
        self._cont_signal = None      # np.ndarray (continuous mode)
        self._cont_fs: float = 128.0
        self._cont_ref_peaks = None   # np.ndarray of reference R-peaks
        self._data_mode: str = "none" # "none" | "beat_snippet" | "continuous"
        self._current_view = "band_pass"
        self._row_index = 0

        self._build_menu()
        self._build_status()
        self._build_tabs()

    # ------------------------------------------------------------------
    # Layout builders
    # ------------------------------------------------------------------

    def _build_menu(self):
        menubar = tk.Menu(self.root)

        # File menu
        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="Load Beat Dataset (CSV)…", command=self._open_csv)
        file_menu.add_command(label="Load Continuous Record (WFDB)…", command=self._open_wfdb)
        menubar.add_cascade(label="File", menu=file_menu)

        # Filter menu — each item now maps to its actual stage
        filter_menu = tk.Menu(menubar, tearoff=0)
        filter_menu.add_command(
            label="Low-pass",
            command=lambda: self._set_view("low_pass"),
        )
        filter_menu.add_command(
            label="Band-pass (LPF + HPF)",
            command=lambda: self._set_view("band_pass"),
        )
        menubar.add_cascade(label="Filter", menu=filter_menu)

        # Processing menu
        proc_menu = tk.Menu(menubar, tearoff=0)
        proc_menu.add_command(label="Derivative", command=lambda: self._set_view("derivative"))
        proc_menu.add_command(label="Squared",    command=lambda: self._set_view("squared"))
        proc_menu.add_command(label="Integrated", command=lambda: self._set_view("integrated"))
        menubar.add_cascade(label="Processing", menu=proc_menu)

        # QRS menu
        qrs_menu = tk.Menu(menubar, tearoff=0)
        qrs_menu.add_command(label="Show Raw + Peaks", command=lambda: self._set_view("raw"))
        menubar.add_cascade(label="QRS", menu=qrs_menu)

        self.root.config(menu=menubar)

    def _build_status(self):
        status_bar = tk.Frame(self.root, bd=1, relief=tk.SUNKEN)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

        self.bpm_var = tk.StringVar(value="BPM: --")
        self.mode_var = tk.StringVar(value="Mode: no data loaded")

        tk.Label(status_bar, textvariable=self.bpm_var, anchor="w", padx=8).pack(side=tk.LEFT)
        tk.Label(status_bar, text=" | ", fg="#888888").pack(side=tk.LEFT)
        tk.Label(status_bar, textvariable=self.mode_var, anchor="w", padx=4, fg="#aaaaff").pack(
            side=tk.LEFT
        )

    def _build_tabs(self):
        notebook = ttk.Notebook(self.root)
        notebook.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        # Tab 1: single-stage view (selected via Filter/Processing menu)
        tab_processing = tk.Frame(notebook, bg="#1e1e2e")
        notebook.add(tab_processing, text="  Processing  ")
        self._fig_proc, self._canvas_proc = _make_canvas(tab_processing)
        self._ax_proc = self._fig_proc.add_subplot(111)

        # Tab 2: raw ECG with R-peak markers
        tab_raw = tk.Frame(notebook, bg="#1e1e2e")
        notebook.add(tab_raw, text="  Raw ECG + Peaks  ")
        self._fig_raw, self._canvas_raw = _make_canvas(tab_raw)
        self._ax_raw = self._fig_raw.add_subplot(111)

        # Tab 3: full pipeline overview (5 panels stacked)
        tab_pipeline = tk.Frame(notebook, bg="#1e1e2e")
        notebook.add(tab_pipeline, text="  Full Pipeline  ")
        self._fig_pipeline, self._canvas_pipeline = _make_canvas(
            tab_pipeline, figsize=(10, 10)
        )
        self._axes_pipeline = self._fig_pipeline.subplots(5, 1, sharex=True)

    # ------------------------------------------------------------------
    # File loading
    # ------------------------------------------------------------------

    def _open_csv(self):
        path = filedialog.askopenfilename(
            title="Open Beat Dataset (CSV)",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if path:
            self._load_csv(path)

    def _open_wfdb(self):
        path = filedialog.askopenfilename(
            title="Open WFDB Header (.hea)",
            filetypes=[("WFDB header", "*.hea"), ("All files", "*.*")],
        )
        if path:
            record_path = os.path.splitext(path)[0]
            self._load_wfdb(record_path)

    def _load_csv(self, path: str):
        try:
            import pandas as pd
            self._dataset = pd.read_csv(path, header=None)
            self._data_mode = "beat_snippet"
            self._row_index = 0
            self.mode_var.set("Mode: beat-snippet dataset  [BPM invalid — not continuous]")
            self._refresh()
        except Exception as exc:
            messagebox.showerror("Load error", str(exc))

    def _load_wfdb(self, record_path: str):
        try:
            from continuous_loader import load_signal, load_annotations

            signal, fs, lead = load_signal(record_path)
            try:
                ref = load_annotations(record_path)
            except Exception:
                ref = None

            self._cont_signal = signal
            self._cont_fs = fs
            self._cont_ref_peaks = ref
            self.sample_rate = fs
            self._data_mode = "continuous"
            ref_info = f"  {len(ref)} ref peaks" if ref is not None else "  no annotations"
            self.mode_var.set(
                f"Mode: continuous record  lead={lead}  fs={fs:.0f} Hz{ref_info}"
            )
            self._refresh()
        except Exception as exc:
            messagebox.showerror("Load error", str(exc))

    # ------------------------------------------------------------------
    # Refresh / render
    # ------------------------------------------------------------------

    def _set_view(self, view: str):
        self._current_view = view
        self._refresh()

    def _refresh(self):
        if self._data_mode == "none":
            return

        if self._data_mode == "beat_snippet":
            self._refresh_beat_snippet()
        else:
            self._refresh_continuous()

    def _refresh_beat_snippet(self):
        from readDataset import get_signal_for_duration

        signal = get_signal_for_duration(
            self._dataset,
            start_row=self._row_index,
            duration_sec=DISPLAY_DURATION_SEC,
            sample_rate=self.sample_rate,
        )
        fs = self.sample_rate
        stages = _process_stages(signal, fs)
        time_axis = [i / fs for i in range(len(signal))]

        r_peaks = _detect_r_peaks_simple(stages["integrated"], fs)
        # BPM is NOT valid for beat-snippet data
        self.bpm_var.set("BPM: INVALID (beat-snippet data)")

        self._draw_processing(stages, time_axis, r_peaks)
        self._draw_raw(stages["raw"], time_axis, r_peaks)
        self._draw_pipeline(stages, time_axis, r_peaks)

    def _refresh_continuous(self):
        from detector import detect_qrs_pan_tompkins

        fs = self._cont_fs
        # Show a 10-second window from the start for responsiveness
        n_display = round(DISPLAY_DURATION_SEC * fs)
        segment = self._cont_signal[:n_display]

        stages = _process_stages(segment.tolist(), fs)
        time_axis = [i / fs for i in range(len(segment))]

        r_peaks_arr = detect_qrs_pan_tompkins(segment, fs)
        r_peaks = r_peaks_arr.tolist()

        bpm = _calculate_bpm(r_peaks, fs)
        self.bpm_var.set(f"BPM: {bpm:.1f}" if bpm else "BPM: -- (too few peaks)")

        self._draw_processing(stages, time_axis, r_peaks)
        self._draw_raw(stages["raw"], time_axis, r_peaks)
        self._draw_pipeline(stages, time_axis, r_peaks)

    def _draw_processing(self, stages, time_axis, r_peaks):
        ax = self._ax_proc
        ax.clear()
        _style_ax(ax)

        plot_signal = stages.get(self._current_view, stages["raw"])

        ax.plot(time_axis, plot_signal, color="#4fc3f7", linewidth=1.0)

        for idx in r_peaks:
            if 0 <= idx < len(plot_signal):
                ax.scatter(
                    time_axis[idx],
                    plot_signal[idx],
                    color="#ff8c00",
                    s=36,
                    zorder=4,
                    label="_nolegend_",
                )

        view_labels = {
            "raw": "Raw ECG",
            "low_pass": "Low-pass filtered",
            "band_pass": "Band-pass filtered (LPF + HPF)",
            "derivative": "Derivative",
            "squared": "Squared",
            "integrated": "Moving-window integrated",
        }
        ax.set_title(view_labels.get(self._current_view, self._current_view), color="#cccccc", pad=6)

        sig_min, sig_max = min(plot_signal), max(plot_signal)
        margin = (sig_max - sig_min) * 0.15 or 0.1
        ax.set_xlim(0, DISPLAY_DURATION_SEC)
        ax.set_ylim(sig_min - margin, sig_max + margin)

        self._canvas_proc.draw()

    def _draw_raw(self, raw_signal, time_axis, r_peaks: Optional[List[int]] = None):
        ax = self._ax_raw
        ax.clear()
        _style_ax(ax)

        ax.plot(time_axis, raw_signal, color="#a8d8a8", linewidth=0.9)

        if r_peaks:
            for idx in r_peaks:
                if 0 <= idx < len(raw_signal):
                    ax.scatter(
                        time_axis[idx],
                        raw_signal[idx],
                        color="#ff8c00",
                        s=50,
                        zorder=5,
                        marker="o",
                    )

        sig_min, sig_max = min(raw_signal), max(raw_signal)
        margin = (sig_max - sig_min) * 0.15 or 0.1
        ax.set_xlim(0, DISPLAY_DURATION_SEC)
        ax.set_ylim(sig_min - margin, sig_max + margin)
        ax.set_title("Raw ECG + Detected R-peaks (orange dots)", color="#cccccc", pad=6)

        self._canvas_raw.draw()

    def _draw_pipeline(self, stages, time_axis, r_peaks: Optional[List[int]] = None):
        """Draw all 5 processing stages stacked in the Pipeline tab.

        Note: r_peaks are refined positions in the raw signal.
        For the integrated panel, we find peaks in the integrated signal itself.
        """
        from detector import _find_local_peaks

        panel_config = [
            ("raw",        "Raw ECG",             "#a8d8a8"),
            ("band_pass",  "Band-pass (LPF+HPF)", "#4fc3f7"),
            ("derivative", "Derivative",          "#ce93d8"),
            ("squared",    "Squared",             "#ffcc80"),
            ("integrated", "Integrated (MWI)",    "#ef9a9a"),
        ]

        # Find peaks in integrated signal for separate marking
        integrated_peaks = []
        if "integrated" in stages:
            integrated_peaks = _find_local_peaks(
                np.asarray(stages["integrated"]),
                refractory=round(0.200 * self.sample_rate)
            )

        for ax, (key, label, color) in zip(self._axes_pipeline, panel_config):
            ax.clear()
            ax.set_facecolor("#1e1e2e")
            ax.tick_params(colors="#cccccc", labelsize=7)
            for spine in ax.spines.values():
                spine.set_edgecolor("#444466")
            ax.grid(True, alpha=0.15, color="#666688")

            sig = stages.get(key, stages["raw"])
            ax.plot(time_axis, sig, color=color, linewidth=0.8)
            ax.set_ylabel(label, color="#cccccc", fontsize=7, labelpad=3)
            ax.set_xlim(0, DISPLAY_DURATION_SEC)

            # Mark peaks appropriately for each panel
            if key == "raw" and r_peaks:
                # Raw panel: mark refined R-peaks
                for idx in r_peaks:
                    if 0 <= idx < len(sig):
                        ax.scatter(
                            time_axis[idx],
                            sig[idx],
                            color="#ff8c00",
                            s=30,
                            zorder=5,
                        )
            elif key == "integrated" and integrated_peaks:
                # Integrated panel: mark peaks in integrated signal
                for idx in integrated_peaks:
                    if 0 <= idx < len(sig):
                        ax.scatter(
                            time_axis[idx],
                            sig[idx],
                            color="#ff8c00",
                            s=25,
                            zorder=5,
                        )

        self._axes_pipeline[-1].set_xlabel("Time (s)", color="#cccccc", fontsize=8)
        self._fig_pipeline.tight_layout(pad=0.5)
        self._canvas_pipeline.draw()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def window(
    dataset_path: str = "",
    record_path: str = "",
    sample_rate: float = 360.0,
    show: bool = True,
) -> tk.Tk:
    """
    Launch the ECG GUI.

    Parameters
    ----------
    dataset_path : str
        Path to a CSV beat-segment dataset (optional).
    record_path : str
        Path to a WFDB record without extension (optional).
        Takes priority over dataset_path when both are given.
    sample_rate : float
        Sample rate used when loading a CSV dataset (default 360 Hz).
    show : bool
        Call root.mainloop() if True.
    """
    root = tk.Tk()
    root.geometry("960x560")
    app = ECGApp(root, sample_rate=sample_rate)

    if record_path:
        app._load_wfdb(record_path)
    elif dataset_path:
        app._load_csv(dataset_path)

    if show:
        root.mainloop()
    return root
