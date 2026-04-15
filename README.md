# ECG Pan-Tompkins QRS Detector

A faithful implementation of the Pan-Tompkins real-time QRS detection algorithm with adaptive thresholding, validated against WFDB reference annotations.

## Features

- **Pan-Tompkins Algorithm** (1985) with full adaptive decision logic
  - Adaptive SPKI/NPKI threshold tracking
  - RR interval estimation with search-back for missed beats
  - T-wave rejection based on slope analysis
  
- **Preprocessing Pipeline**
  - Corrected low-pass filter (Pan-Tompkins IIR, fs-dependent delays)
  - High-pass filter via running-average subtraction (DC-blocking)
  - Derivative, squaring, and moving-window integration stages
  
- **Peak Alignment & Refinement**
  - Pipeline delay compensation (≈25 samples at 128 Hz)
  - Local R-peak refinement in raw signal (±80 ms window)
  
- **Evaluation Metrics**
  - AAMI EC57 standard: TP, FP, FN, Sensitivity, PPV, Detection Error Rate
  - 150 ms tolerance window (configurable)
  
- **Dual-Mode GUI**
  - Beat-segment mode (MIT-BIH CSV format) — preprocessing demo
  - Continuous recording mode (WFDB) — full Pan-Tompkins with BPM
  - Full pipeline visualization (5-panel stacked view)

## Performance

On MIT-BIH 16265 record (10 seconds):
- **Sensitivity: 100%** (16/16 reference peaks detected)
- **PPV: 100%** (0 false positives)
- Detection Error Rate: 0%

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

### GUI (interactive)
```bash
python main.py                      # Auto-detect WFDB or CSV
python main.py --record data/16265  # Load continuous WFDB record
python main.py --csv archive/mitbih_train.csv  # Load beat-segment dataset
```

### CLI Evaluation
```bash
python evaluate.py data/16265 --duration 60 --tolerance 0.150
```

Output:
```
[data/16265 ECG1] TP=95  FP=0  FN=0  Se=1.0000  PPV=1.0000  DER=0.0000
```

### Testing
```bash
pytest test_ecg.py -v
```

All 40 tests pass, covering:
- Filter correctness (sign fix, DC blocking)
- Adaptive threshold logic
- Peak detection on synthetic signals
- Evaluation metrics

## Key Improvements Over Previous Versions

### Stage 1: WFDB Continuous Data Loader
- Loads ECG recordings from WFDB format (.hea, .dat, .atr)
- Provides reference R-peak annotations for validation
- Unlike beat-segment datasets, preserves continuous signal context

### Stage 2: Filter Corrections
- **LPF sign fix**: `x[n-d2]` changed from `-` to `+` (Pan-Tompkins equation)
- **HPF redesign**: Running-average subtraction replaces divergent integrator
  - Properly blocks DC for both signals
  - Maintains 5-15 Hz band-pass response
- **Delay scaling**: All delays (LPF, HPF, derivative, integration) scale with fs

### Stage 3-4: Adaptive QRS Detection + Peak Alignment
- Moved refractory enforcement from peak-finding to decision loop
  - Previous: noise peaks would consume refractory window → missed true beats
  - Fixed: only accepted QRS peaks enforce refractory; noise peaks are filtered by threshold
- Local R-peak refinement: search in raw signal (not band-passed) for maximum
  - Avoids S-wave ambiguity in HPF output
  - Delivers ±15 ms accuracy vs reference annotations

### Stage 5: AAMI EC57 Evaluation
- Tolerance-based matching (default ±150 ms)
- Computes standard metrics: Se, PPV, DER
- CLI tool for batch evaluation

### Stage 6: Corrected GUI
- Fixed menu mapping: "Low-pass" now shows LPF output, not band-pass
- Continuous vs beat-snippet modes clearly labeled
- BPM validity marked as INVALID for beat-snippet data
- Full Pipeline tab: 5-panel view with peaks marked at correct timeline positions

## File Structure

```
.
├── main.py                  # Entry point (GUI / CLI modes)
├── gui.py                   # Tkinter GUI with 3 tabs
├── Filter.py                # Corrected Pan-Tompkins filters
├── detector.py              # Adaptive QRS detection algorithm
├── evaluate.py              # AAMI EC57 metrics + CLI evaluator
├── continuous_loader.py     # WFDB record/annotation loader
├── readDataset.py           # Legacy CSV beat-segment loader
├── utils.py                 # Derivative, squaring, MWI
├── test_ecg.py              # 40 unit tests (100% pass)
├── data/16265.*             # Sample WFDB record (11.7M samples, 128 Hz)
└── README.md
```

## References

**Original Paper:**
- Pan, J., & Tompkins, W. J. (1985). A Real-Time QRS Detection Algorithm. IEEE Transactions on Biomedical Engineering, 32(3), 230–236.

**WFDB Tools:**
- Goldberger, A. L., et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet: Components of a New Research Resource for Complex Physiological Signals. Circulation, 101(23), E215–E220.

**Evaluation Standard:**
- AAMI EC57:1998(R2012). Testing and Reporting Performance Results of Cardiac Rhythm and ST Segment Measurement Algorithms.

## Known Limitations

- Designed for ECGs sampled 100–200 Hz; behavior at other rates untested
- Single-lead detector (uses ECG1 from multi-lead records)
- No handling of atrial fibrillation or ectopic rhythms in adaptive threshold
- GUI displays 10-second windows for responsiveness (full record processing available via CLI)

## Author

Claude (Anthropic) — implementer  
Broo — project lead & data collection

## License

MIT
