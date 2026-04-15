"""
Entry point for the ECG Processing application.

Usage examples
--------------
  # Launch GUI with continuous WFDB record (recommended for Pan-Tompkins)
  python main.py --record data/16265

  # Launch GUI with legacy beat-segment CSV dataset
  python main.py --csv archive/mitbih_train.csv

  # Run the command-line evaluator (no GUI)
  python main.py --evaluate data/16265 --duration 60

  # Default (no arguments): load WFDB record if available, else beat CSV
  python main.py
"""

import argparse
import os


def main():
    parser = argparse.ArgumentParser(description="ECG Pan-Tompkins processor")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--record",
        default=None,
        help="WFDB record path without extension (e.g. data/16265)",
    )
    group.add_argument(
        "--csv",
        default=None,
        help="Beat-segment CSV dataset path (e.g. archive/mitbih_train.csv)",
    )
    group.add_argument(
        "--evaluate",
        default=None,
        metavar="RECORD",
        help="Run CLI evaluation against WFDB annotations (no GUI)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Seconds to process (--evaluate only; default: full record)",
    )
    parser.add_argument(
        "--sample-rate",
        type=float,
        default=360.0,
        help="Sample rate Hz for CSV mode (default 360)",
    )
    args = parser.parse_args()

    if args.evaluate:
        # CLI evaluation mode — no GUI
        import sys
        sys.argv = ["evaluate.py", args.evaluate]
        if args.duration is not None:
            sys.argv += ["--duration", str(args.duration)]
        from evaluate import _cli
        _cli()
        return

    # GUI mode
    from gui import window

    if args.record:
        window(record_path=args.record, show=True)
    elif args.csv:
        window(dataset_path=args.csv, sample_rate=args.sample_rate, show=True)
    else:
        # Auto-detect: prefer continuous record if data/16265.hea exists
        default_record = os.path.join("data", "16265")
        default_csv = os.path.join("archive", "mitbih_train.csv")
        if os.path.exists(default_record + ".hea"):
            window(record_path=default_record, show=True)
        elif os.path.exists(default_csv):
            window(dataset_path=default_csv, sample_rate=args.sample_rate, show=True)
        else:
            window(show=True)


if __name__ == "__main__":
    main()
