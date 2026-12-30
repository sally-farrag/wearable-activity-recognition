#!/usr/bin/env python3
"""Entry point.

    python main.py train
    python main.py predict --window sample_window.csv
"""

from har.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
