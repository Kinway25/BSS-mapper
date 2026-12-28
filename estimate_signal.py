#!/usr/bin/env python3
"""Backward-compatible launcher kept for MATLAB callers.

Equivalent to ``python -m bss_mapper.estimate_signal <study_folder> <recordings_ext.csv>``.
"""

from bss_mapper.estimate_signal import main

if __name__ == "__main__":
    main()
