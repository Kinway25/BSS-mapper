#!/usr/bin/env python3
"""Backward-compatible launcher kept for MATLAB callers.

Equivalent to ``python -m bss_mapper <params.json> <bi|mono> <cv_mode>``.
"""

from bss_mapper.cli import main

if __name__ == "__main__":
    main()
