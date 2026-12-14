"""Kept so the commands in the earlier guide still work. It runs train.py.

    python Codes/train_fixed.py --task disease
    python Codes/train_fixed.py --task crop

Use Codes/train.py directly; it takes the same options.
"""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).with_name("train.py")), run_name="__main__")
