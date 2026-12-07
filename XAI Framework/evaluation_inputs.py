"""
Helpers for step 1 with --evaluate: every method times its explanations and
saves, for the evaluation instances, everything the metrics need.
The evaluation (step 2) only reads these files: it never runs a method.
"""
import pickle
import time
from pathlib import Path


def timed(fn, *args, **kwargs):
    """Run fn and return (its result, the seconds it took)."""
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, time.perf_counter() - start


def save_record(output_dir, name, record):
    """Save the evaluation inputs of one method as <output_dir>/evaluation_inputs/<name>.pkl."""
    folder = Path(output_dir) / "evaluation_inputs"
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{name}.pkl", "wb") as f:
        pickle.dump(record, f)