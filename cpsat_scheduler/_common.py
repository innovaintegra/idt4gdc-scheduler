"""Helpers shared by the planning and rolling models."""
import contextlib
import os
import sys


@contextlib.contextmanager
def _quiet():
    """Hide output while importing OR-Tools, which prints a "load <library>..." line for each library
    it loads on Windows."""
    with open(os.devnull, "w") as devnull:
        stdout, stderr = sys.stdout, sys.stderr
        sys.stdout = sys.stderr = devnull
        try:
            yield
        finally:
            sys.stdout, sys.stderr = stdout, stderr


with _quiet():
    from ortools.sat.python import cp_model  # noqa: E402


def estimate_duration(job) -> int:
    """A job's duration in slots: `int_cycles` for CPU jobs, `float_cycles` for GPU jobs."""
    return int(job["int_cycles"] if job["mode"] == "CPU" else job["float_cycles"])


def cast_to_int(values):
    """Round a forecast to whole numbers: the models' coefficients must be integers."""
    return [int(round(v)) for v in values]
