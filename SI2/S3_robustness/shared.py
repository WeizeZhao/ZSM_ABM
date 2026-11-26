"""Shared paths and estimation utilities for Study 1 robustness checks."""
import os
import sys
from pathlib import Path

for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key] = "1"
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
CODES = Path(os.environ.get("ZSM_CODES", HERE.parents[1]))
EMP = CODES / "study1_empirical"
RES = EMP / "Results"
CROSS = EMP / "Crosswave" / "Results"
sys.path.insert(0, str(EMP))
import analyze_nonlinearity as wvs
import numpy as np
import pandas as pd


def folder(name):
    target = HERE / "Results" / name
    target.mkdir(parents=True, exist_ok=True)
    return target


def indicator_basis(x):
    return (np.asarray(x).reshape(-1, 1) == np.arange(2, 11)).astype(float)


def add_basis(q, matrix, names):
    for j, name in enumerate(names):
        q[name] = matrix[:, j]


def sample(data, extras):
    return wvs.available_country_sample(data, extras, matrix_zeros=True,
        min_n=wvs.MIN_COUNTRY_N, min_categories=wvs.MIN_INCOME_CATEGORIES)[0]


def match(actual, expected, label, tol=1e-7):
    if not np.allclose(actual, expected, atol=tol, rtol=1e-7, equal_nan=False):
        raise ValueError(f"Mismatch against published output for {label}: {actual} vs {expected}")

