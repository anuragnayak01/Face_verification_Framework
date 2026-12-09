"""Parquet when pyarrow/fastparquet exists, otherwise CSV with the same stem. Callers always pass '.parquet' paths."""
import glob
import os

import pandas as pd


def _has_engine():
    for m in ("pyarrow", "fastparquet"):
        try:
            __import__(m)
            return True
        except ImportError:
            continue
    return False


HAS_PARQUET = _has_engine()


def write_table(df, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if HAS_PARQUET:
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path[:-len(".parquet")] + ".csv", index=False)


def read_table(path):
    if os.path.exists(path):
        return pd.read_parquet(path)
    csv = path[:-len(".parquet")] + ".csv"
    if os.path.exists(csv):
        return pd.read_csv(csv)
    raise FileNotFoundError(path)


def glob_tables(pattern):
    """Glob '*.parquet' pattern; also finds the CSV fallbacks. Returns parquet-style paths (read_table resolves them)."""
    stems = {p[:-len(".parquet")] for p in glob.glob(pattern)}
    stems |= {p[:-len(".csv")] for p in glob.glob(pattern[:-len(".parquet")] + ".csv")}
    return sorted(s + ".parquet" for s in stems)
