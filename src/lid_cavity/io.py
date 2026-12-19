"""Input discovery, strict timestamp handling and optional physical observables."""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .validation import time_axis

OBSERVABLES = ("energy", "enstrophy", "angular_momentum", "parinstrophy")


def _is_cot_tsv(path: Path) -> bool:
    name = path.name
    return (name.endswith(".tsv") or name.endswith(".tsv.gz")) and not (
        name.endswith(".dat.tsv") or name.endswith(".dat.tsv.gz")
    )


def discover_sources(root: Path) -> dict[int, list[Path]]:
    groups = {}
    for path in sorted(root.glob("Re_*")):
        stem = path.name.split(".")[0]
        match = re.match(r"Re_(\d+)(?:_|$)", stem)
        if not match:
            continue
        files = sorted(path.iterdir()) if path.is_dir() else [path]
        files = [p for p in files if p.is_file() and _is_cot_tsv(p)]
        if files:
            groups.setdefault(int(match[1]), []).extend(files)
    if not groups:
        raise ValueError(f"no Re_* TSV sources found under {root}")
    return dict(sorted(groups.items()))


def read_cots(paths: list[Path], *, start=None, end=None) -> pd.DataFrame:
    frames = []
    for path in paths:
        frame = pd.read_csv(path, sep="\t")
        if not {"time", "cot", "info"} <= set(frame.columns):
            raise ValueError(f"{path}: expected time, cot and info columns")
        frame["source_file"] = str(path.resolve())
        frame["source_row"] = np.arange(2, len(frame) + 2)
        frames.append(frame)
    frame = pd.concat(frames, ignore_index=True).sort_values("time", kind="stable")
    time_axis(frame.time, uniform=False)
    return select_window(frame, start=start, end=end)


def select_window(frame, *, start=None, end=None):
    """Select [start, end); no rounding, interpolation, sorting or row dropping."""
    if start is not None and end is not None and start >= end:
        raise ValueError("start must be smaller than end")
    mask = np.ones(len(frame), dtype=bool)
    if start is not None:
        mask &= frame.time >= start
    if end is not None:
        mask &= frame.time < end
    result = frame.loc[mask].reset_index(drop=True)
    time_axis(result.time, uniform=False)
    return result


def find_energy(root: Path, reynolds: int) -> Path | None:
    if not root.is_dir():
        return None
    candidates = [
        p
        for p in sorted(root.iterdir())
        if p.is_file()
        and (p.name.endswith(".dat.tsv") or p.name.endswith(".dat.tsv.gz"))
        and re.search(rf"Re_?{reynolds}(?=\D|$)", p.name)
    ]
    if len(candidates) > 1:
        plain = [p for p in candidates if p.name.endswith(".dat.tsv")]
        if len(plain) == 1:
            return plain[0]
        raise ValueError(f"multiple energy files for Re={reynolds}: {candidates}")
    return candidates[0] if candidates else None


def merge_energy(frame: pd.DataFrame, path: Path | None, *, tolerance=1e-7):
    """Match each sample to at most one energy record, within explicit tolerance."""
    frame = frame.drop(columns=list(OBSERVABLES), errors="ignore").copy()
    if path is None:
        for name in OBSERVABLES:
            frame[name] = np.nan
        return frame
    energy = pd.read_csv(path, sep=r"\s+", comment="#", header=None)
    if energy.shape[1] != 7:
        raise ValueError(f"{path}: expected seven columns, found {energy.shape[1]}")
    energy = energy.iloc[:, 2:].copy()
    energy.columns = [*OBSERVABLES, "time"]
    # Fortran Ew.d output omits E when a three-digit exponent fills the field.
    # Accept only that unambiguous numeric syntax; do not repair arbitrary text.
    for name in energy:
        if not pd.api.types.is_numeric_dtype(energy[name]):
            energy[name] = (
                energy[name]
                .astype(str)
                .str.replace("D", "E", regex=False)
                .str.replace("d", "e", regex=False)
                .str.replace(r"^([+-]?\d*\.\d+)([+-]\d{3})$", r"\1E\2", regex=True)
            )
    energy = energy.astype(float).sort_values("time")
    time_axis(energy.time, uniform=False)
    if not np.isfinite(energy.to_numpy()).all():
        raise ValueError(f"{path}: nonfinite physical observables")
    _, dt = time_axis(frame.time, uniform=False)
    if not np.isfinite(tolerance) or tolerance < 0 or tolerance >= dt / 2:
        raise ValueError("energy tolerance must be nonnegative and less than half a sample step")
    energy["energy_time"] = energy.time
    result = pd.merge_asof(
        frame.astype({"time": float}), energy, on="time", direction="nearest", tolerance=tolerance
    )
    matched = result.energy_time.dropna()
    if matched.duplicated().any():
        raise ValueError("an energy observation matched multiple COT frames")
    return result
