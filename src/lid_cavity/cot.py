"""Location-aware COT labels using fixed reference centres in exporter coordinates."""

import ast
import re

import numpy as np
import pandas as pd

DEFAULT_CENTERS = ((50.0, 0.0), (50.0, 50.0), (0.0, 50.0))
MARKER = re.compile(r"c\+(?!\d)")


def corner_code(label: str, count: int = 3) -> tuple[int, ...]:
    """0/1/2 = capped count; 3 = b++ anywhere within a corner's parentheses."""
    result = []
    for corner in range(count):
        matches = list(re.finditer(rf"c\+{corner}(?!\d)", label))
        has_saddle = False
        for match in matches:
            cursor = match.end()
            if cursor < len(label) and label[cursor] == "(":
                depth, end = 1, cursor + 1
                while end < len(label) and depth:
                    depth += (label[end] == "(") - (label[end] == ")")
                    end += 1
                if depth:
                    raise ValueError("unbalanced COT parentheses")
                has_saddle |= "b++" in label[cursor:end]
        result.append(3 if has_saddle else min(2, len(matches)))
    return tuple(result)


def reduced_label(label: str) -> str:
    start = label.find("B+{")
    if start < 0:
        raise ValueError("missing B+{...} outer COT")
    depth, end = 1, start + 3
    while end < len(label) and depth:
        depth += (label[end] == "{") - (label[end] == "}")
        end += 1
    if depth:
        raise ValueError("unbalanced COT braces")
    return label[start + 3 : end - 1].replace("L-", "c-").replace("(s+,c-)", "")


def annotate(frame: pd.DataFrame, *, centers=DEFAULT_CENTERS, reduce=False):
    centers = np.asarray(centers, dtype=float)
    if centers.ndim != 2 or centers.shape[1] != 2 or not len(centers):
        raise ValueError("centers must have shape (number_of_corners, 2)")
    if not np.isfinite(centers).all() or len(np.unique(centers, axis=0)) != len(centers):
        raise ValueError("centers must be finite and distinct")
    result = frame.copy()
    labels, codes, statuses = [], [], []
    for row in frame.itertuples():
        try:
            if pd.isna(row.cot) or str(row.cot).strip().lower() == "error":
                raise ValueError("exporter_error")
            cot = str(row.cot)
            coordinates = np.asarray(ast.literal_eval(str(row.info)), dtype=float)
            if coordinates.size == 0:
                coordinates = np.empty((0, 2))
            if coordinates.shape != (len(MARKER.findall(cot)), 2):
                raise ValueError("coordinate_count_mismatch")
            if not np.isfinite(coordinates).all():
                raise ValueError("nonfinite_coordinate")
            distances = np.sum((coordinates[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            nearest = distances.argmin(axis=1)
            if len(centers) > 1 and np.any(
                np.isclose(np.sort(distances, axis=1)[:, 0], np.sort(distances, axis=1)[:, 1])
            ):
                raise ValueError("ambiguous_corner")
            labels_iter = iter(nearest)
            label = MARKER.sub(lambda _: f"c+{next(labels_iter)}", cot)
            reduced = reduced_label(label)  # validate the outer syntax even in full mode
            code = corner_code(label, len(centers))
            labels.append(reduced if reduce else label)
            codes.append(code)
            statuses.append("ok")
        except (ValueError, SyntaxError, TypeError) as exc:
            labels.append(None)
            codes.append((pd.NA,) * len(centers))
            statuses.append(str(exc))
    result["state"] = labels
    result["status"] = statuses
    for i in range(len(centers)):
        result[f"c{i}"] = pd.array([code[i] for code in codes], dtype="Int64")
    return result
