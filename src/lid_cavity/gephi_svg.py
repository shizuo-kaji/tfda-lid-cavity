"""Gephi SVG arc/arrowhead reflection and snapshot filename prefix utilities."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

_PATTERNS: dict[str, re.Pattern[str]] = {
    "m202407": re.compile(r".*Re_(\d+)/(\d+)([^\d*]|$)"),
    "m2023": re.compile(r".*Re_(\d+)_20k_snapshot_(\d+)([^\d*]|$)"),
}

ARC_RE = re.compile(
    r"""
    ^\s*
    M\s*(?P<x1>[-+]?\d+(?:\.\d+)?)\s*,\s*(?P<y1>[-+]?\d+(?:\.\d+)?)
    \s*
    A\s*(?P<rx>[-+]?\d+(?:\.\d+)?)\s*,\s*(?P<ry>[-+]?\d+(?:\.\d+)?)
    \s*
    (?P<rot>[-+]?\d+(?:\.\d+)?)\s*,\s*(?P<large>[01])
    \s*
    (?P<sweep>[01])\s*,\s*(?P<x2>[-+]?\d+(?:\.\d+)?)\s*,\s*(?P<y2>[-+]?\d+(?:\.\d+)?)
    \s*$
    """,
    re.VERBOSE,
)


def prefix_from(*, path: str | None = None, index: int = -1, spec: str = "m202407") -> str:
    """Infer a standardized ``Re_<Re>_t<time>`` prefix from a snapshot directory path."""
    if path is None:
        raise ValueError("path must be provided")
    try:
        pattern = _PATTERNS[spec]
    except KeyError as exc:
        raise NotImplementedError(f"spec={spec!r} not supported") from exc
    match = pattern.match(path)
    if match is None:
        raise RuntimeError(f"path={path!r} did not match expected pattern for spec={spec!r}")
    reynolds, slot = match.group(1), match.group(2)
    time = (49 + int(slot)) * 100 + (index + 1) / 100.0
    return f"Re_{reynolds}_t{time:4.2f}"


def normalise_pair_token(tok: str) -> tuple[str, str]:
    """Parse a node-pair token: ``'04'`` (two single digits) or ``'12-15'`` / ``'12:15'``."""
    tok = tok.strip()
    for sep in ("-", ":", ","):
        if sep in tok:
            parts = tok.split(sep)
            if len(parts) == 2 and all(p.strip().isdigit() for p in parts):
                return str(int(parts[0].strip())), str(int(parts[1].strip()))
            raise ValueError(f"invalid pair token: {tok}")
    if len(tok) == 2 and tok.isdigit():
        return str(int(tok[0])), str(int(tok[1]))
    raise ValueError(f"invalid pair token: {tok} (use '04' or '12-15')")


def toggle_sweep_flag(d: str) -> tuple[str, tuple[float, float], tuple[float, float]]:
    match = ARC_RE.match(d)
    if not match:
        raise ValueError(f"unsupported SVG arc path 'd' format: {d}")
    new_sweep = 1 - int(match.group("sweep"))
    x1, y1 = float(match.group("x1")), float(match.group("y1"))
    x2, y2 = float(match.group("x2")), float(match.group("y2"))
    new_d = (
        f"M {match.group('x1')},{match.group('y1')} "
        f"A {match.group('rx')},{match.group('ry')} {match.group('rot')},{match.group('large')} "
        f"{new_sweep},{match.group('x2')},{match.group('y2')}"
    )
    return new_d, (x1, y1), (x2, y2)


def reflect_point_across_line(
    px: float, py: float, ox: float, oy: float, vx: float, vy: float
) -> tuple[float, float]:
    x, y = px - ox, py - oy
    denom = vx * vx + vy * vy
    if denom == 0.0:
        return px, py
    proj = (x * vx + y * vy) / denom
    return (2.0 * proj * vx - x + ox, 2.0 * proj * vy - y + oy)


def _tip_index_triangle(pts: list[tuple[float, float]]) -> int:
    best_i, best_d2 = 0, -1.0
    for i in range(3):
        j, k = [idx for idx in range(3) if idx != i]
        mx = 0.5 * (pts[j][0] + pts[k][0])
        my = 0.5 * (pts[j][1] + pts[k][1])
        d2 = (pts[i][0] - mx) ** 2 + (pts[i][1] - my) ** 2
        if d2 > best_d2:
            best_d2 = d2
            best_i = i
    return best_i


def flip_gephi_svg_arcs(in_svg: Path, out_svg: Path, pair_tokens: list[str]) -> dict[str, int]:
    """Toggle arc sweep flags and reflect matching arrowheads in a Gephi-exported SVG."""
    pairs = [normalise_pair_token(t) for t in pair_tokens]
    wanted_classes = {f"id_{s} id_{t}" for s, t in pairs}
    tree = ET.parse(in_svg)
    root = tree.getroot()
    ns = root.tag.split("}")[0].strip("{") if root.tag.startswith("{") and "}" in root.tag else None
    if ns:
        ET.register_namespace("", ns)

    def qname(tag: str) -> str:
        return f"{{{ns}}}{tag}" if ns else tag

    edges_g = arrows_g = None
    for group in root.iter(qname("g")):
        gid = group.get("id")
        if gid == "edges":
            edges_g = group
        elif gid == "arrows":
            arrows_g = group
    if edges_g is None or arrows_g is None:
        raise RuntimeError("SVG must contain both <g id='edges'> and <g id='arrows'>")

    arrow_by_class: dict[str, list[ET.Element]] = {}
    for poly in arrows_g.findall(qname("polyline")):
        cls = poly.get("class")
        if cls:
            arrow_by_class.setdefault(cls, []).append(poly)

    flipped_paths = adjusted_arrows = 0
    for path_el in edges_g.findall(qname("path")):
        cls = path_el.get("class")
        d_attr = path_el.get("d")
        if cls not in wanted_classes or not d_attr:
            continue
        new_d, (x1, y1), (x2, y2) = toggle_sweep_flag(d_attr)
        path_el.set("d", new_d)
        flipped_paths += 1
        vx, vy = x2 - x1, y2 - y1
        for poly in arrow_by_class.get(cls, []):
            raw_pts = (poly.get("points") or "").strip().split()
            pts = [(float(tok.split(",")[0]), float(tok.split(",")[1])) for tok in raw_pts]
            if len(pts) != 3:
                continue
            ti = _tip_index_triangle(pts)
            tipx, tipy = pts[ti]
            new_pts = [
                (px, py) if i == ti else reflect_point_across_line(px, py, tipx, tipy, vx, vy)
                for i, (px, py) in enumerate(pts)
            ]
            poly.set("points", " ".join(f"{x:.6f},{y:.6f}" for x, y in new_pts))
            adjusted_arrows += 1

    tree.write(out_svg, encoding="utf-8", xml_declaration=True)
    return {"flipped_paths": flipped_paths, "adjusted_arrows": adjusted_arrows}
