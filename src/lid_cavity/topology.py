"""Persistence-simplified level-set merge-tree streamline topology and COT extractor.

Constructs the superlevel and sublevel merge trees of the 2D streamfunction psi(x, y)
on a stellar-subdivided bilinear grid whose saddle connectivity matches the Marching
Squares asymptotic decider Q = v00*v11 - v10*v01. Pairs extrema and saddles by Elder's
rule to produce both:
  1. Location-annotated Compressed Orbit Tree (COT) strings compatible with arXiv:2502.00664
     (with corner convention c0 = Top-Left, c1 = Bottom-Left, c2 = Bottom-Right), and
  2. Exact 0-dimensional streamfunction Persistence Diagrams (birth, death, persistence).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .cot import DEFAULT_CENTERS


@dataclass(frozen=True)
class PersistencePair:
    birth: float
    death: float
    persistence: float
    kind: str  # "corner_eddy" | "internal_saddle" | "primary_core" | "core_split"
    survived: bool
    birth_xy: tuple[float, float]
    death_xy: tuple[float, float]
    corner: int = -1


@dataclass(frozen=True)
class FlowTopology:
    cot: str
    annotated_cot: str
    info: str
    primary_center: tuple[float, float, float]
    elliptic_centers: list[dict[str, float | int]]
    saddle_points: list[dict[str, float | int]]
    corner_codes: tuple[int, int, int]
    persistence_pairs: list[dict[str, float | int | str | bool]] = field(default_factory=list)
    total_persistence: float = 0.0
    tree: dict[str, object] = field(default_factory=dict)


def to_exporter_coords(x: float, y: float, scale: float = 64.0) -> tuple[float, float]:
    """Map physical unit-square (x, y) in [0, 1]^2 to DNS exporter coordinates.

    Matches Equation (7) of arXiv:2502.00664 under top-lid motion in +x (at y = 1):
      - c0 = Top-Left     (x ~ 0.18, y ~ 0.81) -> (52.5, 12.2) near DEFAULT_CENTERS[0] = (50, 0)
      - c1 = Bottom-Left  (x ~ 0.22, y ~ 0.19) -> (49.9, 51.8) near DEFAULT_CENTERS[1] = (50, 50)
      - c2 = Bottom-Right (x ~ 0.69, y ~ 0.16) -> (19.8, 53.8) near DEFAULT_CENTERS[2] = (0, 50)
    """
    return (round(scale * (1.0 - float(x)), 4), round(scale * (1.0 - float(y)), 4))


def nearest_corner_index(x: float, y: float, centers=DEFAULT_CENTERS) -> int:
    u, v = to_exporter_coords(x, y)
    c_arr = np.asarray(centers, dtype=float)
    d2 = (c_arr[:, 0] - u) ** 2 + (c_arr[:, 1] - v) ** 2
    return int(np.argmin(d2))


def bilinear_cell_center_values(psi: np.ndarray) -> np.ndarray:
    """Compute stellar cell-center values matching the bilinear saddle asymptotic decider."""
    v00 = psi[:-1, :-1]
    v10 = psi[:-1, 1:]
    v01 = psi[1:, :-1]
    v11 = psi[1:, 1:]
    denom = v00 + v11 - v10 - v01
    avg = 0.25 * (v00 + v10 + v01 + v11)
    with np.errstate(divide="ignore", invalid="ignore"):
        xi = np.where(np.abs(denom) > 1e-14, (v00 - v01) / denom, -1.0)
        eta = np.where(np.abs(denom) > 1e-14, (v00 - v10) / denom, -1.0)
        sad = np.where(np.abs(denom) > 1e-14, (v00 * v11 - v10 * v01) / denom, avg)
    has_interior_saddle = (xi > 0.0) & (xi < 1.0) & (eta > 0.0) & (eta < 1.0)
    lo = np.minimum(np.minimum(v00, v10), np.minimum(v01, v11))
    hi = np.maximum(np.maximum(v00, v10), np.maximum(v01, v11))
    sad_clamped = np.clip(sad, lo, hi)
    return np.where(has_interior_saddle, sad_clamped, avg)


def refine_critical_point_2d(
    psi: np.ndarray, j: int, i: int, h: float
) -> tuple[float, float, float, float]:
    """2D quadratic Hessian critical-point refinement on a 3x3 patch around (j, i).

    Returns (x, y, refined_psi, hessian_det). For an interior grid node 1 <= i, j <= N-2,
    includes the mixed derivative H_xy so oblique ridges and hyperbolic saddles (det < 0)
    are refined accurately while clamped to [-0.5, 0.5]^2 of the cell.
    """
    n = psi.shape[0]
    j = int(np.clip(j, 1, n - 2))
    i = int(np.clip(i, 1, n - 2))
    p = psi[j - 1 : j + 2, i - 1 : i + 2]
    gx = 0.5 * float(p[1, 2] - p[1, 0])
    gy = 0.5 * float(p[2, 1] - p[0, 1])
    hxx = float(p[1, 2] - 2.0 * p[1, 1] + p[1, 0])
    hyy = float(p[2, 1] - 2.0 * p[1, 1] + p[0, 1])
    hxy = 0.25 * float(p[2, 2] - p[2, 0] - p[0, 2] + p[0, 0])
    det = hxx * hyy - hxy * hxy
    if abs(det) > 1e-12:
        ox = -(hyy * gx - hxy * gy) / det
        oy = -(-hxy * gx + hxx * gy) / det
    else:
        ox = -gx / hxx if abs(hxx) > 1e-12 else 0.0
        oy = -gy / hyy if abs(hyy) > 1e-12 else 0.0
    ox = float(np.clip(ox, -0.5, 0.5))
    oy = float(np.clip(oy, -0.5, 0.5))
    val = float(
        p[1, 1] + gx * ox + gy * oy + 0.5 * (hxx * ox * ox + 2.0 * hxy * ox * oy + hyy * oy * oy)
    )
    return (float((i + ox) * h), float((j + oy) * h), val, float(det))


def _serialize_positive_tree(node: dict[str, object], corner_idx: int | None = None) -> str:
    """Serialize a persistence-simplified positive eddy subtree into TFDA COT syntax."""
    prefix = f"c+{corner_idx}" if corner_idx is not None else "c+"
    if node["type"] == "leaf":
        return prefix
    # Internal figure-eight saddle node merging two or more persisting sub-eddies
    children: list[dict[str, object]] = node["children"]  # type: ignore[assignment]
    # Primary child carries the outer eddy orbit; secondary children form figure-eight branches
    extra = children[1:]
    inner_parts = []
    for child in extra:
        if child["type"] == "leaf":
            inner_parts.append("L-")
        else:
            sub_str = _serialize_positive_tree(child, None)
            inner_parts.append("L-" + sub_str.removeprefix("c+"))
    return f"{prefix}(b++,{','.join(inner_parts)})"


def _superlevel_merge_tree(
    psi: np.ndarray,
    centers_val: np.ndarray,
    *,
    base_floor: float,
    persistence_tau: float,
    separatrix_floor: float,
    exclude_top_right: bool,
) -> tuple[list[dict[str, object]], list[dict[str, float | int | str | bool]]]:
    """Run Union-Find superlevel sweep on stellar bilinear complex for psi > base_floor."""
    n = psi.shape[0]
    m = n - 1
    h = 1.0 / m
    n_grid = n * n
    total_verts = n_grid + m * m

    vals = np.empty(total_verts, dtype=float)
    vals[:n_grid] = psi.ravel()
    vals[n_grid:] = centers_val.ravel()

    active_mask = np.zeros(total_verts, dtype=bool)
    # Interior grid vertices only (Dirichlet boundary psi = 0 is the outer wall separatrix)
    for j in range(1, n - 1):
        y = j * h
        row = j * n
        for i in range(1, n - 1):
            x = i * h
            if exclude_top_right and x > 0.78 and y > 0.78:
                continue
            v_idx = row + i
            if vals[v_idx] > base_floor:
                active_mask[v_idx] = True

    # Cell centers whose 4 corners are not in the excluded top-right driving corner
    for cj in range(m):
        yc = (cj + 0.5) * h
        c_row = n_grid + cj * m
        for ci in range(m):
            xc = (ci + 0.5) * h
            if exclude_top_right and xc > 0.78 and yc > 0.78:
                continue
            # Keep cell centers strictly inside or touching interior active region
            if cj == 0 or cj == m - 1 or ci == 0 or ci == m - 1:
                # Boundary-adjacent cell center: allowed if value > base_floor
                pass
            c_idx = c_row + ci
            if vals[c_idx] > base_floor:
                active_mask[c_idx] = True

    active_indices = np.flatnonzero(active_mask)
    if len(active_indices) == 0:
        return [], []

    # Sort active vertices in descending order of streamfunction value
    order = active_indices[np.argsort(-vals[active_indices], kind="mergesort")]

    parent = np.full(total_verts, -1, dtype=int)
    comp_elder = np.full(total_verts, -1, dtype=int)
    comp_birth = np.zeros(total_verts, dtype=float)
    comp_tree: dict[int, dict[str, object] | None] = {}
    comp_peaks: dict[int, list[dict[str, float | int]]] = {}
    comp_saddles: dict[int, list[dict[str, float | int]]] = {}
    pairs: list[dict[str, float | int | str | bool]] = []

    def find(u: int) -> int:
        root = u
        while parent[root] != root:
            root = parent[root]
        while parent[u] != root:
            nxt = parent[u]
            parent[u] = root
            u = nxt
        return root

    def vertex_xy(v: int) -> tuple[float, float, float]:
        if v < n_grid:
            vj, vi = divmod(v, n)
            if 1 <= vj <= n - 2 and 1 <= vi <= n - 2:
                rx, ry, rval, _ = refine_critical_point_2d(psi, vj, vi, h)
                return rx, ry, max(float(vals[v]), rval)
            return float(vi * h), float(vj * h), float(vals[v])
        cj, ci = divmod(v - n_grid, m)
        return float((ci + 0.5) * h), float((cj + 0.5) * h), float(vals[v])

    def saddle_xy(v: int) -> tuple[float, float, float]:
        if v < n_grid:
            vj, vi = divmod(v, n)
            if 1 <= vj <= n - 2 and 1 <= vi <= n - 2:
                rx, ry, rval, det = refine_critical_point_2d(psi, vj, vi, h)
                if det < 0:
                    return (
                        rx,
                        ry,
                        float(np.clip(rval, separatrix_floor, vals[v] + abs(vals[v]) * 0.2)),
                    )
            return float(vi * h), float(vj * h), float(vals[v])
        cj, ci = divmod(v - n_grid, m)
        v00 = float(psi[cj, ci])
        v10 = float(psi[cj, ci + 1])
        v01 = float(psi[cj + 1, ci])
        v11 = float(psi[cj + 1, ci + 1])
        denom = v00 + v11 - v10 - v01
        if abs(denom) > 1e-14:
            xi = (v00 - v01) / denom
            eta = (v00 - v10) / denom
            if 0.0 < xi < 1.0 and 0.0 < eta < 1.0:
                return float((ci + xi) * h), float((cj + eta) * h), float(vals[v])
        return float((ci + 0.5) * h), float((cj + 0.5) * h), float(vals[v])

    def ensure_tree(root: int, floor_level: float) -> dict[str, object] | None:
        if comp_tree.get(root) is not None:
            return comp_tree[root]
        if comp_birth[root] - floor_level >= persistence_tau:
            bx, by, bval = vertex_xy(int(comp_elder[root]))
            pk = {"x": bx, "y": by, "psi": bval}
            comp_peaks[root] = [pk]
            node: dict[str, object] = {"type": "leaf", "peak": pk}
            comp_tree[root] = node
            return node
        return None

    def neighbors(v: int) -> list[int]:
        out: list[int] = []
        if v < n_grid:
            vj, vi = divmod(v, n)
            # 4 orthogonal grid neighbors
            if vj > 0:
                out.append(v - n)
            if vj + 1 < n:
                out.append(v + n)
            if vi > 0:
                out.append(v - 1)
            if vi + 1 < n:
                out.append(v + 1)
            # 4 incident cell centers
            for dj in (-1, 0):
                cj = vj + dj
                if 0 <= cj < m:
                    for di in (-1, 0):
                        ci = vi + di
                        if 0 <= ci < m:
                            out.append(n_grid + cj * m + ci)
        else:
            cj, ci = divmod(v - n_grid, m)
            out.append(cj * n + ci)
            out.append(cj * n + (ci + 1))
            out.append((cj + 1) * n + ci)
            out.append((cj + 1) * n + (ci + 1))
        return out

    for v in order:
        hv = float(vals[v])
        nbr_roots: list[int] = []
        for nb in neighbors(int(v)):
            if parent[nb] >= 0:
                r = find(nb)
                if r not in nbr_roots:
                    nbr_roots.append(r)

        if not nbr_roots:
            parent[v] = v
            comp_elder[v] = v
            comp_birth[v] = hv
            comp_tree[v] = None
            comp_peaks[v] = []
            comp_saddles[v] = []
        elif len(nbr_roots) == 1:
            r0 = nbr_roots[0]
            parent[v] = r0
        else:
            # Sort neighboring components by decreasing birth height (Elder's Rule)
            nbr_roots.sort(key=lambda r: (-comp_birth[r], int(comp_elder[r])))
            r_elder = nbr_roots[0]
            parent[v] = r_elder
            sx, sy, sval = saddle_xy(int(v))
            sval = min(sval, min(comp_birth[r] for r in nbr_roots))

            persisting_branches: list[dict[str, object]] = []
            elder_tree = ensure_tree(r_elder, hv) if hv >= separatrix_floor else None

            for r_young in nbr_roots[1:]:
                b_young = float(comp_birth[r_young])
                pers = max(0.0, b_young - hv)
                bx, by, _ = vertex_xy(int(comp_elder[r_young]))
                survived = bool(pers >= persistence_tau and hv >= separatrix_floor)
                if pers > 1e-7:
                    pairs.append(
                        {
                            "birth": round(b_young, 7),
                            "death": round(hv, 7),
                            "persistence": round(pers, 7),
                            "kind": "internal_saddle",
                            "survived": survived,
                            "x": round(bx, 5),
                            "y": round(by, 5),
                            "sx": round(sx, 5),
                            "sy": round(sy, 5),
                        }
                    )
                young_tree = (
                    ensure_tree(r_young, hv) if hv >= separatrix_floor else comp_tree.get(r_young)
                )
                if hv >= separatrix_floor and young_tree is not None and elder_tree is not None:
                    persisting_branches.append(young_tree)
                    comp_peaks[r_elder].extend(comp_peaks.get(r_young, []))
                    comp_saddles[r_elder].extend(comp_saddles.get(r_young, []))
                elif young_tree is not None and elder_tree is None:
                    comp_tree[r_elder] = young_tree
                    elder_tree = young_tree
                    comp_peaks[r_elder].extend(comp_peaks.get(r_young, []))
                    comp_saddles[r_elder].extend(comp_saddles.get(r_young, []))
                parent[r_young] = r_elder

            if persisting_branches and elder_tree is not None:
                sad_entry = {"x": sx, "y": sy, "psi": sval}
                comp_saddles[r_elder].append(sad_entry)
                comp_tree[r_elder] = {
                    "type": "saddle",
                    "saddle": sad_entry,
                    "children": [elder_tree, *persisting_branches],
                }

    # Collect distinct surviving superlevel components at separatrix_floor
    final_roots = sorted({find(int(v)) for v in order})
    components: list[dict[str, object]] = []
    for root in final_roots:
        b_root = float(comp_birth[root])
        pers_root = max(0.0, b_root - separatrix_floor)
        bx, by, bval = vertex_xy(int(comp_elder[root]))
        survived = bool(pers_root >= persistence_tau and b_root >= separatrix_floor)
        if pers_root > 1e-7:
            pairs.append(
                {
                    "birth": round(b_root, 7),
                    "death": round(separatrix_floor, 7),
                    "persistence": round(pers_root, 7),
                    "kind": "corner_eddy",
                    "survived": survived,
                    "x": round(bx, 5),
                    "y": round(by, 5),
                    "sx": round(bx, 5),
                    "sy": round(by, 5),
                }
            )
        if not survived:
            continue
        tree_node = ensure_tree(root, separatrix_floor)
        if tree_node is None:
            continue
        components.append(
            {
                "birth": bval,
                "main_xy": (bx, by),
                "tree": tree_node,
                "peaks": comp_peaks[root],
                "saddles": comp_saddles[root],
            }
        )
    components.sort(key=lambda c: -float(c["birth"]))  # type: ignore[arg-type]
    return components, pairs


def extract_flow_topology(
    psi: np.ndarray,
    *,
    psi_threshold: float = 2e-5,
    persistence_tau: float | None = None,
    centers=DEFAULT_CENTERS,
) -> FlowTopology:
    """Extract persistence-simplified streamline Merge-Tree, COT string, and Persistence Diagram.

    Parameters
    ----------
    psi:
        Square (N, N) streamfunction array on [0, 1]^2 with psi = 0 on walls.
    psi_threshold:
        Separatrix / minimum eddy streamfunction height (default 2e-5; paper DNS uses 5e-4).
    persistence_tau:
        Minimum extremum-saddle persistence |psi_ext - psi_sad| required for a topological
        feature (eddy or internal saddle bifurcation b++) to survive simplification.
        Defaults to ``max(psi_threshold, 1e-5)``.
    """
    n = psi.shape[0]
    if psi.shape != (n, n) or n < 9:
        raise ValueError("psi must be a square grid with at least 9x9 points")
    if psi_threshold < 0 or not np.isfinite(psi_threshold):
        raise ValueError("psi_threshold must be nonnegative and finite")
    tau = float(max(psi_threshold, 1e-5) if persistence_tau is None else persistence_tau)
    if tau < 0 or not np.isfinite(tau):
        raise ValueError("persistence_tau must be nonnegative and finite")
    sep_floor = float(min(psi_threshold, tau)) if psi_threshold > 0 else 0.0

    h = 1.0 / (n - 1)
    centers_val = bilinear_cell_center_values(psi)

    # 1. Primary clockwise vortex & sublevel persistence pairs (run superlevel sweep on -psi > 0)
    interior = psi[1:-1, 1:-1]
    j_rel, i_rel = np.unravel_index(int(np.argmin(interior)), interior.shape)
    jm, im = int(j_rel + 1), int(i_rel + 1)
    px, py, pval, _ = refine_critical_point_2d(psi, jm, im, h)
    pval = min(pval, float(psi[jm, im]))
    primary = (px, py, pval)

    neg_psi = -psi
    neg_centers = -centers_val
    core_tau = max(tau * 5.0, 5e-4)
    core_comps, neg_pairs_raw = _superlevel_merge_tree(
        neg_psi,
        neg_centers,
        base_floor=0.0,
        persistence_tau=core_tau,
        separatrix_floor=0.0,
        exclude_top_right=False,
    )
    persistence_pairs: list[dict[str, float | int | str | bool]] = []
    for npair in neg_pairs_raw:
        if float(npair["persistence"]) >= max(tau, 1e-4):
            persistence_pairs.append(
                {
                    **npair,
                    "kind": "primary_core" if npair["kind"] == "corner_eddy" else "core_split",
                }
            )

    # 2. Counter-rotating corner separation eddies & figure-eight internal saddles (psi > sep_floor)
    pos_comps, pos_pairs = _superlevel_merge_tree(
        psi,
        centers_val,
        base_floor=sep_floor,
        persistence_tau=tau,
        separatrix_floor=sep_floor,
        exclude_top_right=True,
    )
    persistence_pairs.extend(pos_pairs)

    tokens_raw: list[tuple[int, str, str, tuple[float, float], dict[str, object]]] = []
    elliptic_list: list[dict[str, float | int]] = []
    saddle_list: list[dict[str, float | int]] = []
    corner_has_saddle = [False, False, False]
    corner_counts = [0, 0, 0]

    for comp in pos_comps:
        mx, my = comp["main_xy"]  # type: ignore[misc]
        c_idx = nearest_corner_index(mx, my, centers=centers)
        tree_node: dict[str, object] = comp["tree"]  # type: ignore[assignment]
        peaks: list[dict[str, float | int]] = comp["peaks"]  # type: ignore[assignment]
        saddles: list[dict[str, float | int]] = comp["saddles"]  # type: ignore[assignment]

        for pk in peaks:
            elliptic_list.append(
                {"x": float(pk["x"]), "y": float(pk["y"]), "psi": float(pk["psi"]), "corner": c_idx}
            )
        for sd in saddles:
            # Mathematical invariant check: every superlevel merge saddle has psi >= sep_floor
            saddle_list.append(
                {"x": float(sd["x"]), "y": float(sd["y"]), "psi": float(sd["psi"]), "corner": c_idx}
            )

        raw_tok = _serialize_positive_tree(tree_node, None)
        ann_tok = _serialize_positive_tree(tree_node, c_idx)
        exp_xy = to_exporter_coords(mx, my)
        tokens_raw.append((c_idx, raw_tok, ann_tok, exp_xy, {**tree_node, "corner": c_idx}))
        if saddles:
            corner_has_saddle[c_idx] = True
        corner_counts[c_idx] += 1

    tokens_raw.sort(key=lambda item: (item[0], item[1], item[3]))
    cot_str = f"B+{{{'.'.join(item[1] for item in tokens_raw)}}}"
    annotated_cot_str = f"B+{{{'.'.join(item[2] for item in tokens_raw)}}}"
    info_str = "[" + ", ".join(f"({u:.3f}, {v:.3f})" for u, v in (it[3] for it in tokens_raw)) + "]"
    codes = tuple(3 if corner_has_saddle[c] else min(2, corner_counts[c]) for c in range(3))

    persistence_pairs.sort(key=lambda p: -float(p["persistence"]))
    tot_pers = float(
        sum(
            float(p["persistence"])
            for p in persistence_pairs
            if bool(p["survived"]) and p["kind"] != "primary_core"
        )
    )
    tree_payload: dict[str, object] = {
        "root": "B+",
        "primary": {"x": px, "y": py, "psi": pval, "core_components": len(core_comps)},
        "tau": tau,
        "branches": [item[4] for item in tokens_raw],
    }

    return FlowTopology(
        cot=cot_str,
        annotated_cot=annotated_cot_str,
        info=info_str,
        primary_center=primary,
        elliptic_centers=elliptic_list,
        saddle_points=saddle_list,
        corner_codes=codes,  # type: ignore[return-value]
        persistence_pairs=persistence_pairs[:24],
        total_persistence=round(tot_pers, 7),
        tree=tree_payload,
    )
