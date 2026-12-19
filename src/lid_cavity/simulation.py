"""2D incompressible lid-driven cavity Navier-Stokes (psi-omega) solver and COT extractor.

Provides a self-contained finite-difference / spectral-Poisson simulator so users can
generate, perturb, visualize, and extract streamline topology (Component-Orbit Trees)
without external Fortran/C++ solvers. Uses a regularized top-lid velocity profile and
uniform grid, so trajectories are qualitative physical companions rather than bit-exact
reproductions of the Chebyshev influence-matrix DNS in arXiv:2502.00664.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.fft import dstn, idstn
from scipy.ndimage import label as nd_label
from scipy.ndimage import maximum_filter

from .cot import DEFAULT_CENTERS
from .provenance import new_run, write_manifest
from .validation import positive_int


@dataclass(frozen=True)
class FlowTopology:
    cot: str
    info: str
    primary_center: tuple[float, float, float]
    elliptic_centers: list[dict[str, float | int]]
    saddle_points: list[dict[str, float | int]]
    corner_codes: tuple[int, int, int]


def _subgrid_extremum(
    patch: np.ndarray, x0: float, y0: float, h: float
) -> tuple[float, float, float]:
    """2D quadratic sub-grid refinement on a 3x3 patch [j-1..j+1, i-1..i+1]."""
    dx = 0.5 * (patch[1, 2] - patch[1, 0])
    dy = 0.5 * (patch[2, 1] - patch[0, 1])
    dxx = patch[1, 2] - 2.0 * patch[1, 1] + patch[1, 0]
    dyy = patch[2, 1] - 2.0 * patch[1, 1] + patch[0, 1]
    ox = -dx / dxx if abs(dxx) > 1e-12 else 0.0
    oy = -dy / dyy if abs(dyy) > 1e-12 else 0.0
    ox = float(np.clip(ox, -0.5, 0.5))
    oy = float(np.clip(oy, -0.5, 0.5))
    val = float(patch[1, 1] + 0.5 * (dx * ox + dy * oy))
    return (float(x0 + ox * h), float(y0 + oy * h), val)


def to_exporter_coords(x: float, y: float, scale: float = 64.0) -> tuple[float, float]:
    """Map physical unit-square (x, y) in [0, 1]^2 to exporter coordinates near DEFAULT_CENTERS.

    Under top-lid motion in +x (at y=1):
      - Bottom-Right (x~0.85, y~0.15) -> (54, 10) near centre 0 (50, 0)
      - Bottom-Left  (x~0.15, y~0.20) -> (51, 54) near centre 1 (50, 50)
      - Top-Left     (x~0.15, y~0.70) -> (19, 54) near centre 2 (0, 50)
    """
    return (round(scale * (1.0 - y), 3), round(scale * (1.0 - x), 3))


def nearest_corner_index(x: float, y: float, centers=DEFAULT_CENTERS) -> int:
    u, v = to_exporter_coords(x, y)
    c_arr = np.asarray(centers, dtype=float)
    d2 = (c_arr[:, 0] - u) ** 2 + (c_arr[:, 1] - v) ** 2
    return int(np.argmin(d2))


def extract_flow_topology(
    psi: np.ndarray,
    *,
    psi_threshold: float = 2e-5,
    centers=DEFAULT_CENTERS,
) -> FlowTopology:
    """Extract primary vortex, secondary corner eddies, internal saddles, and planar COT string."""
    n = psi.shape[0]
    if psi.shape != (n, n) or n < 9:
        raise ValueError("psi must be a square grid with at least 9x9 points")
    h = 1.0 / (n - 1)
    coords = np.linspace(0.0, 1.0, n)

    # 1. Primary clockwise vortex (global minimum of psi < 0)
    interior = psi[1:-1, 1:-1]
    j_rel, i_rel = np.unravel_index(int(np.argmin(interior)), interior.shape)
    jm, im = j_rel + 1, i_rel + 1
    px, py, pval = _subgrid_extremum(
        psi[jm - 1 : jm + 2, im - 1 : im + 2], coords[im], coords[jm], h
    )
    primary = (px, py, pval)

    # 2. Connected counter-rotating secondary separation zones (psi > psi_threshold)
    # Exclude top-right driving corner (x > 0.72 and y > 0.72) from secondary corner classification
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    pos_mask = (psi > psi_threshold) & ~((xx > 0.75) & (yy > 0.75))
    pos_mask[0, :] = pos_mask[-1, :] = pos_mask[:, 0] = pos_mask[:, -1] = False

    structure8 = np.ones((3, 3), dtype=int)
    comp_labels, n_comps = nd_label(pos_mask, structure=structure8)
    local_max_mask = (psi == maximum_filter(psi, size=3)) & pos_mask

    tokens_with_corner: list[tuple[int, str, tuple[float, float]]] = []
    elliptic_list: list[dict[str, float | int]] = []
    saddle_list: list[dict[str, float | int]] = []
    corner_has_saddle = [False, False, False]
    corner_counts = [0, 0, 0]

    for comp_id in range(1, n_comps + 1):
        comp_mask = comp_labels == comp_id
        if int(comp_mask.sum()) < 2:
            continue
        max_js, max_is = np.nonzero(local_max_mask & comp_mask)
        if len(max_js) == 0:
            cj, ci = np.unravel_index(int(np.argmax(np.where(comp_mask, psi, -np.inf))), psi.shape)
            max_js, max_is = np.array([cj]), np.array([ci])

        # Merge adjacent plateau maxima within 2 grid cells
        peaks: list[tuple[float, float, float, int, int]] = []
        order = np.argsort(-psi[max_js, max_is])
        for idx in order:
            mj, mi = int(max_js[idx]), int(max_is[idx])
            if any(abs(mj - pj) <= 2 and abs(mi - pi) <= 2 for _, _, _, pj, pi in peaks):
                continue
            sx, sy, sval = _subgrid_extremum(
                psi[mj - 1 : mj + 2, mi - 1 : mi + 2], coords[mi], coords[mj], h
            )
            peaks.append((sx, sy, sval, mj, mi))

        main_x, main_y, main_val, j1, i1 = peaks[0]
        c_idx = nearest_corner_index(main_x, main_y, centers=centers)
        for sx, sy, sval, _, _ in peaks:
            elliptic_list.append({"x": sx, "y": sy, "psi": sval, "corner": c_idx})

        if len(peaks) >= 2:
            # Multi-center eddy within one separating streamline -> internal saddle bifurcation b++
            _, _, _, j2, i2 = peaks[1]
            line_t = np.linspace(0.0, 1.0, max(5, int(np.hypot(j2 - j1, i2 - i1)) + 1))
            seg_j = np.clip(np.round(j1 + line_t * (j2 - j1)).astype(int), 1, n - 2)
            seg_i = np.clip(np.round(i1 + line_t * (i2 - i1)).astype(int), 1, n - 2)
            mid_slice = slice(1, -1) if len(seg_j) > 2 else slice(None)
            s_rel = int(np.argmin(psi[seg_j[mid_slice], seg_i[mid_slice]]))
            sj = int(seg_j[mid_slice][s_rel])
            si = int(seg_i[mid_slice][s_rel])
            saddle_list.append(
                {
                    "x": float(coords[si]),
                    "y": float(coords[sj]),
                    "psi": float(psi[sj, si]),
                    "corner": c_idx,
                }
            )
            tokens_with_corner.append((c_idx, "c+(b++,L-)", to_exporter_coords(main_x, main_y)))
            corner_has_saddle[c_idx] = True
            corner_counts[c_idx] += 1
        else:
            tokens_with_corner.append((c_idx, "c+", to_exporter_coords(main_x, main_y)))
            corner_counts[c_idx] += 1

    tokens_with_corner.sort(key=lambda item: (item[0], item[1]))
    cot_body = ".".join(tok for _, tok, _ in tokens_with_corner)
    cot_str = f"B+{{{cot_body}}}"
    info_coords = [coord for _, _, coord in tokens_with_corner]
    info_str = "[" + ", ".join(f"({u:.1f}, {v:.1f})" for u, v in info_coords) + "]"
    codes = tuple(3 if corner_has_saddle[c] else min(2, corner_counts[c]) for c in range(3))
    return FlowTopology(
        cot=cot_str,
        info=info_str,
        primary_center=primary,
        elliptic_centers=elliptic_list,
        saddle_points=saddle_list,
        corner_codes=codes,  # type: ignore[return-value]
    )


class CavityFlowSolver:
    """2D streamfunction-vorticity incompressible Navier-Stokes solver on [0, 1]^2."""

    def __init__(
        self,
        reynolds: float = 5000.0,
        *,
        grid_points: int = 65,
        dt: float | None = None,
        lid_exponent: int = 18,
        biharmonic_coeff: float = 0.0025,
    ):
        if reynolds <= 0 or not np.isfinite(reynolds):
            raise ValueError("reynolds must be positive and finite")
        positive_int(grid_points, "grid_points")
        if grid_points < 17:
            raise ValueError("grid_points must be >= 17")
        self.reynolds = float(reynolds)
        self.n = int(grid_points)
        self.k = self.n - 1
        self.h = 1.0 / self.k
        self.x = np.linspace(0.0, 1.0, self.n)
        self.y = np.linspace(0.0, 1.0, self.n)
        self.u_lid = (1.0 - (2.0 * self.x - 1.0) ** lid_exponent) ** 2
        self.biharmonic_coeff = float(biharmonic_coeff)

        if dt is None:
            cfl_dt = 0.36 * self.h
            visc_dt = 0.20 * self.reynolds * self.h * self.h
            self.dt = float(min(cfl_dt, visc_dt))
        else:
            if dt <= 0 or not np.isfinite(dt):
                raise ValueError("dt must be positive and finite")
            self.dt = float(dt)

        p = np.arange(1, self.k, dtype=float)
        s2 = np.sin(np.pi * p / (2.0 * self.k)) ** 2
        self._eig = (-4.0 / (self.h * self.h)) * (s2[:, None] + s2[None, :])

        self.omega = np.zeros((self.n, self.n), dtype=float)
        self.psi = np.zeros((self.n, self.n), dtype=float)
        self.time = 0.0

    def solve_poisson(self, omega: np.ndarray) -> np.ndarray:
        psi = np.zeros_like(omega)
        w_hat = dstn(omega[1:-1, 1:-1], type=1)
        psi[1:-1, 1:-1] = idstn(-w_hat / self._eig, type=1)
        return psi

    def apply_wall_vorticity(self, omega: np.ndarray, psi: np.ndarray) -> None:
        inv_h2 = 1.0 / (self.h * self.h)
        omega[0, :] = -2.0 * psi[1, :] * inv_h2
        omega[-1, :] = -2.0 * psi[-2, :] * inv_h2 - 2.0 * self.u_lid / self.h
        omega[:, 0] = -2.0 * psi[:, 1] * inv_h2
        omega[:, -1] = -2.0 * psi[:, -2] * inv_h2

    def _j_plus_cross(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return (
            a[1:-1, 2:] * (b[2:, 2:] - b[:-2, 2:])
            - a[1:-1, :-2] * (b[2:, :-2] - b[:-2, :-2])
            - a[2:, 1:-1] * (b[2:, 2:] - b[2:, :-2])
            + a[:-2, 1:-1] * (b[:-2, 2:] - b[:-2, :-2])
        ) / (4.0 * self.h * self.h)

    @staticmethod
    def _lap_unscaled(arr: np.ndarray) -> np.ndarray:
        return (
            arr[2:, 1:-1] + arr[:-2, 1:-1] + arr[1:-1, 2:] + arr[1:-1, :-2] - 4.0 * arr[1:-1, 1:-1]
        )

    def _rhs(self, omega: np.ndarray, psi: np.ndarray, re_val: float) -> np.ndarray:
        j1 = (
            (psi[1:-1, 2:] - psi[1:-1, :-2]) * (omega[2:, 1:-1] - omega[:-2, 1:-1])
            - (psi[2:, 1:-1] - psi[:-2, 1:-1]) * (omega[1:-1, 2:] - omega[1:-1, :-2])
        ) / (4.0 * self.h * self.h)
        adv = (j1 + self._j_plus_cross(psi, omega) - self._j_plus_cross(omega, psi)) / 3.0
        l1 = self._lap_unscaled(omega)
        diff = l1 / (re_val * self.h * self.h)
        if re_val > 2500.0 and self.biharmonic_coeff > 0:
            c4 = self.biharmonic_coeff * self.h
            padded = np.zeros_like(omega)
            padded[1:-1, 1:-1] = l1
            diff = diff - (c4 / self.h) * self._lap_unscaled(padded)
        return adv + diff

    def step(self, n_steps: int = 1, *, re_override: float | None = None) -> None:
        re_val = self.reynolds if re_override is None else float(re_override)
        dt = min(self.dt, 0.20 * re_val * self.h * self.h)
        w = self.omega
        psi = self.psi
        for _ in range(n_steps):
            self.apply_wall_vorticity(w, psi)
            k1 = self._rhs(w, psi, re_val)
            w1 = w.copy()
            w1[1:-1, 1:-1] = w[1:-1, 1:-1] + dt * k1
            psi1 = self.solve_poisson(w1)
            self.apply_wall_vorticity(w1, psi1)
            k2 = self._rhs(w1, psi1, re_val)
            w[1:-1, 1:-1] = w[1:-1, 1:-1] + 0.5 * dt * (k1 + k2)
            psi = self.solve_poisson(w)
            if re_override is None:
                self.time += dt
        self.psi = psi

    def spinup(self, *, duration_per_stage: float = 8.0) -> None:
        """Rapid viscosity-continuation warm-start to develop core and corner eddies."""
        ladder = [r for r in (250.0, 1000.0, 4000.0) if r < self.reynolds] + [self.reynolds]
        for r_stage in ladder:
            stage_dt = min(0.45 * self.h, 0.20 * r_stage * self.h * self.h)
            steps = max(50, int(round(duration_per_stage / stage_dt)))
            old_dt = self.dt
            self.dt = stage_dt
            self.step(steps, re_override=r_stage)
            self.dt = old_dt
        self.apply_wall_vorticity(self.omega, self.psi)

    def inject_vortex_impulse(
        self, x0: float, y0: float, strength: float = 6.0, radius: float = 0.06
    ) -> None:
        """Add an interior Gaussian vorticity perturbation and re-project psi."""
        yy, xx = np.meshgrid(self.y, self.x, indexing="ij")
        r2 = (xx - x0) ** 2 + (yy - y0) ** 2
        bump = strength * np.exp(-r2 / (2.0 * radius * radius))
        self.omega[1:-1, 1:-1] += bump[1:-1, 1:-1]
        self.psi = self.solve_poisson(self.omega)
        self.apply_wall_vorticity(self.omega, self.psi)

    def velocity(self) -> tuple[np.ndarray, np.ndarray]:
        u = np.zeros_like(self.psi)
        v = np.zeros_like(self.psi)
        u[1:-1, 1:-1] = (self.psi[2:, 1:-1] - self.psi[:-2, 1:-1]) / (2.0 * self.h)
        v[1:-1, 1:-1] = -(self.psi[1:-1, 2:] - self.psi[1:-1, :-2]) / (2.0 * self.h)
        u[-1, :] = self.u_lid
        return u, v

    def observables(self) -> dict[str, float]:
        self.apply_wall_vorticity(self.omega, self.psi)
        u, v = self.velocity()
        d_area = self.h * self.h
        energy = float(0.5 * np.sum(u * u + v * v) * d_area)
        enstrophy = float(0.5 * np.sum(self.omega * self.omega) * d_area)
        yy, xx = np.meshgrid(self.y - 0.5, self.x - 0.5, indexing="ij")
        ang_mom = float(np.sum(xx * v - yy * u) * d_area)
        gw_y = (self.omega[2:, 1:-1] - self.omega[:-2, 1:-1]) / (2.0 * self.h)
        gw_x = (self.omega[1:-1, 2:] - self.omega[1:-1, :-2]) / (2.0 * self.h)
        parinstrophy = float(0.5 * np.sum(gw_x * gw_x + gw_y * gw_y) * d_area)
        return {
            "energy": energy,
            "enstrophy": enstrophy,
            "angular_momentum": ang_mom,
            "parinstrophy": parinstrophy,
        }

    def topology(self, *, psi_threshold: float = 2e-5) -> FlowTopology:
        return extract_flow_topology(self.psi, psi_threshold=psi_threshold)


def run_cavity_simulation(
    out_dir: Path,
    *,
    reynolds: int = 5000,
    grid_points: int = 65,
    duration: float = 20.0,
    sample_step: float = 0.02,
    spinup: bool = True,
    perturb: bool = True,
    psi_threshold: float = 2e-5,
    max_field_snapshots: int = 6,
) -> dict[str, object]:
    """Run 2D lid-driven cavity simulation and export TFDA-compatible TSVs + field snapshots."""
    positive_int(reynolds, "reynolds")
    if duration <= 0 or sample_step <= 0 or sample_step > duration:
        raise ValueError("require 0 < sample_step <= duration")
    out = new_run(Path(out_dir))
    energy_dir = out / "energy"
    energy_dir.mkdir()

    solver = CavityFlowSolver(reynolds=float(reynolds), grid_points=grid_points)
    if spinup:
        solver.spinup()
    if perturb:
        # Mild off-center perturbation to excite unsteady corner-vortex modes
        solver.inject_vortex_impulse(0.76, 0.24, strength=4.5, radius=0.055)
        solver.inject_vortex_impulse(0.24, 0.24, strength=-3.5, radius=0.055)

    substeps = max(1, int(round(sample_step / solver.dt)))
    solver.dt = sample_step / substeps
    n_samples = int(round(duration / sample_step))
    snap_indices = set(
        np.linspace(
            0, max(0, n_samples - 1), min(max_field_snapshots, n_samples), dtype=int
        ).tolist()
    )

    cot_rows = []
    energy_rows = []
    snap_times, snap_psi, snap_omega, snap_meta = [], [], [], []
    rep_by_cot: dict[str, dict[str, object]] = {}

    solver.time = 0.0
    for idx in range(n_samples):
        solver.step(substeps)
        t_val = round((idx + 1) * sample_step, 6)
        topo = solver.topology(psi_threshold=psi_threshold)
        obs = solver.observables()
        cot_rows.append({"time": t_val, "cot": topo.cot, "info": topo.info})
        energy_rows.append(
            {
                "step": idx + 1,
                "flag": 0,
                "energy": obs["energy"],
                "enstrophy": obs["enstrophy"],
                "angular_momentum": obs["angular_momentum"],
                "parinstrophy": obs["parinstrophy"],
                "time": t_val,
            }
        )
        meta_entry = {
            "time": t_val,
            "cot": topo.cot,
            "info": topo.info,
            "corner_codes": list(topo.corner_codes),
            "primary_center": list(topo.primary_center),
            "elliptic_centers": topo.elliptic_centers,
            "saddle_points": topo.saddle_points,
        }
        if topo.cot not in rep_by_cot:
            rep_by_cot[topo.cot] = {
                "psi": solver.psi.copy(),
                "omega": solver.omega.copy(),
                "meta": meta_entry,
            }
        if idx in snap_indices:
            snap_times.append(t_val)
            snap_psi.append(solver.psi.copy())
            snap_omega.append(solver.omega.copy())
            snap_meta.append(meta_entry)

    cot_df = pd.DataFrame(cot_rows)
    en_df = pd.DataFrame(energy_rows)
    cot_path = out / f"Re_{reynolds}_simulated.tsv"
    en_path = energy_dir / f"energy_sim_Re{reynolds}.dat.tsv"
    cot_df.to_csv(cot_path, sep="\t", index=False)
    en_df.to_csv(en_path, sep="\t", index=False, header=False)

    # Also build annotated frames & directed COT transition graph directly inside simulation output
    from .cot import annotate
    from .graph import build_graph, graph_metrics

    annotated = annotate(
        cot_df.assign(
            energy=en_df.energy,
            enstrophy=en_df.enstrophy,
            angular_momentum=en_df.angular_momentum,
            parinstrophy=en_df.parinstrophy,
        )
    )
    graph_res = build_graph(annotated, sample_step=sample_step)
    nodes_sorted = graph_res.nodes.sort_values(
        ["sample_count", "node_id"], ascending=[False, True]
    ).reset_index(drop=True)

    # Match representative snapshots to top-occupied location-annotated graph states
    rep_states_meta = []
    rep_psi_list = []
    rep_omega_list = []
    for node_rank, nrow in enumerate(nodes_sorted.head(6).itertuples()):
        st_label = str(nrow.node_id)
        match_rows = graph_res.frames.index[graph_res.frames.state == st_label]
        first_idx = int(match_rows[0])
        raw_cot = str(cot_df.cot.iloc[first_idx])
        entry = rep_by_cot[raw_cot]
        rep_psi_list.append(entry["psi"])
        rep_omega_list.append(entry["omega"])
        rep_states_meta.append(
            {
                **entry["meta"],  # type: ignore[dict-item]
                "node_rank": node_rank,
                "state": st_label,
                "samples": int(nrow.sample_count),
                "visits": int(nrow.visits),
                "exposure_time": float(nrow.exposure_time),
            }
        )

    state_to_rank = {str(r.node_id): idx for idx, r in enumerate(nodes_sorted.itertuples())}
    ts_state_rank = np.array(
        [(-1 if pd.isna(s) else state_to_rank[str(s)]) for s in graph_res.frames.state], dtype=int
    )
    edge_table = [
        {
            "source": state_to_rank[str(u)],
            "target": state_to_rank[str(v)],
            "source_label": str(u),
            "target_label": str(v),
            "weight": float(d.get("weight", 1.0)),
            "skip_transitions": int(d.get("skip_transitions", 0)),
        }
        for u, v, d in graph_res.graph.edges(data=True)
    ]

    npz_path = out / "flow_snapshots.npz"
    np.savez_compressed(
        npz_path,
        reynolds=np.array(reynolds),
        x=solver.x,
        y=solver.y,
        times=np.asarray(snap_times, dtype=float),
        psi=np.asarray(snap_psi, dtype=float),
        omega=np.asarray(snap_omega, dtype=float),
        rep_psi=np.asarray(rep_psi_list, dtype=float),
        rep_omega=np.asarray(rep_omega_list, dtype=float),
        ts_time=cot_df.time.to_numpy(float),
        ts_energy=en_df.energy.to_numpy(float),
        ts_enstrophy=en_df.enstrophy.to_numpy(float),
        ts_state_rank=ts_state_rank,
    )
    (out / "flow_snapshots_meta.json").write_text(
        json.dumps(
            {
                "snapshots": snap_meta,
                "representative_states": rep_states_meta,
                "nodes": [
                    {
                        "rank": idx,
                        "state": str(r.node_id),
                        "samples": int(r.sample_count),
                        "visits": int(r.visits),
                        "exposure_time": float(r.exposure_time),
                    }
                    for idx, r in enumerate(nodes_sorted.itertuples())
                ],
                "edges": edge_table,
                "graph_metrics": graph_metrics(graph_res.graph),
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    unique_cots = sorted(set(cot_df.cot))
    summary = {
        "reynolds": reynolds,
        "grid_points": grid_points,
        "samples": n_samples,
        "sample_step": sample_step,
        "solver_dt": solver.dt,
        "unique_cot_patterns": len(unique_cots),
        "cot_patterns": unique_cots,
        "energy_mean": float(en_df.energy.mean()),
        "enstrophy_mean": float(en_df.enstrophy.mean()),
    }
    write_manifest(
        out,
        inputs=[],
        settings={
            "reynolds": reynolds,
            "grid_points": grid_points,
            "duration": duration,
            "sample_step": sample_step,
            "spinup": spinup,
            "perturb": perturb,
            "psi_threshold": psi_threshold,
        },
        results=summary,
    )
    return summary
