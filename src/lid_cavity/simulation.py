"""2D incompressible lid-driven cavity Navier-Stokes (psi-omega) solver and COT extractor.

Provides a self-contained finite-difference / spectral-Poisson simulator so users can
generate, perturb, visualize, and extract streamline topology — Compressed Orbit Trees
(COT) and streamfunction Persistence Diagrams — without external Fortran/C++ solvers.
Uses 3-stage SSP-RK3 time integration, energy/enstrophy-conserving Arakawa advection,
exact DST-I spectral Poisson projection, and 2nd-order Woods/Jensen wall vorticity.
With a regularized top-lid velocity profile (default lid_exponent=18), trajectories serve
as smooth physical companions; setting lid_exponent=0 reproduces the classical unregularized
Ghia-Ghia-Shin (1982) lid-driven cavity benchmark.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.fft import dstn, idstn

from .provenance import new_run, write_manifest
from .topology import (
    FlowTopology,
    extract_flow_topology,
    nearest_corner_index,
    to_exporter_coords,
)
from .validation import positive_int

__all__ = [
    "CavityFlowSolver",
    "FlowTopology",
    "extract_flow_topology",
    "nearest_corner_index",
    "run_cavity_simulation",
    "to_exporter_coords",
]


class CavityFlowSolver:
    """2D streamfunction-vorticity incompressible Navier-Stokes solver on [0, 1]^2."""

    def __init__(
        self,
        reynolds: float = 5000.0,
        *,
        grid_points: int = 65,
        dt: float | None = None,
        lid_exponent: int = 18,
        wall_order: int = 2,
        biharmonic_coeff: float = 0.0,
    ):
        if reynolds <= 0 or not np.isfinite(reynolds):
            raise ValueError("reynolds must be positive and finite")
        positive_int(grid_points, "grid_points")
        if grid_points < 17:
            raise ValueError("grid_points must be >= 17")
        if wall_order not in (1, 2):
            raise ValueError("wall_order must be 1 (Thom) or 2 (Woods/Jensen)")
        if lid_exponent < 0:
            raise ValueError("lid_exponent must be >= 0 (0 for unregularized lid U=1)")

        self.reynolds = float(reynolds)
        self.n = int(grid_points)
        self.k = self.n - 1
        self.h = 1.0 / self.k
        self.x = np.linspace(0.0, 1.0, self.n)
        self.y = np.linspace(0.0, 1.0, self.n)
        if lid_exponent == 0:
            self.u_lid = np.ones(self.n, dtype=float)
            self.u_lid[0] = 0.0
            self.u_lid[-1] = 0.0
        else:
            self.u_lid = (1.0 - (2.0 * self.x - 1.0) ** lid_exponent) ** 2
        self.wall_order = int(wall_order)
        self.biharmonic_coeff = float(biharmonic_coeff)

        # Trapezoidal 1D weights (1/2 at boundaries, 1 in interior) for 2D quadrature
        w1d = np.ones(self.n, dtype=float)
        w1d[0] = 0.5
        w1d[-1] = 0.5
        self._trap_w2d = (w1d[:, None] * w1d[None, :]) * (self.h * self.h)

        p = np.arange(1, self.k, dtype=float)
        s2 = np.sin(np.pi * p / (2.0 * self.k)) ** 2
        self._eig = (-4.0 / (self.h * self.h)) * (s2[:, None] + s2[None, :])

        self.dt = self.recommended_dt() if dt is None else float(dt)
        if self.dt <= 0 or not np.isfinite(self.dt):
            raise ValueError("dt must be positive and finite")

        self.omega = np.zeros((self.n, self.n), dtype=float)
        self.psi = np.zeros((self.n, self.n), dtype=float)
        self.time = 0.0

    def recommended_dt(self, re_val: float | None = None) -> float:
        r = self.reynolds if re_val is None else float(re_val)
        cfl_dt = 0.42 * self.h
        visc_factor = 0.12 if self.wall_order == 2 else 0.20
        visc_dt = visc_factor * r * self.h * self.h
        return float(min(cfl_dt, visc_dt))

    @property
    def cell_reynolds(self) -> float:
        return float(self.reynolds * self.h)

    def max_cfl(self) -> float:
        u, v = self.velocity()
        umax = float(np.max(np.abs(u) + np.abs(v)))
        return float(umax * self.dt / self.h)

    def solve_poisson(self, omega: np.ndarray) -> np.ndarray:
        psi = np.zeros_like(omega)
        w_hat = dstn(omega[1:-1, 1:-1], type=1)
        psi[1:-1, 1:-1] = idstn(-w_hat / self._eig, type=1)
        return psi

    def apply_wall_vorticity(self, omega: np.ndarray, psi: np.ndarray) -> None:
        inv_h2 = 1.0 / (self.h * self.h)
        if self.wall_order == 2:
            # 2nd-order Woods (1954) / Jensen (1959) no-slip wall vorticity
            omega[0, :] = (-4.0 * psi[1, :] + 0.5 * psi[2, :]) * inv_h2
            omega[-1, :] = (
                -4.0 * psi[-2, :] + 0.5 * psi[-3, :]
            ) * inv_h2 - 3.0 * self.u_lid / self.h
            omega[:, 0] = (-4.0 * psi[:, 1] + 0.5 * psi[:, 2]) * inv_h2
            omega[:, -1] = (-4.0 * psi[:, -2] + 0.5 * psi[:, -3]) * inv_h2
        else:
            # 1st-order Thom (1933) no-slip wall vorticity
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

    def _advection(self, omega: np.ndarray, psi: np.ndarray) -> np.ndarray:
        j1 = (
            (psi[1:-1, 2:] - psi[1:-1, :-2]) * (omega[2:, 1:-1] - omega[:-2, 1:-1])
            - (psi[2:, 1:-1] - psi[:-2, 1:-1]) * (omega[1:-1, 2:] - omega[1:-1, :-2])
        ) / (4.0 * self.h * self.h)
        return (j1 + self._j_plus_cross(psi, omega) - self._j_plus_cross(omega, psi)) / 3.0

    def _wall_laplacian_inhomogeneous(self, omega: np.ndarray) -> np.ndarray:
        """Boundary strip contribution B_wall / h^2 sonabla_h^2 omega = L_0 omega_int + B_wall/h^2."""
        b = np.zeros((self.n - 2, self.n - 2), dtype=float)
        b[0, :] += omega[0, 1:-1]
        b[-1, :] += omega[-1, 1:-1]
        b[:, 0] += omega[1:-1, 0]
        b[:, -1] += omega[1:-1, -1]
        return b / (self.h * self.h)

    def _rhs_explicit(self, omega: np.ndarray, psi: np.ndarray, re_val: float) -> np.ndarray:
        adv = self._advection(omega, psi)
        l1 = self._lap_unscaled(omega)
        diff = l1 / (re_val * self.h * self.h)
        if self.biharmonic_coeff > 0:
            padded = np.zeros_like(omega)
            padded[1:-1, 1:-1] = l1
            diff = diff - self.biharmonic_coeff * self._lap_unscaled(padded)
        return adv + diff

    def _step_imex_cn(self, dt: float, re_val: float) -> None:
        """2-stage Predictor-Corrector Spectral IMEX Crank-Nicolson step in DST-I space.

        Diagonalizes the homogeneous 5-point Dirichlet Laplacian L_0 via DST-I so interior
        viscous diffusion is unconditionally stable even at low Re or fine grids.
        """
        w0 = self.omega
        psi0 = self.psi
        self.apply_wall_vorticity(w0, psi0)
        alpha = 0.5 * dt / re_val
        denom = 1.0 - alpha * self._eig  # _eig < 0, so denom > 1

        # Explicit interior operator + inhomogeneous boundary strip
        adv0 = self._advection(w0, psi0)
        b0 = self._wall_laplacian_inhomogeneous(w0) / re_val
        w0_hat = dstn(w0[1:-1, 1:-1], type=1)
        f0_hat = dstn(adv0 + b0, type=1)

        # Stage 1: Predictor to t + dt
        w1_hat = ((1.0 + alpha * self._eig) * w0_hat + dt * f0_hat) / denom
        w1 = np.zeros_like(w0)
        w1[1:-1, 1:-1] = idstn(w1_hat, type=1)
        psi1 = self.solve_poisson(w1)
        self.apply_wall_vorticity(w1, psi1)

        # Stage 2: Trapezoidal Corrector
        adv1 = self._advection(w1, psi1)
        b1 = self._wall_laplacian_inhomogeneous(w1) / re_val
        f1_hat = dstn(adv1 + b1, type=1)
        w_next_hat = ((1.0 + alpha * self._eig) * w0_hat + 0.5 * dt * (f0_hat + f1_hat)) / denom

        w0[1:-1, 1:-1] = idstn(w_next_hat, type=1)
        self.psi = self.solve_poisson(w0)
        self.apply_wall_vorticity(w0, self.psi)

    def _step_ssp_rk3(self, dt: float, re_val: float) -> None:
        """3-stage Strong-Stability-Preserving Runge-Kutta (Shu-Osher SSP-RK3) step.

        Includes [-i*sqrt(3), +i*sqrt(3)] on the imaginary axis, stabilizing non-dissipative
        Arakawa advection without artificial damping. Refreshes wall vorticity after every solve.
        """
        w = self.omega
        psi0 = self.psi
        self.apply_wall_vorticity(w, psi0)
        w0_int = w[1:-1, 1:-1].copy()

        # Stage 1
        k1 = self._rhs_explicit(w, psi0, re_val)
        w1 = np.zeros_like(w)
        w1[1:-1, 1:-1] = w0_int + dt * k1
        psi1 = self.solve_poisson(w1)
        self.apply_wall_vorticity(w1, psi1)

        # Stage 2
        k2 = self._rhs_explicit(w1, psi1, re_val)
        w2 = np.zeros_like(w)
        w2[1:-1, 1:-1] = 0.75 * w0_int + 0.25 * (w1[1:-1, 1:-1] + dt * k2)
        psi2 = self.solve_poisson(w2)
        self.apply_wall_vorticity(w2, psi2)

        # Stage 3
        k3 = self._rhs_explicit(w2, psi2, re_val)
        w[1:-1, 1:-1] = (1.0 / 3.0) * w0_int + (2.0 / 3.0) * (w2[1:-1, 1:-1] + dt * k3)
        self.psi = self.solve_poisson(w)
        self.apply_wall_vorticity(w, self.psi)

    def step(
        self,
        n_steps: int = 1,
        *,
        re_override: float | None = None,
        scheme: str = "auto",
    ) -> None:
        """Advance n_steps of exact length self.dt (never silently alters self.dt)."""
        positive_int(n_steps, "n_steps")
        re_val = self.reynolds if re_override is None else float(re_override)
        dt = self.dt
        visc_num = dt / (re_val * self.h * self.h)
        use_imex = scheme == "imex" or (scheme == "auto" and visc_num > 0.14)
        if not use_imex and scheme == "rk3" and visc_num > 0.25:
            raise ValueError(
                f"explicit viscous number dt/(Re*h^2)={visc_num:.3f} exceeds stability bound; "
                "reduce dt or use scheme='imex'"
            )
        for _ in range(n_steps):
            if use_imex:
                self._step_imex_cn(dt, re_val)
            else:
                self._step_ssp_rk3(dt, re_val)
            if re_override is None:
                self.time += dt

    def spinup(self, *, duration_per_stage: float = 8.0) -> None:
        """Viscosity-continuation warm-start to develop core and corner eddies."""
        ladder = [r for r in (250.0, 1000.0, 4000.0) if r < self.reynolds] + [self.reynolds]
        old_dt = self.dt
        try:
            for r_stage in ladder:
                stage_dt = min(0.45 * self.h, max(0.08 * self.h, self.recommended_dt(r_stage)))
                steps = max(50, int(math.ceil(duration_per_stage / stage_dt - 1e-12)))
                self.dt = duration_per_stage / steps
                self.step(steps, re_override=r_stage, scheme="auto")
        finally:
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
        """Integrate global energy, enstrophy, angular momentum, and palinstrophy via 2D trapezoid rule."""
        self.apply_wall_vorticity(self.omega, self.psi)
        u, v = self.velocity()
        w2d = self._trap_w2d
        energy = float(0.5 * np.sum((u * u + v * v) * w2d))
        enstrophy = float(0.5 * np.sum((self.omega * self.omega) * w2d))
        yy, xx = np.meshgrid(self.y - 0.5, self.x - 0.5, indexing="ij")
        ang_mom = float(np.sum((xx * v - yy * u) * w2d))
        gw_y = (self.omega[2:, 1:-1] - self.omega[:-2, 1:-1]) / (2.0 * self.h)
        gw_x = (self.omega[1:-1, 2:] - self.omega[1:-1, :-2]) / (2.0 * self.h)
        palinstrophy = float(0.5 * np.sum(gw_x * gw_x + gw_y * gw_y) * (self.h * self.h))
        return {
            "energy": energy,
            "enstrophy": enstrophy,
            "angular_momentum": ang_mom,
            "parinstrophy": palinstrophy,
            "palinstrophy": palinstrophy,
        }

    def topology(
        self,
        *,
        psi_threshold: float = 2e-5,
        persistence_tau: float | None = None,
    ) -> FlowTopology:
        return extract_flow_topology(
            self.psi, psi_threshold=psi_threshold, persistence_tau=persistence_tau
        )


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
    persistence_tau: float | None = None,
    max_field_snapshots: int = 6,
) -> dict[str, object]:
    """Run 2D lid-driven cavity simulation and export TFDA-compatible TSVs + field snapshots."""
    positive_int(reynolds, "reynolds")
    if (
        not np.isfinite([duration, sample_step]).all()
        or sample_step <= 0
        or duration < 2 * sample_step - 1e-12
    ):
        raise ValueError("require finite 0 < sample_step and duration >= 2 * sample_step")
    n_samples = int(round(duration / sample_step))
    if n_samples < 2 or abs(n_samples * sample_step - duration) > 1e-6 * max(1.0, duration):
        raise ValueError("duration must be an integer multiple (>= 2) of sample_step")

    out = new_run(Path(out_dir))
    energy_dir = out / "energy"
    energy_dir.mkdir()

    solver = CavityFlowSolver(reynolds=float(reynolds), grid_points=grid_points)
    if spinup:
        solver.spinup()
    if perturb:
        # Off-center counter-signed perturbations to excite unsteady corner-vortex modes
        solver.inject_vortex_impulse(0.76, 0.24, strength=4.5, radius=0.055)
        solver.inject_vortex_impulse(0.24, 0.24, strength=-3.5, radius=0.055)

    stable_dt = solver.recommended_dt()
    substeps = max(1, int(math.ceil(sample_step / stable_dt - 1e-12)))
    solver.dt = sample_step / substeps

    snap_indices = set(
        np.linspace(
            0, max(0, n_samples - 1), min(max_field_snapshots, n_samples), dtype=int
        ).tolist()
    )

    cot_rows = []
    energy_rows = []
    snap_times, snap_psi, snap_omega, snap_meta = [], [], [], []
    # Cache representative snapshots by LOCATION-ANNOTATED state identity (fixes Codex F10)
    rep_by_state: dict[str, dict[str, object]] = {}

    solver.time = 0.0
    for idx in range(n_samples):
        solver.step(substeps)
        expected_t = (idx + 1) * sample_step
        if abs(solver.time - expected_t) > 1e-9 * max(1.0, expected_t):
            raise AssertionError(f"integration clock drift: {solver.time} vs {expected_t}")
        t_val = round(expected_t, 6)
        topo = solver.topology(psi_threshold=psi_threshold, persistence_tau=persistence_tau)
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
            "annotated_cot": topo.annotated_cot,
            "info": topo.info,
            "corner_codes": list(topo.corner_codes),
            "primary_center": list(topo.primary_center),
            "elliptic_centers": topo.elliptic_centers,
            "saddle_points": topo.saddle_points,
            "total_persistence": topo.total_persistence,
            "persistence_pairs": topo.persistence_pairs,
        }
        if topo.annotated_cot not in rep_by_state:
            rep_by_state[topo.annotated_cot] = {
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

    from .cot import annotate
    from .graph import build_graph, graph_metrics
    from .markov import jump_chain_memory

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

    rep_states_meta = []
    rep_psi_list = []
    rep_omega_list = []
    for node_rank, nrow in enumerate(nodes_sorted.head(6).itertuples()):
        st_label = str(nrow.node_id)
        entry = rep_by_state.get(st_label)
        if entry is None:
            match_rows = graph_res.frames.index[graph_res.frames.state == st_label]
            first_idx = int(match_rows[0])
            fallback_key = next(iter(rep_by_state))
            entry = rep_by_state[fallback_key]
            _ = first_idx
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
            "weight": int(d.get("weight", 0)),
            "skip_transitions": int(d.get("skip_transitions", 0)),
        }
        for u, v, d in graph_res.graph.edges(data=True)
    ]
    node_table = [
        {
            "rank": idx,
            "state": str(r.node_id),
            "samples": int(r.sample_count),
            "visits": int(r.visits),
            "exposure_time": float(r.exposure_time),
        }
        for idx, r in enumerate(nodes_sorted.itertuples())
    ]
    g_metrics = graph_metrics(graph_res.graph)
    mem_metrics = jump_chain_memory(graph_res.frames.state.to_numpy(dtype=object))

    npz_path = out / "flow_snapshots.npz"
    np.savez_compressed(
        npz_path,
        x=solver.x,
        y=solver.y,
        times=np.asarray(snap_times, dtype=float),
        psi=np.asarray(snap_psi, dtype=float),
        omega=np.asarray(snap_omega, dtype=float),
        rep_psi=np.asarray(rep_psi_list, dtype=float),
        rep_omega=np.asarray(rep_omega_list, dtype=float),
        ts_time=cot_df.time.to_numpy(dtype=float),
        ts_energy=en_df.energy.to_numpy(dtype=float),
        ts_enstrophy=en_df.enstrophy.to_numpy(dtype=float),
        ts_state_rank=ts_state_rank,
        reynolds=np.asarray(reynolds, dtype=int),
    )
    meta_path = out / "flow_snapshots_meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "reynolds": reynolds,
                "grid_points": grid_points,
                "dt": solver.dt,
                "substeps": substeps,
                "sample_step": sample_step,
                "psi_threshold": psi_threshold,
                "persistence_tau": persistence_tau,
                "cell_reynolds": solver.cell_reynolds,
                "snapshots": snap_meta,
                "representative_states": rep_states_meta,
                "graph_nodes": node_table,
                "graph_edges": edge_table,
                "graph_metrics": g_metrics,
                "markov_memory": mem_metrics,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    unique_cots = sorted({r["cot"] for r in cot_rows})
    summary: dict[str, object] = {
        "reynolds": reynolds,
        "grid_points": grid_points,
        "samples": n_samples,
        "sample_step": sample_step,
        "solver_dt": solver.dt,
        "substeps": substeps,
        "cell_reynolds": solver.cell_reynolds,
        "unique_raw_cots": len(unique_cots),
        "annotated_graph_nodes": g_metrics["nodes"],
        "annotated_graph_edges": g_metrics["edges"],
        "transitions": g_metrics["transitions"],
        "markov_memory": mem_metrics,
        "cot_file": cot_path.name,
        "energy_file": str(en_path.relative_to(out)),
        "snapshots_file": npz_path.name,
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
            "persistence_tau": persistence_tau,
        },
        results=summary,
    )
    return summary
