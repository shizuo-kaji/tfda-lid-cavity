"""Publication-style diagnostic figures from completed run tables (lazy matplotlib import)."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import periodogram


def _resolve_case_file(directory: Path, re_val: int, suffix: str) -> Path | None:
    for prefix in (f"{re_val}", f"Re{re_val}", f"Re_{re_val}"):
        candidate = directory / f"{prefix}_{suffix}"
        if candidate.is_file():
            return candidate
    return None


def _discover_reynolds_by_suffix(directory: Path, suffix: str) -> list[int]:
    found = set()
    for p in directory.glob(f"*_{suffix}"):
        stem = p.name[: -len(f"_{suffix}")]
        m = re.fullmatch(r"(?:Re_?)?(\d+)", stem)
        if m:
            found.add(int(m.group(1)))
    return sorted(found)


def _pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("install lid-cavity[plot] (matplotlib) to render figures") from exc
    return plt


def plot_period_profiles(
    run_dir: Path,
    out_dir: Path | None = None,
    *,
    reynolds: list[int] | None = None,
    xlim: tuple[float, float] = (2.0, 40.0),
) -> list[Path]:
    """Render multi-Reynolds recurrence, ACF, and Hann PSD period profile grids."""
    plt = _pyplot()
    run_dir = Path(run_dir)
    out_dir = run_dir if out_dir is None else Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if reynolds is None:
        available = _discover_reynolds_by_suffix(run_dir, "curves.csv")
        default_six = [14000, 15000, 15300, 15400, 15500, 16000]
        reynolds = [r for r in default_six if r in available] or available
    if not reynolds:
        raise ValueError(f"no *_curves.csv files found in {run_dir}")

    fig, axes = plt.subplots(
        len(reynolds),
        3,
        figsize=(13, 2.5 * len(reynolds)),
        sharex=True,
        squeeze=False,
        layout="constrained",
    )
    colors = ("#007C83", "#AD4B22", "#5066AD")
    titles = (
        "COT equality recurrence",
        "Standardized energy ACF",
        "Hann periodogram (period axis)",
    )
    ylabels = ("Corrected recurrence", "Energy ACF", "Fraction of spectral power")
    for row, re_val in enumerate(reynolds):
        curve_path = _resolve_case_file(run_dir, re_val, "curves.csv")
        peak_path = _resolve_case_file(
            run_dir, re_val, "full_candidates.csv"
        ) or _resolve_case_file(run_dir, re_val, "candidates.csv")
        if curve_path is None or peak_path is None:
            raise ValueError(f"missing curves or candidates CSV for Re={re_val} in {run_dir}")
        profile = pd.read_csv(curve_path)
        peaks = pd.read_csv(peak_path)
        for col, method in enumerate(("recurrence", "acf", "fft")):
            ax = axes[row, col]
            p = profile[profile.method == method]
            q = peaks[peaks.method == method].head(3)
            ax.plot(p.period, p.score, lw=1.0, color=colors[col])
            ax.scatter(q.period, q.score, s=18, color="black", zorder=3)
            ax.axhline(0, color=".7", lw=0.5)
            ax.grid(alpha=0.15)
            ax.set_xlim(*xlim)
            ax.set_ylabel(f"Re = {re_val}\n{ylabels[col]}" if col == 0 else ylabels[col])
            if row == 0:
                ax.set_title(titles[col])
            if row == len(reynolds) - 1:
                ax.set_xlabel("Lag / candidate period (flow time units)")
    fig.suptitle(
        f"Matched records; search {xlim[0]:g}–{xlim[1]:g}\n"
        "Dots: three largest interior local maxima (descriptive candidates, not certified base periods)",
        fontsize=12,
    )
    saved = [out_dir / "period_profiles.png", out_dir / "period_profiles.svg"]
    fig.savefig(saved[0], dpi=160)
    fig.savefig(saved[1])
    plt.close(fig)

    summary_path = run_dir / "summary.csv"
    if summary_path.is_file():
        s = pd.read_csv(summary_path)
        if {"reynolds", "method", "period"} <= set(s.columns):
            fig2, ax2 = plt.subplots(figsize=(10, 4.5), layout="constrained")
            for method, label in [
                ("recurrence", "COT recurrence"),
                ("acf", "Energy ACF"),
                ("fft", "Energy spectrum"),
            ]:
                part = s[s.method == method]
                ax2.plot(part.reynolds, part.period, "o-", ms=4, label=label)
            ax2.set(
                xlabel="Reynolds number",
                ylabel="Highest-ranked candidate period",
                title="Highest-ranked candidate period across Reynolds numbers",
            )
            ax2.legend()
            ax2.grid(alpha=0.2)
            p_png = out_dir / "period_candidates_vs_re.png"
            p_svg = out_dir / "period_candidates_vs_re.svg"
            fig2.savefig(p_png, dpi=160)
            fig2.savefig(p_svg)
            plt.close(fig2)
            saved.extend([p_png, p_svg])
    return saved


def plot_harmonic_diagnostics(run_dir: Path, out_dir: Path | None = None) -> list[Path]:
    """Render held-out harmonic Brier skill S_H and carrier recurrence R_phi vs. Reynolds number."""
    plt = _pyplot()
    run_dir = Path(run_dir)
    out_dir = run_dir if out_dir is None else Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(run_dir / "summary.csv").sort_values("reynolds")
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.0), sharex=True, layout="constrained")
    primary_label = "Primary $H$"
    manifest_path = run_dir / "manifest.json"
    if manifest_path.is_file():
        import json

        meta = json.loads(manifest_path.read_text(encoding="utf-8"))
        h_cfg = meta.get("settings", {}).get("parameters", {}).get("harmonics")
        if h_cfg is not None:
            primary_label = f"$H={h_cfg}$"
    extra_h = sorted(
        int(c.removeprefix("test_skill_H"))
        for c in summary.columns
        if c.startswith("test_skill_H") and c.removeprefix("test_skill_H").isdigit()
    )
    styles = [("#88b8cf", "^--"), ("#c47a1c", "s-"), ("#2b8a3e", "d:")]
    series_specs = [("carrier_test_skill", primary_label, "#176a97", "o-")]
    for idx_h, h_val in enumerate(extra_h):
        col_c, sty_c = styles[idx_h % len(styles)]
        series_specs.append((f"test_skill_H{h_val}", f"$H={h_val}$", col_c, sty_c))
    for col, label, color, style in series_specs:
        if col in summary:
            axes[0].plot(
                summary.reynolds, summary[col], style, color=color, markersize=3.5, label=label
            )
    axes[0].set_ylabel("Held-out Brier skill $S_H$")
    axes[0].legend(loc="lower left", ncol=3, fontsize=8)
    axes[0].set_ylim(-0.05, 1.04)
    if "recurrence_near_carrier" in summary:
        axes[1].plot(
            summary.reynolds,
            summary.recurrence_near_carrier,
            "o-",
            color="#176a97",
            markersize=3.5,
        )
    axes[1].set_ylabel("Carrier recurrence $R_\\phi$")
    axes[1].set_xlabel("Reynolds number $Re$")
    for letter, ax in zip("ab", axes):
        ax.set_title(f"({letter})", loc="left", fontsize=10)
        ax.grid(alpha=0.2)
    saved = [out_dir / "harmonic_diagnostics.png", out_dir / "harmonic_diagnostics.svg"]
    fig.savefig(saved[0], dpi=160)
    fig.savefig(saved[1])
    plt.close(fig)
    return saved


def plot_matched_spectra(
    harmonic_dir: Path,
    frames_dir: Path,
    out_dir: Path | None = None,
    *,
    reynolds: list[int] | None = None,
    sample_rate: float = 100.0,
) -> list[Path]:
    """Compare normalized COT indicator power sum and global kinetic energy PSD."""
    plt = _pyplot()
    harmonic_dir, frames_dir = Path(harmonic_dir), Path(frames_dir)
    out_dir = harmonic_dir if out_dir is None else Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reynolds = [14000, 15000, 15300, 15400, 15500, 16000] if reynolds is None else reynolds
    ncols = 2
    nrows = (len(reynolds) + 1) // 2
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(7.0, 2.2 * nrows),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    for idx, (re_val, ax) in enumerate(zip(reynolds, axes.flat)):
        spec_path = _resolve_case_file(harmonic_dir, re_val, "indicator_spectrum.csv")
        frame_path = _resolve_case_file(frames_dir, re_val, "frames.csv")
        if spec_path is None or frame_path is None:
            raise ValueError(f"missing spectrum or frames CSV for Re={re_val}")
        spec = pd.read_csv(spec_path)
        frame = pd.read_csv(frame_path)
        fs = sample_rate
        if "time" in frame and len(frame) > 1:
            dt_est = float(np.median(np.diff(frame.time.to_numpy(float))))
            if dt_est > 0:
                fs = 1.0 / dt_est
        freq, en_psd = periodogram(frame.energy.to_numpy(), fs=fs, window="hann")
        sel_cot = (spec.frequency >= 0.025) & (spec.frequency <= 0.5)
        sel_en = (freq >= 0.025) & (freq <= 0.5)
        ax.plot(
            spec.frequency,
            spec.power / spec.loc[sel_cot, "power"].max(),
            label="COT indicator sum",
            color="#176a97",
            linewidth=1.1,
        )
        ax.plot(
            freq,
            en_psd / en_psd[sel_en].max(),
            label="Global kinetic energy",
            color="#c47a1c",
            linewidth=1.1,
        )
        ax.set(xlim=(0.025, 0.5), ylim=(-0.025, 1.06))
        ax.set_title(f"({chr(ord('a') + idx)}) $Re={re_val}$", loc="left", fontsize=9)
        ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8)
    fig.supxlabel("Frequency $f$ (inverse flow time)", fontsize=10)
    fig.supylabel("Normalized spectral power", fontsize=10)
    saved = [out_dir / "matched_spectra.png", out_dir / "matched_spectra.svg"]
    fig.savefig(saved[0], dpi=160)
    fig.savefig(saved[1])
    plt.close(fig)
    return saved


def plot_dependence_comparison(
    categorical_dir: Path,
    ccm_dir: Path,
    out_dir: Path,
    *,
    reynolds: list[int] | None = None,
) -> list[Path]:
    """Side-by-side panels of corner categorical Brier gain and global energy/enstrophy CCM."""
    plt = _pyplot()
    categorical_dir, ccm_dir, out_dir = Path(categorical_dir), Path(ccm_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reynolds = [14000, 15000, 15300, 15400, 15500, 16000] if reynolds is None else reynolds
    fig, axes = plt.subplots(
        len(reynolds), 2, figsize=(11, 2.6 * len(reynolds)), squeeze=False, layout="constrained"
    )
    for row, re_val in enumerate(reynolds):
        ax_l = axes[row, 0]
        for dir_idx, (a, b, color) in enumerate([("c0", "c1", "#007C83"), ("c1", "c0", "#AD4B22")]):
            p = _resolve_case_file(
                categorical_dir, re_val, f"{a}_to_{b}_curve.csv"
            ) or _resolve_case_file(categorical_dir, re_val, f"direction{dir_idx}_curve.csv")
            if p is not None and p.is_file():
                df = pd.read_csv(p)
                pos_h = df[df.horizon > 0]
                target_h = (
                    30
                    if (df.horizon == 30).any()
                    else (
                        int(pos_h.horizon.iloc[0]) if not pos_h.empty else int(df.horizon.iloc[0])
                    )
                )
                df = df[df.horizon == target_h]
                s = df.groupby("library_size").incremental_gain.agg(["mean", "min", "max"])
                ax_l.plot(s.index, s["mean"], "o-", label=f"{a} -> {b}", color=color)
                ax_l.fill_between(s.index, s["min"], s["max"], alpha=0.12, color=color)
        ax_l.axhline(0, color=".4", ls="--", lw=0.8)
        ax_l.set_ylabel(f"Re={re_val}\nIncremental Brier gain")
        ax_l.grid(alpha=0.15)

        ax_r = axes[row, 1]
        ccm_candidates = [
            ccm_dir / f"Re{re_val}" / f"Re{re_val}_curve.csv",
            ccm_dir / f"Re{re_val}_curve.csv",
            ccm_dir / f"{re_val}_curve.csv",
        ]
        ccm_path = next((c for c in ccm_candidates if c.is_file()), None)
        if ccm_path is not None:
            df = pd.read_csv(ccm_path)
            df = df[df.target_horizon == 0]
            for a, b, color in [
                ("energy", "enstrophy", "#5066AD"),
                ("enstrophy", "energy", "#AA648B"),
            ]:
                s = df[df.manifold == a].groupby("library_size").rho.agg(["mean", "min", "max"])
                ax_r.plot(s.index, s["mean"], "o-", label=f"{a} reconstructs {b}", color=color)
                ax_r.fill_between(s.index, s["min"], s["max"], alpha=0.12, color=color)
        else:
            ax_r.text(0.5, 0.5, "No CCM curve", ha="center", transform=ax_r.transAxes)
        ax_r.set_ylabel("CCM correlation")
        ax_r.grid(alpha=0.15)
        if row == 0:
            axes[row, 0].set_title("Corner categories: held-out prediction (h=0.3)")
            axes[row, 1].set_title("Global energy/enstrophy: CCM reconstruction (h=0)")
            axes[row, 0].legend(fontsize=8)
            axes[row, 1].legend(fontsize=8)
        if row == len(reynolds) - 1:
            axes[row, 0].set_xlabel("Training/validation library size")
            axes[row, 1].set_xlabel("CCM library size within held-out interval")
    fig.suptitle(
        "Distinct observables and estimands (not a common causal scale)",
        fontsize=11,
    )
    saved = [
        out_dir / "categorical_and_global_ccm.png",
        out_dir / "categorical_and_global_ccm.svg",
    ]
    fig.savefig(saved[0], dpi=150)
    fig.savefig(saved[1])
    plt.close(fig)
    return saved


def _draw_single_flow_field(
    ax, x, y, psi, omega, info, neg_levels, pos_levels, title, border_color=None
):
    w_lim = max(4.0, float(np.percentile(np.abs(omega[2:-2, 2:-2]), 96)))
    ax.pcolormesh(
        x,
        y,
        np.clip(omega, -w_lim, w_lim),
        cmap="RdBu_r",
        shading="gouraud",
        vmin=-w_lim,
        vmax=w_lim,
        alpha=0.85,
    )
    ax.contour(x, y, psi, levels=neg_levels, colors="#0f172a", linewidths=0.8, linestyles="solid")
    if psi.max() > pos_levels[0]:
        valid_pos = pos_levels[pos_levels < psi.max()]
        if len(valid_pos):
            ax.contour(
                x, y, psi, levels=valid_pos, colors="#d97706", linewidths=1.05, linestyles="solid"
            )
    px, py, _ = info["primary_center"]
    ax.plot(
        px,
        py,
        marker="*",
        color="#0f172a",
        markersize=7.5,
        markeredgecolor="white",
        markeredgewidth=0.6,
    )
    for ec in info["elliptic_centers"]:
        ax.plot(
            ec["x"],
            ec["y"],
            marker="o",
            color="#f59e0b",
            markersize=5.0,
            markeredgecolor="#0f172a",
            markeredgewidth=0.7,
        )
    for sp in info["saddle_points"]:
        ax.plot(
            sp["x"],
            sp["y"],
            marker="X",
            color="#dc2626",
            markersize=6.0,
            markeredgecolor="white",
            markeredgewidth=0.6,
        )
    ax.set_aspect("equal")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.set_title(title, fontsize=8.3, color=border_color or "#0f172a", fontweight="bold")
    if border_color:
        for spine in ax.spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linewidth(2.0)


def plot_flow_simulation(sim_dir: Path, out_dir: Path | None = None) -> list[Path]:
    """Render integrated 2D flow + COT transition graph figure and snapshot sequence."""
    import json

    from matplotlib.colors import ListedColormap
    from matplotlib.patches import FancyArrowPatch

    plt = _pyplot()
    sim_dir = Path(sim_dir)
    out_dir = sim_dir if out_dir is None else Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    npz_path = sim_dir / "flow_snapshots.npz"
    meta_path = sim_dir / "flow_snapshots_meta.json"
    if not npz_path.is_file() or not meta_path.is_file():
        raise ValueError(f"missing flow_snapshots.npz or flow_snapshots_meta.json in {sim_dir}")

    with np.load(npz_path) as data:
        re_val = int(data["reynolds"])
        x, y = data["x"], data["y"]
        psi_snaps = data["psi"]
        omega_snaps = data["omega"]
        rep_psi = data["rep_psi"] if "rep_psi" in data else psi_snaps[:4]
        rep_omega = data["rep_omega"] if "rep_omega" in data else omega_snaps[:4]
        ts_t = data["ts_time"]
        ts_e = data["ts_energy"]
        ts_z = data["ts_enstrophy"]
        ts_rank = (
            data["ts_state_rank"] if "ts_state_rank" in data else np.zeros(len(ts_t), dtype=int)
        )

    raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if isinstance(raw_meta, list):
        snaps_meta = raw_meta
        rep_meta = raw_meta[:4]
        nodes_meta = [{"rank": 0, "state": raw_meta[0]["cot"], "samples": len(ts_t), "visits": 1}]
        edges_meta = []
        g_metrics = {"nodes": 1, "edges": 0, "transitions": 0.0, "occupancy_entropy_bits": 0.0}
    else:
        snaps_meta = raw_meta["snapshots"]
        rep_meta = raw_meta.get("representative_states", snaps_meta[:4])
        nodes_meta = raw_meta.get("nodes", [])
        edges_meta = raw_meta.get("edges", [])
        g_metrics = raw_meta.get("graph_metrics", {})

    state_palette = [
        "#007c83",
        "#176a97",
        "#c47a1c",
        "#ad4b22",
        "#6b4c9a",
        "#2b8a3e",
        "#4f6d7a",
        "#b45309",
        "#0284c7",
        "#9333ea",
        "#15803d",
        "#be123c",
    ]

    def node_color(r: int) -> str:
        return state_palette[r % len(state_palette)]

    psi_min_global = float(min(-1e-3, np.min(psi_snaps), np.min(rep_psi)))
    psi_max_global = float(max(1e-4, np.max(psi_snaps), np.max(rep_psi)))
    neg_levels = np.linspace(psi_min_global * 0.96, -1e-4, 9)
    pos_levels = np.geomspace(2.5e-5, max(5e-5, psi_max_global * 0.92), 6)

    # 1. Integrated Figure: COT Transition Graph + Per-State 2D Flow Fields + Synchronized Timeline
    fig_int = plt.figure(figsize=(13.2, 8.8), layout="constrained")
    gs = fig_int.add_gridspec(
        3, 4, height_ratios=[1.25, 1.25, 0.95], width_ratios=[1.35, 0.35, 1.0, 1.0]
    )
    ax_graph = fig_int.add_subplot(gs[0:2, 0:2])

    n_nodes = max(1, len(nodes_meta))
    total_samples = max(1, sum(nd["samples"] for nd in nodes_meta))
    pos_xy = {}
    if n_nodes == 1:
        pos_xy[0] = (0.0, 0.0)
    elif n_nodes <= 12:
        for r in range(n_nodes):
            ang = np.pi / 2.0 - 2.0 * np.pi * r / n_nodes
            pos_xy[r] = (0.78 * np.cos(ang), 0.78 * np.sin(ang))
    else:
        inner_n = min(8, max(4, n_nodes // 3))
        for r in range(inner_n):
            ang = np.pi / 2.0 - 2.0 * np.pi * r / inner_n
            pos_xy[r] = (0.42 * np.cos(ang), 0.42 * np.sin(ang))
        outer_n = n_nodes - inner_n
        for idx, r in enumerate(range(inner_n, n_nodes)):
            ang = np.pi / 2.0 - 2.0 * np.pi * idx / outer_n
            pos_xy[r] = (0.86 * np.cos(ang), 0.86 * np.sin(ang))

    max_w = max([e["weight"] for e in edges_meta], default=1.0)
    edge_pairs = {(e["source"], e["target"]) for e in edges_meta}
    for e in edges_meta:
        u, v = e["source"], e["target"]
        if u == v or u not in pos_xy or v not in pos_xy:
            continue
        rad = 0.22 if (v, u) in edge_pairs else 0.10
        lw = 1.0 + 2.6 * (e["weight"] / max_w)
        alpha = 0.35 + 0.55 * np.sqrt(e["weight"] / max_w)
        arrow = FancyArrowPatch(
            pos_xy[u],
            pos_xy[v],
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>",
            mutation_scale=12 + 3 * (e["weight"] / max_w),
            lw=lw,
            color="#334155",
            alpha=float(alpha),
            shrinkA=14,
            shrinkB=15,
            zorder=2,
        )
        ax_graph.add_patch(arrow)

    for nd in nodes_meta:
        r = nd["rank"]
        px, py = pos_xy[r]
        frac = nd["samples"] / total_samples
        sz = 260 + 1350 * frac
        ax_graph.scatter(
            [px],
            [py],
            s=sz,
            color=node_color(r),
            edgecolors="#0f172a" if r < 4 else "white",
            linewidths=1.8 if r < 4 else 1.0,
            zorder=4,
        )
        ax_graph.text(
            px,
            py,
            f"S{r}",
            ha="center",
            va="center",
            color="white",
            fontsize=8.5 if sz >= 360 else 7.2,
            fontweight="bold",
            zorder=5,
        )

    ax_graph.set_xlim(-1.12, 1.12)
    ax_graph.set_ylim(-1.12, 1.12)
    ax_graph.set_aspect("equal")
    ax_graph.axis("off")
    occ_h = g_metrics.get("occupancy_entropy_bits", 0.0) or 0.0
    trans_cnt = int(round(g_metrics.get("transitions", 0.0) or 0.0))
    ax_graph.set_title(
        f"COT State Transition Graph ($Re={re_val}$)\n"
        f"$|V|={n_nodes}$, $|E|={len(edges_meta)}$, transitions={trans_cnt}, $H_{{\\mathrm{{occ}}}}={occ_h:.2f}$ bits",
        fontsize=10.2,
        fontweight="bold",
        color="#173b56",
    )

    # Top-Right 2x2 Representative Flow States S0..S3
    slots = [(0, 2), (0, 3), (1, 2), (1, 3)]
    for k, (gr, gc) in enumerate(slots):
        ax_f = fig_int.add_subplot(gs[gr, gc])
        if k >= len(rep_meta):
            ax_f.axis("off")
            continue
        rm = rep_meta[k]
        rank_k = rm.get("node_rank", k)
        share_pct = 100.0 * rm.get("samples", 0) / total_samples
        short_cot = rm.get("state", rm["cot"])
        if len(short_cot) > 30:
            short_cot = short_cot[:28] + "…"
        _draw_single_flow_field(
            ax_f,
            x,
            y,
            rep_psi[k],
            rep_omega[k],
            rm,
            neg_levels,
            pos_levels,
            f"Node S{rank_k} ({share_pct:.1f}%)\n{short_cot}",
            border_color=node_color(rank_k),
        )

    # Bottom Synchronized State Barcode + Energy/Enstrophy Timeline
    gs_bot = gs[2, :].subgridspec(2, 1, height_ratios=[0.42, 1.0], hspace=0.08)
    ax_bar = fig_int.add_subplot(gs_bot[0])
    ax_ts = fig_int.add_subplot(gs_bot[1], sharex=ax_bar)

    max_rank = max(0, int(np.max(ts_rank)))
    has_unresolved = bool(np.any(ts_rank < 0))
    unresolved_slot = max_rank + 1
    cmap_list = [node_color(r) for r in range(max_rank + 1)]
    if has_unresolved:
        cmap_list.append("#cbd5e1")
    clamped_ranks = np.where(ts_rank >= 0, ts_rank, unresolved_slot if has_unresolved else 0)
    upper_v = (unresolved_slot if has_unresolved else max_rank) + 0.5
    t_edges = (
        np.concatenate(
            [
                [ts_t[0] - 0.5 * (ts_t[1] - ts_t[0])],
                0.5 * (ts_t[:-1] + ts_t[1:]),
                [ts_t[-1] + 0.5 * (ts_t[-1] - ts_t[-2])],
            ]
        )
        if len(ts_t) > 1
        else np.array([ts_t[0] - 0.01, ts_t[0] + 0.01])
    )
    ax_bar.pcolormesh(
        t_edges,
        [0.0, 1.0],
        clamped_ranks[None, :],
        cmap=ListedColormap(cmap_list),
        vmin=-0.5,
        vmax=upper_v,
        shading="flat",
    )
    jump_idx = np.flatnonzero(np.diff(clamped_ranks) != 0)
    for j_i in jump_idx:
        t_jump = 0.5 * (ts_t[j_i] + ts_t[j_i + 1])
        ax_ts.axvline(t_jump, color="#94a3b8", lw=0.6, ls=":", alpha=0.7)
    ax_bar.set_yticks([0.5])
    ax_bar.set_yticklabels(["COT $S(t)$"], fontsize=8.5, fontweight="bold")
    ax_bar.tick_params(axis="x", labelbottom=False)

    ax_ts.plot(ts_t, ts_e, color="#007c83", lw=1.4, label="Kinetic energy $E(t)$")
    ax_ts.set_ylabel("$E(t)$", color="#007c83", fontweight="bold")
    ax_ts.grid(alpha=0.2)
    ax_ts_r = ax_ts.twinx()
    ax_ts_r.plot(ts_t, ts_z, color="#c47a1c", lw=1.2, ls="--", label="Enstrophy $Z(t)$")
    ax_ts_r.set_ylabel("$Z(t)$", color="#c47a1c", fontweight="bold")
    ax_ts.set_xlabel("Dimensionless simulation time $t$")
    ax_ts.set_xlim(float(t_edges[0]), float(t_edges[-1]))

    fig_int.suptitle(
        f"Integrated 2D Cavity Flow Simulation & COT State Transition Dynamics ($Re={re_val}$)",
        fontsize=12,
        fontweight="bold",
    )
    saved = [
        out_dir / "cavity_integrated_tfda.png",
        out_dir / "cavity_integrated_tfda.svg",
    ]
    fig_int.savefig(saved[0], dpi=160)
    fig_int.savefig(saved[1])
    plt.close(fig_int)

    # 2. Temporal Snapshot Sequence Figure
    n_snaps = len(snaps_meta)
    ncols = min(3, n_snaps)
    nrows = (n_snaps + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.0 * ncols, 4.1 * nrows), squeeze=False, layout="constrained"
    )
    for idx, ax in enumerate(axes.flat):
        if idx >= n_snaps:
            ax.axis("off")
            continue
        info = snaps_meta[idx]
        codes = tuple(info["corner_codes"])
        _draw_single_flow_field(
            ax,
            x,
            y,
            psi_snaps[idx],
            omega_snaps[idx],
            info,
            neg_levels,
            pos_levels,
            f"$t={info['time']:.2f}$  codes={codes}\n{info['cot']}",
        )
        ax.set_xlabel("$x$")
        ax.set_ylabel("$y$")
    fig.suptitle(
        f"2D Lid-Driven Cavity Temporal Snapshots ($Re={re_val}$): Vorticity $\\omega$, Streamlines $\\psi$, and COT",
        fontsize=11,
    )
    p_snap_png = out_dir / "cavity_flow_snapshots.png"
    p_snap_svg = out_dir / "cavity_flow_snapshots.svg"
    fig.savefig(p_snap_png, dpi=160)
    fig.savefig(p_snap_svg)
    plt.close(fig)
    saved.extend([p_snap_png, p_snap_svg])
    return saved
