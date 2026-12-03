"""
PlumeMesh-Open: Sub-USD 34/Node Solar LoRaWAN Fugitive Landfill Methane
Localization & Drift-Cancellation Physics Simulator.

Author: Santiago Zazo (2026)
License: MIT
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Physical constants for CH4 at 20 C, 1 atm
CH4_MOLAR_MASS_G_MOL = 16.04
MOLAR_VOLUME_M3_MOL = 0.02405
G_PER_M3_TO_PPM = (MOLAR_VOLUME_M3_MOL / CH4_MOLAR_MASS_G_MOL) * 1e6  # ~1499.38 ppm per g/m3? Wait: 1 g/m3 = (1/16.04) mol/m3 * 0.02405 m3/mol * 1e6 ppm = 1499.38 ppm
# Verify: 1 ppm CH4 = 1e-6 m3 CH4 / m3 air = (1e-6 / 0.02405) mol * 16.04 g/mol = 6.669e-4 g/m3 => 1 g/m3 = 1499.38 ppm.

AMBIENT_CH4_PPM = 1.95
GWP20_CH4 = 80.0  # IPCC AR6 fossil/non-fossil ~80-82.5; conservative 80 for 20-year GWP
HOURS_PER_YEAR = 8760.0


@dataclass(frozen=True)
class LandfillConfig:
    cell_size_m: float = 250.0
    center_xy: Tuple[float, float] = (125.0, 125.0)
    ring_radius_m: float = 115.0
    num_nodes: int = 6
    sensor_height_m: float = 1.5
    source_height_m: float = 0.25
    true_source_xy: Tuple[float, float] = (142.0, 168.0)
    true_flux_kg_h: float = 14.5
    num_steps: int = 72  # 12 hours at 10-min intervals
    dt_minutes: float = 10.0
    noise_sigma_ppm: float = 0.65
    seed: int = 20261203


def generate_perimeter_nodes(cfg: LandfillConfig) -> np.ndarray:
    """Return (N, 2) coordinates of perimeter sensor nodes in meters."""
    angles = np.linspace(0.0, 2.0 * np.pi, cfg.num_nodes, endpoint=False)
    cx, cy = cfg.center_xy
    xs = cx + cfg.ring_radius_m * np.cos(angles)
    ys = cy + cfg.ring_radius_m * np.sin(angles)
    return np.column_stack([xs, ys])


def briggs_sigma_yz(
    x_along: np.ndarray, stability: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Briggs open-country Pasquill-Gifford dispersion coefficients (meters)
    for stability class index 0 = Class C (slightly unstable), 1 = Class D (neutral).
    """
    x_safe = np.maximum(x_along, 1.0)
    sigma_y = np.where(
        stability == 0,
        0.11 * x_safe / np.sqrt(1.0 + 0.0001 * x_safe),
        0.08 * x_safe / np.sqrt(1.0 + 0.0001 * x_safe),
    )
    sigma_z = np.where(
        stability == 0,
        0.08 * x_safe / np.sqrt(1.0 + 0.0002 * x_safe),
        0.06 * x_safe / np.sqrt(1.0 + 0.0015 * x_safe),
    )
    return sigma_y, sigma_z


def gaussian_plume_unit_ppm(
    node_xy: np.ndarray,
    source_xy: Tuple[float, float],
    wind_dir_rad: np.ndarray,
    wind_speed_ms: np.ndarray,
    stability: np.ndarray,
    z_m: float = 1.5,
    h_m: float = 0.25,
) -> np.ndarray:
    """
    Compute unit-flux (1 kg/h) ground-reflecting Gaussian plume concentration [ppm]
    at each node (N) and timestep (T). Returns array of shape (T, N).
    `wind_dir_rad` is the direction the wind is blowing TOWARD (radians CCW from +x).
    """
    sx, sy = source_xy
    dx = node_xy[None, :, 0] - sx  # (1, N)
    dy = node_xy[None, :, 1] - sy  # (1, N)

    cos_a = np.cos(wind_dir_rad)[:, None]  # (T, 1)
    sin_a = np.sin(wind_dir_rad)[:, None]  # (T, 1)

    x_along = dx * cos_a + dy * sin_a      # (T, N)
    y_cross = -dx * sin_a + dy * cos_a     # (T, N)

    stab_grid = stability[:, None]         # (T, 1)
    sigma_y, sigma_z = briggs_sigma_yz(x_along, stab_grid)

    q_g_s = 1000.0 / 3600.0  # 1 kg/h in g/s
    u_safe = np.maximum(wind_speed_ms, 0.5)[:, None]

    vert = np.exp(-0.5 * ((z_m - h_m) / sigma_z) ** 2) + np.exp(
        -0.5 * ((z_m + h_m) / sigma_z) ** 2
    )
    cross = np.exp(-0.5 * (y_cross / sigma_y) ** 2)
    conc_g_m3 = (q_g_s / (2.0 * np.pi * u_safe * sigma_y * sigma_z)) * cross * vert

    # Zero strictly upwind or colocal singularity
    conc_g_m3 = np.where(x_along > 2.0, conc_g_m3, 0.0)
    return conc_g_m3 * G_PER_M3_TO_PPM


def upwind_differential_cancel(
    readings_ppm: np.ndarray,
    node_xy: np.ndarray,
    center_xy: Tuple[float, float],
    wind_dir_rad: np.ndarray,
    upwind_count: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Upwind-Gated Differential Self-Referencing Drift Canceler.
    At every timestep t, identifies the `upwind_count` most-upwind nodes relative
    to the wind vector and subtracts their median from all nodes at timestep t.
    Returns (compensated_ppm, estimated_baseline_ppm).
    """
    cx, cy = center_xy
    rel_x = node_xy[:, 0] - cx
    rel_y = node_xy[:, 1] - cy

    cos_a = np.cos(wind_dir_rad)[:, None]
    sin_a = np.sin(wind_dir_rad)[:, None]
    along_center = rel_x[None, :] * cos_a + rel_y[None, :] * sin_a  # (T, N)

    upwind_idx = np.argsort(along_center, axis=1)[:, :upwind_count]
    t_idx = np.arange(readings_ppm.shape[0])[:, None]
    upwind_vals = readings_ppm[t_idx, upwind_idx]
    baseline_est = np.median(upwind_vals, axis=1)  # (T,)
    compensated = readings_ppm - baseline_est[:, None]
    return compensated, baseline_est


def solve_inverse_plume(
    signal_ppm: np.ndarray,
    node_xy: np.ndarray,
    center_xy: Tuple[float, float],
    wind_dir_rad: np.ndarray,
    wind_speed_ms: np.ndarray,
    stability: np.ndarray,
    apply_upwind_op: bool = True,
    z_m: float = 1.5,
    h_m: float = 0.25,
) -> Dict[str, object]:
    """
    2D Rotating-Frame Inverse-Plume Localization Solver (coarse-to-fine grid).
    Returns estimated (x0, y0, Q), minimum RMSE, and full coarse loss map.
    """
    if apply_upwind_op:
        target, _ = upwind_differential_cancel(
            signal_ppm, node_xy, center_xy, wind_dir_rad
        )
    else:
        target = signal_ppm

    def eval_grid(xs: np.ndarray, ys: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        rmse_grid = np.zeros((len(ys), len(xs)))
        q_grid = np.zeros((len(ys), len(xs)))
        for iy, y0 in enumerate(ys):
            for ix, x0 in enumerate(xs):
                unit_f = gaussian_plume_unit_ppm(
                    node_xy, (float(x0), float(y0)), wind_dir_rad, wind_speed_ms, stability, z_m, h_m
                )
                if apply_upwind_op:
                    unit_f, _ = upwind_differential_cancel(
                        unit_f, node_xy, center_xy, wind_dir_rad
                    )
                denom = float(np.sum(unit_f * unit_f))
                if denom < 1e-9:
                    q_hat = 0.0
                    err = float(np.sqrt(np.mean(target ** 2)))
                else:
                    q_hat = max(0.0, float(np.sum(target * unit_f) / denom))
                    resid = target - q_hat * unit_f
                    err = float(np.sqrt(np.mean(resid ** 2)))
                rmse_grid[iy, ix] = err
                q_grid[iy, ix] = q_hat
        return rmse_grid, q_grid

    # Coarse grid covering interior landfill cell [35, 215] m
    xs_coarse = np.linspace(35.0, 215.0, 37)  # 5 m spacing
    ys_coarse = np.linspace(35.0, 215.0, 37)
    rmse_coarse, q_coarse = eval_grid(xs_coarse, ys_coarse)
    min_idx = np.unravel_index(np.argmin(rmse_coarse), rmse_coarse.shape)
    x_best_c = float(xs_coarse[min_idx[1]])
    y_best_c = float(ys_coarse[min_idx[0]])

    # Fine grid +-10 m at 0.5 m spacing
    xs_fine = np.linspace(max(25.0, x_best_c - 10.0), min(225.0, x_best_c + 10.0), 41)
    ys_fine = np.linspace(max(25.0, y_best_c - 10.0), min(225.0, y_best_c + 10.0), 41)
    rmse_fine, q_fine = eval_grid(xs_fine, ys_fine)
    f_idx = np.unravel_index(np.argmin(rmse_fine), rmse_fine.shape)

    return {
        "x_hat": float(xs_fine[f_idx[1]]),
        "y_hat": float(ys_fine[f_idx[0]]),
        "q_hat": float(q_fine[f_idx]),
        "min_rmse": float(rmse_fine[f_idx]),
        "xs_coarse": xs_coarse,
        "ys_coarse": ys_coarse,
        "rmse_coarse": rmse_coarse,
    }


def simulate_dataset(cfg: LandfillConfig) -> Dict[str, np.ndarray]:
    """Generate deterministic 12-hour shifting-wind synthetic landfill dataset."""
    rng = np.random.default_rng(cfg.seed)
    t_hours = np.arange(cfg.num_steps) * (cfg.dt_minutes / 60.0)

    # Wind rotates smoothly across 190 degrees over 12 hours (-35 deg to +155 deg)
    wind_deg = np.linspace(-35.0, 155.0, cfg.num_steps) + rng.normal(0.0, 3.0, cfg.num_steps)
    wind_dir_rad = np.deg2rad(wind_deg)
    wind_speed_ms = 3.1 + 0.9 * np.sin(np.pi * t_hours / 12.0) + rng.normal(0.0, 0.2, cfg.num_steps)
    wind_speed_ms = np.clip(wind_speed_ms, 1.4, 5.5)

    # First 6 hours daytime Class C (0), next 6 hours evening/night Class D (1)
    stability = np.where(t_hours < 6.0, 0, 1)

    node_xy = generate_perimeter_nodes(cfg)
    true_plume_ppm = cfg.true_flux_kg_h * gaussian_plume_unit_ppm(
        node_xy,
        cfg.true_source_xy,
        wind_dir_rad,
        wind_speed_ms,
        stability,
        cfg.sensor_height_m,
        cfg.source_height_m,
    )

    # Realistic Figaro TGS2611-E00 MOX diurnal temperature/RH baseline drift (+14 to +22 ppm)
    common_drift_ppm = (
        16.5
        + 4.8 * np.sin(2.0 * np.pi * (t_hours - 1.5) / 12.0)
        + 1.2 * np.cos(2.0 * np.pi * t_hours / 6.0)
    )  # range roughly +11 to +22 ppm
    per_node_offset = rng.normal(0.0, 0.35, size=(1, cfg.num_nodes))
    sensor_noise = rng.normal(0.0, cfg.noise_sigma_ppm, size=true_plume_ppm.shape)

    total_drift_ppm = AMBIENT_CH4_PPM + common_drift_ppm[:, None] + per_node_offset
    raw_readings_ppm = true_plume_ppm + total_drift_ppm + sensor_noise

    return {
        "t_hours": t_hours,
        "wind_deg": wind_deg,
        "wind_dir_rad": wind_dir_rad,
        "wind_speed_ms": wind_speed_ms,
        "stability": stability,
        "node_xy": node_xy,
        "true_plume_ppm": true_plume_ppm,
        "total_drift_ppm": total_drift_ppm,
        "raw_readings_ppm": raw_readings_ppm,
    }


def run_full_experiment(cfg: LandfillConfig | None = None) -> Tuple[Dict[str, float], Dict[str, object]]:
    if cfg is None:
        cfg = LandfillConfig()

    data = simulate_dataset(cfg)
    node_xy = data["node_xy"]
    raw = data["raw_readings_ppm"]
    true_plume = data["true_plume_ppm"]
    total_drift = data["total_drift_ppm"]

    # Raw signal minus only static ambient CH4 (no drift cancellation)
    raw_excess = raw - AMBIENT_CH4_PPM
    raw_drift_rmse = float(np.sqrt(np.mean((raw_excess - true_plume) ** 2)))

    # Upwind-Gated Differential Self-Referencing Drift Canceler
    comp_excess, est_baseline = upwind_differential_cancel(
        raw, node_xy, cfg.center_xy, data["wind_dir_rad"]
    )
    comp_drift_rmse = float(np.sqrt(np.mean((comp_excess - true_plume) ** 2)))
    drift_reduction_pct = 100.0 * (1.0 - comp_drift_rmse / raw_drift_rmse)

    # Inverse-plume solver WITH drift cancellation
    sol_comp = solve_inverse_plume(
        raw,
        node_xy,
        cfg.center_xy,
        data["wind_dir_rad"],
        data["wind_speed_ms"],
        data["stability"],
        apply_upwind_op=True,
        z_m=cfg.sensor_height_m,
        h_m=cfg.source_height_m,
    )

    # Baseline inverse-plume solver WITHOUT drift cancellation
    sol_raw = solve_inverse_plume(
        raw_excess,
        node_xy,
        cfg.center_xy,
        data["wind_dir_rad"],
        data["wind_speed_ms"],
        data["stability"],
        apply_upwind_op=False,
        z_m=cfg.sensor_height_m,
        h_m=cfg.source_height_m,
    )

    tx, ty = cfg.true_source_xy
    loc_err_comp_m = float(np.hypot(sol_comp["x_hat"] - tx, sol_comp["y_hat"] - ty))
    loc_err_raw_m = float(np.hypot(sol_raw["x_hat"] - tx, sol_raw["y_hat"] - ty))
    flux_err_comp_pct = float(100.0 * abs(sol_comp["q_hat"] - cfg.true_flux_kg_h) / cfg.true_flux_kg_h)
    flux_err_raw_pct = float(100.0 * abs(sol_raw["q_hat"] - cfg.true_flux_kg_h) / cfg.true_flux_kg_h)

    # Progressive convergence curve over time (cumulative windows from 2h to 12h)
    conv_hours = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
    conv_loc_errs = []
    conv_flux_errs = []
    for h_end in conv_hours:
        k = int(round(h_end * 60.0 / cfg.dt_minutes))
        sol_k = solve_inverse_plume(
            raw[:k],
            node_xy,
            cfg.center_xy,
            data["wind_dir_rad"][:k],
            data["wind_speed_ms"][:k],
            data["stability"][:k],
            apply_upwind_op=True,
            z_m=cfg.sensor_height_m,
            h_m=cfg.source_height_m,
        )
        conv_loc_errs.append(float(np.hypot(sol_k["x_hat"] - tx, sol_k["y_hat"] - ty)))
        conv_flux_errs.append(
            float(100.0 * abs(sol_k["q_hat"] - cfg.true_flux_kg_h) / cfg.true_flux_kg_h)
        )

    # Climate & economic impact
    annual_ch4_tonnes = (sol_comp["q_hat"] * HOURS_PER_YEAR) / 1000.0
    annual_co2e_tonnes = annual_ch4_tonnes * GWP20_CH4
    pilot_bom_usd = 235.0  # 6 nodes @ $33.80 + 1 wind mast @ $32.20
    cost_per_tco2e_usd = pilot_bom_usd / annual_co2e_tonnes

    metrics = {
        "true_source_x_m": tx,
        "true_source_y_m": ty,
        "true_flux_kg_h": cfg.true_flux_kg_h,
        "est_source_x_m": round(sol_comp["x_hat"], 2),
        "est_source_y_m": round(sol_comp["y_hat"], 2),
        "est_flux_kg_h": round(sol_comp["q_hat"], 2),
        "localization_error_m": round(loc_err_comp_m, 2),
        "flux_error_pct": round(flux_err_comp_pct, 2),
        "uncalibrated_localization_error_m": round(loc_err_raw_m, 2),
        "uncalibrated_flux_kg_h": round(sol_raw["q_hat"], 2),
        "uncalibrated_flux_error_pct": round(flux_err_raw_pct, 2),
        "raw_drift_rmse_ppm": round(raw_drift_rmse, 2),
        "compensated_drift_rmse_ppm": round(comp_drift_rmse, 2),
        "drift_reduction_pct": round(drift_reduction_pct, 2),
        "peak_plume_signal_ppm": round(float(np.max(true_plume)), 2),
        "max_drift_offset_ppm": round(float(np.max(total_drift - AMBIENT_CH4_PPM)), 2),
        "annual_ch4_tonnes": round(annual_ch4_tonnes, 1),
        "annual_co2e_tonnes_gwp20": round(annual_co2e_tonnes, 0),
        "pilot_6node_bom_usd": pilot_bom_usd,
        "per_node_bom_usd": 33.80,
        "cost_per_tco2e_usd": round(cost_per_tco2e_usd, 4),
        "convergence_hours": conv_hours,
        "convergence_loc_err_m": [round(v, 2) for v in conv_loc_errs],
        "convergence_flux_err_pct": [round(v, 2) for v in conv_flux_errs],
    }

    artifacts = {
        "data": data,
        "comp_excess": comp_excess,
        "est_baseline": est_baseline,
        "sol_comp": sol_comp,
        "sol_raw": sol_raw,
        "cfg": cfg,
    }
    return metrics, artifacts


def generate_figures(
    metrics: Dict[str, float], artifacts: Dict[str, object], out_dir: Path
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.8,
        }
    )

    cfg: LandfillConfig = artifacts["cfg"]  # type: ignore[assignment]
    data: Dict[str, np.ndarray] = artifacts["data"]  # type: ignore[assignment]
    sol_comp: Dict[str, object] = artifacts["sol_comp"]  # type: ignore[assignment]
    sol_raw: Dict[str, object] = artifacts["sol_raw"]  # type: ignore[assignment]
    node_xy = data["node_xy"]

    # --- Fig 1: 2D Inverse-Plume Localization Loss Surface ---
    fig, ax = plt.subplots(figsize=(6.2, 4.8), dpi=300)
    xs = sol_comp["xs_coarse"]
    ys = sol_comp["ys_coarse"]
    rmse = sol_comp["rmse_coarse"]
    cf = ax.contourf(xs, ys, rmse, levels=20, cmap="viridis_r")
    cbar = fig.colorbar(cf, ax=ax, pad=0.02)
    cbar.set_label("Inverse Plume Residual RMSE (ppm)", fontsize=8.5)

    circle = plt.Circle(cfg.center_xy, cfg.ring_radius_m, fill=False, ls="--", lw=1.1, color="#e2e8f0", label="Sensor Ring (R=115 m)")
    ax.add_patch(circle)
    ax.scatter(node_xy[:, 0], node_xy[:, 1], s=75, c="#f59e0b", edgecolors="#0f172a", lw=1.0, zorder=5, label="LoRaWAN Sensor Nodes (x6)")
    for idx, (nx, ny) in enumerate(node_xy):
        ax.annotate(f"N{idx+1}", (nx, ny), textcoords="offset points", xytext=(5, 5), fontsize=7.5, color="#ffffff", fontweight="bold")

    ax.scatter([cfg.true_source_xy[0]], [cfg.true_source_xy[1]], s=130, marker="*", c="#ef4444", edgecolors="white", lw=0.8, zorder=7, label=f"True Cap Fissure ({cfg.true_source_xy[0]:.0f}, {cfg.true_source_xy[1]:.0f}) m")
    ax.scatter([sol_comp["x_hat"]], [sol_comp["y_hat"]], s=95, marker="P", c="#22c55e", edgecolors="#0f172a", lw=0.9, zorder=8, label=f"PlumeMesh Estimate ({sol_comp['x_hat']:.1f}, {sol_comp['y_hat']:.1f}) m | err={metrics['localization_error_m']} m")
    ax.scatter([sol_raw["x_hat"]], [sol_raw["y_hat"]], s=75, marker="X", c="#94a3b8", edgecolors="#0f172a", lw=0.8, zorder=6, label=f"Uncalibrated Baseline Est. (err={metrics['uncalibrated_localization_error_m']} m)")

    ax.set_xlim(0, 250)
    ax.set_ylim(0, 250)
    ax.set_aspect("equal")
    ax.set_xlabel("East Coordinate (m)")
    ax.set_ylabel("North Coordinate (m)")
    ax.set_title("2D Inverse-Plume Localization Across Municipal Landfill Cell", fontsize=10.5, fontweight="bold", color="#0f172a")
    ax.legend(loc="lower left", fontsize=7.2, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_localization_map.png", dpi=300)
    plt.close(fig)

    # --- Fig 2: Upwind Differential Drift Cancellation on Downwind Node ---
    t_h = data["t_hours"]
    # Pick node with highest total plume exposure for clear illustration
    plume_sum = np.sum(data["true_plume_ppm"], axis=0)
    hot_node = int(np.argmax(plume_sum))

    fig, ax = plt.subplots(figsize=(6.2, 4.2), dpi=300)
    ax.plot(t_h, data["raw_readings_ppm"][:, hot_node] - AMBIENT_CH4_PPM, color="#ef4444", lw=1.6, alpha=0.85, label=f"Raw MOX Excess (Drift + Plume, RMSE={metrics['raw_drift_rmse_ppm']} ppm)")
    ax.plot(t_h, artifacts["comp_excess"][:, hot_node], color="#0284c7", lw=1.8, label=f"Upwind-Compensated Signal (RMSE={metrics['compensated_drift_rmse_ppm']} ppm)")
    ax.plot(t_h, data["true_plume_ppm"][:, hot_node], color="#16a34a", lw=1.8, ls="--", label="True Gaussian Plume Excess (ppm)")

    ax.set_xlabel("Elapsed Monitoring Time (hours)")
    ax.set_ylabel("CH4 Excess Above Ambient (ppm)")
    ax.set_title(f"Upwind-Gated Drift Cancellation (Node N{hot_node+1}, -{metrics['drift_reduction_pct']:.1f}% Baseline Error)", fontsize=10.2, fontweight="bold", color="#0f172a")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=7.6, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_drift_cancellation.png", dpi=300)
    plt.close(fig)

    # --- Fig 3: Multi-Angle Wind Convergence ---
    fig, ax1 = plt.subplots(figsize=(6.0, 3.8), dpi=300)
    hrs = metrics["convergence_hours"]
    loc_e = metrics["convergence_loc_err_m"]
    flux_e = metrics["convergence_flux_err_pct"]

    l1 = ax1.plot(hrs, loc_e, marker="o", color="#0f766e", lw=2.0, label="Localization Error (m)")
    ax1.set_xlabel("Cumulative Observation Window (hours)")
    ax1.set_ylabel("Localization Error (m)", color="#0f766e", fontweight="bold")
    ax1.tick_params(axis="y", labelcolor="#0f766e")
    ax1.grid(True, ls=":", alpha=0.5)

    ax2 = ax1.twinx()
    l2 = ax2.plot(hrs, flux_e, marker="s", color="#ea580c", lw=2.0, ls="--", label="Flux Rate Error (%)")
    ax2.set_ylabel("Emission Flux Error (%)", color="#ea580c", fontweight="bold")
    ax2.tick_params(axis="y", labelcolor="#ea580c")

    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper right", fontsize=8.0)
    ax1.set_title("Localization & Flux Convergence Under Rotating Wind Field", fontsize=10.2, fontweight="bold", color="#0f172a")
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_convergence.png", dpi=300)
    plt.close(fig)

    # --- Fig 4: Hardware Capex vs Detection Comparison ---
    fig, ax = plt.subplots(figsize=(6.0, 3.8), dpi=300)
    methods = ["PlumeMesh-Open\n(6-Node Solar Array)", "Single Reference\nCavity Analyzer", "Commercial OGI\nInfrared Camera"]
    costs_usd = [metrics["pilot_6node_bom_usd"], 35000.0, 95000.0]
    colors = ["#16a34a", "#64748b", "#475569"]
    bars = ax.bar(methods, costs_usd, color=colors, width=0.52, edgecolor="#0f172a", lw=0.8)
    ax.set_yscale("log")
    ax.set_ylabel("Hardware Capital Cost (USD, log scale)")
    ax.set_title("Capital Cost Comparison: Open Telemetry vs Conventional Surveys", fontsize=10.0, fontweight="bold", color="#0f172a")
    ax.set_ylim(100, 250000)
    ax.grid(True, axis="y", ls=":", alpha=0.5)
    for bar, val in zip(bars, costs_usd):
        ax.text(bar.get_x() + bar.get_width() / 2.0, val * 1.18, f"USD {val:,.0f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0f172a")
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_climate_roi.png", dpi=300)
    plt.close(fig)


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    metrics, artifacts = run_full_experiment()
    generate_figures(metrics, artifacts, base_dir / "figures")
    metrics_path = base_dir / "plumemesh_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("PlumeMesh-Open simulation complete.")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
