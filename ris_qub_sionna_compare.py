#!/usr/bin/env python3
"""Compare a QUB-style RIS model against Sionna-inspired RIS models.

The comparison keeps the experiment geometry from ``ris_python_1.py`` and
evaluates several model combinations on the same Tx/Rx sweep:

1. QUB/Tang propagation kernel + the current reflectarray phase law
2. Sionna CIR kernel + the same reflectarray phase law
3. Sionna CIR kernel + Sionna phase-gradient reflector phase law
4. Sionna CIR kernel + Sionna focusing-lens phase law

This lets you separate:
- propagation-kernel differences
- steering-law differences
- finite-distance focusing differences

Implementation note:
- The Sionna comparison uses the RIS reradiation kernel from the EM primer's
  CIR model, but it keeps the same Tx/Rx cosine-pattern approximation used in
  the QUB script so the comparison does not simultaneously change the antenna
  model.

References used for the Sionna-inspired model:
- EM primer Eq. (43)-(47):
  https://jhoydis.github.io/sionna-0.19.2-doc/em_primer.html
- RT API docs for ``phase_gradient_reflector()`` and ``focusing_lens()``:
  https://jhoydis.github.io/sionna-0.19.2-doc/api/rt.html
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    HAVE_MATPLOTLIB = True
except ImportError:
    HAVE_MATPLOTLIB = False


def sind(x_deg):
    return np.sin(np.deg2rad(x_deg))


def cosd(x_deg):
    return np.cos(np.deg2rad(x_deg))


def clamp01(x):
    return np.clip(x, 0.0, 1.0)


def quantize_phase(phi_cont, bits=None):
    """Quantize phase uniformly over [0, 2*pi)."""
    if bits is None:
        return phi_cont

    phi_mod = np.mod(phi_cont, 2.0 * np.pi)
    if bits < 1:
        raise ValueError("bits must be >= 1 or None")

    levels = 2 ** bits
    step = 2.0 * np.pi / levels
    return np.floor(phi_mod / step) * step


def quantize_phase_nearest(phi_cont, bits=None):
    """Quantize phase to the nearest uniform state over [0, 2*pi)."""
    if bits is None:
        return phi_cont

    phi_mod = np.mod(phi_cont, 2.0 * np.pi)
    if bits < 1:
        raise ValueError("bits must be >= 1 or None")

    levels = 2 ** bits
    step = 2.0 * np.pi / levels
    q = np.floor((phi_mod + 0.5 * step) / step) % levels
    return q * step


@dataclass
class ExperimentConfig:
    frequency_hz: float = 28e9
    num_rows: int = 20
    num_cols: int = 20
    cell_spacing_m: float = 4.9e-3
    qub_phase_bits: int | None = 1
    sionna_phase_bits: int | None = 10
    tx_angle_deg: float = -30.0
    tx_distance_m: float = 0.4
    rx_distance_m: float = 2.0
    rx_sweep_start_deg: float = -90.0
    rx_sweep_stop_deg: float = 90.0
    rx_sweep_step_deg: float = 2.0
    steering_angles_deg: tuple[float, ...] = (0.0, 15.0, 45.0, 60.0)
    tx_gain_dbi: float = 15.0
    rx_gain_dbi: float = 22.0
    pt_dbm: float = 28.0
    rho: float = 0.84
    sionna_lossless: bool = False


@dataclass
class ExperimentGeometry:
    wavelength_m: float
    k0: float
    ris_center: np.ndarray
    cell_positions: np.ndarray
    y_vec: np.ndarray
    z_vec: np.ndarray
    tx_position: np.ndarray
    rx_sweep_deg: np.ndarray
    tx_to_cell_distance: np.ndarray
    tx_pattern_cos: np.ndarray
    tx_normal_cos: np.ndarray
    gt_linear: float
    gr_linear: float
    pt_w: float


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--qub-phase-bits",
        default="1",
        help="QUB phase-map quantization: integer bits or 'continuous'. Default: 1",
    )
    parser.add_argument(
        "--sionna-phase-bits",
        default="10",
        help="Sionna phase-map quantization: integer bits or 'continuous'. Default: 10",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory for plots and CSV exports. Default: outputs",
    )
    parser.add_argument(
        "--sionna-lossless",
        action="store_true",
        help="Force the Sionna-inspired models to use |Gamma|=1 instead of rho.",
    )
    parser.add_argument(
        "--cell-spacing-mode",
        choices=("qub", "sionna"),
        default="qub",
        help="Use the legacy cell spacing or enforce Sionna's lambda/2 spacing.",
    )
    return parser.parse_args()


def build_config(args) -> ExperimentConfig:
    qub_phase_bits = None if str(args.qub_phase_bits).lower() == "continuous" else int(args.qub_phase_bits)
    sionna_phase_bits = None if str(args.sionna_phase_bits).lower() == "continuous" else int(args.sionna_phase_bits)
    cfg = ExperimentConfig(
        qub_phase_bits=qub_phase_bits,
        sionna_phase_bits=sionna_phase_bits,
        sionna_lossless=args.sionna_lossless,
    )

    if args.cell_spacing_mode == "sionna":
        cfg.cell_spacing_m = 299792458.0 / cfg.frequency_hz / 2.0

    return cfg


def build_geometry(cfg: ExperimentConfig) -> ExperimentGeometry:
    c = 299792458.0
    wavelength_m = c / cfg.frequency_hz
    k0 = 2.0 * np.pi / wavelength_m

    ris_center = np.array([0.0, 0.0, 0.0], dtype=float)
    y_vec = (np.arange(-(cfg.num_cols - 1) / 2, (cfg.num_cols - 1) / 2 + 1) * cfg.cell_spacing_m)
    z_vec = (np.arange(-(cfg.num_rows - 1) / 2, (cfg.num_rows - 1) / 2 + 1) * cfg.cell_spacing_m)
    yy, zz = np.meshgrid(y_vec, z_vec, indexing="xy")

    x_nm = np.zeros(yy.size, dtype=float)
    y_nm = yy.reshape(-1, order="F")
    z_nm = zz.reshape(-1, order="F")
    cell_positions = np.column_stack([x_nm, y_nm, z_nm])

    tx_position = np.array(
        [
            cfg.tx_distance_m * cosd(cfg.tx_angle_deg),
            cfg.tx_distance_m * sind(cfg.tx_angle_deg),
            0.0,
        ],
        dtype=float,
    )
    tx_to_center_distance = np.linalg.norm(tx_position - ris_center)
    tx_to_cell = tx_position - cell_positions
    tx_to_cell_distance = np.linalg.norm(tx_to_cell, axis=1)

    d_nm = np.linalg.norm(cell_positions[:, 1:] - ris_center[1:], axis=1)
    tx_pattern_cos = clamp01(
        (tx_to_center_distance**2 + tx_to_cell_distance**2 - d_nm**2)
        / (2.0 * tx_to_center_distance * tx_to_cell_distance)
    )
    tx_normal_cos = clamp01(np.abs(tx_to_cell[:, 0]) / tx_to_cell_distance)

    gt_linear = 10.0 ** (cfg.tx_gain_dbi / 10.0)
    gr_linear = 10.0 ** (cfg.rx_gain_dbi / 10.0)
    pt_w = 10.0 ** ((cfg.pt_dbm - 30.0) / 10.0)
    rx_sweep_deg = np.arange(cfg.rx_sweep_start_deg, cfg.rx_sweep_stop_deg + 1e-9, cfg.rx_sweep_step_deg)

    return ExperimentGeometry(
        wavelength_m=wavelength_m,
        k0=k0,
        ris_center=ris_center,
        cell_positions=cell_positions,
        y_vec=y_vec,
        z_vec=z_vec,
        tx_position=tx_position,
        rx_sweep_deg=rx_sweep_deg,
        tx_to_cell_distance=tx_to_cell_distance,
        tx_pattern_cos=tx_pattern_cos,
        tx_normal_cos=tx_normal_cos,
        gt_linear=gt_linear,
        gr_linear=gr_linear,
        pt_w=pt_w,
    )


def rx_position(radius_m, angle_deg):
    return np.array([radius_m * cosd(angle_deg), radius_m * sind(angle_deg), 0.0], dtype=float)


def phase_qub_reflectarray(geom: ExperimentGeometry, theta0_deg, phase_bits):
    k_hat = np.array([cosd(theta0_deg), sind(theta0_deg), 0.0], dtype=float)
    phi = geom.k0 * (geom.tx_to_cell_distance - geom.cell_positions @ k_hat)
    return quantize_phase(phi, phase_bits)


def phase_sionna_phase_gradient(
    geom: ExperimentGeometry,
    source_position,
    target_position,
    phase_bits,
):
    normal = np.array([1.0, 0.0, 0.0], dtype=float)
    projector = np.eye(3) - np.outer(normal, normal)
    k_i = (geom.ris_center - source_position) / np.linalg.norm(geom.ris_center - source_position)
    k_r = (target_position - geom.ris_center) / np.linalg.norm(target_position - geom.ris_center)
    grad = geom.k0 * projector @ (k_i - k_r)
    phi = (geom.cell_positions - geom.cell_positions[0]) @ grad
    return quantize_phase(phi, phase_bits)


def phase_sionna_focusing_lens(
    geom: ExperimentGeometry,
    source_position,
    target_position,
    phase_bits,
):
    # The RT API text states that the profile undoes the source->cell->target
    # distance phase. The physically consistent phase law depends on both
    # source->cell and cell->target distances.
    source_range = np.linalg.norm(source_position - geom.cell_positions, axis=1)
    target_range = np.linalg.norm(target_position - geom.cell_positions, axis=1)
    phi = geom.k0 * (source_range + target_range)
    phi = phi - phi[0]
    return quantize_phase(phi, phase_bits)


def phase_target_focus(
    geom: ExperimentGeometry,
    source_position,
    target_position,
    phase_bits,
    nearest_quantization=True,
):
    """Target-point focusing law with optional quantization.

    For 1-bit operation, nearest quantization gives the optimal binary phase
    state per cell for coherent addition at the chosen target point.
    """
    source_range = np.linalg.norm(source_position - geom.cell_positions, axis=1)
    target_range = np.linalg.norm(target_position - geom.cell_positions, axis=1)
    phi = geom.k0 * (source_range + target_range)
    phi = phi - phi[0]
    if nearest_quantization:
        return quantize_phase_nearest(phi, phase_bits)
    return quantize_phase(phi, phase_bits)


def rx_side_geometry(cfg: ExperimentConfig, geom: ExperimentGeometry, theta_r_deg):
    rx = rx_position(cfg.rx_distance_m, theta_r_deg)
    rx_to_center_distance = np.linalg.norm(rx - geom.ris_center)
    rx_to_cell = rx - geom.cell_positions
    rx_to_cell_distance = np.linalg.norm(rx_to_cell, axis=1)
    d_nm = np.linalg.norm(geom.cell_positions[:, 1:] - geom.ris_center[1:], axis=1)

    rx_pattern_cos = clamp01(
        (rx_to_center_distance**2 + rx_to_cell_distance**2 - d_nm**2)
        / (2.0 * rx_to_center_distance * rx_to_cell_distance)
    )
    rx_normal_cos = clamp01(np.abs(rx_to_cell[:, 0]) / rx_to_cell_distance)

    return rx, rx_to_cell_distance, rx_pattern_cos, rx_normal_cos


def run_qub_model(cfg: ExperimentConfig, geom: ExperimentGeometry, phase_values):
    alpha_t = (geom.gt_linear / 2.0) - 1.0
    alpha_r = (geom.gr_linear / 2.0) - 1.0
    gamma = cfg.rho * np.exp(1j * phase_values)
    gamma_off = cfg.rho * np.ones_like(gamma)

    pr_on = np.zeros_like(geom.rx_sweep_deg, dtype=float)
    pr_off = np.zeros_like(geom.rx_sweep_deg, dtype=float)

    tx_amp = geom.tx_pattern_cos ** (alpha_t / 2.0)

    for idx, theta_r in enumerate(geom.rx_sweep_deg):
        _, rx_dist, rx_pattern_cos, rx_normal_cos = rx_side_geometry(cfg, geom, theta_r)
        rx_amp = rx_pattern_cos ** (alpha_r / 2.0)
        tang_weight = tx_amp * rx_amp * np.sqrt(geom.tx_normal_cos * rx_normal_cos)

        phase_term = np.exp(-1j * geom.k0 * (geom.tx_to_cell_distance + rx_dist))
        denom = geom.tx_to_cell_distance * rx_dist
        field_on = np.sum(tang_weight * gamma * phase_term / denom)
        field_off = np.sum(tang_weight * gamma_off * phase_term / denom)

        prefactor = (
            geom.pt_w
            * geom.gt_linear
            * geom.gr_linear
            * (cfg.cell_spacing_m**4)
            / (16.0 * np.pi**2)
        )
        pr_on[idx] = prefactor * np.abs(field_on) ** 2
        pr_off[idx] = prefactor * np.abs(field_off) ** 2

    return pr_on, pr_off


def run_sionna_cir_model(cfg: ExperimentConfig, geom: ExperimentGeometry, phase_values):
    alpha_t = (geom.gt_linear / 2.0) - 1.0
    alpha_r = (geom.gr_linear / 2.0) - 1.0
    gamma_mag = 1.0 if cfg.sionna_lossless else cfg.rho
    gamma = gamma_mag * np.exp(1j * phase_values)
    gamma_off = gamma_mag * np.ones_like(gamma)

    pr_on = np.zeros_like(geom.rx_sweep_deg, dtype=float)
    pr_off = np.zeros_like(geom.rx_sweep_deg, dtype=float)

    tx_amp = geom.tx_pattern_cos ** (alpha_t / 2.0)
    tx_obliquity = 1.0 + geom.tx_normal_cos

    for idx, theta_r in enumerate(geom.rx_sweep_deg):
        _, rx_dist, rx_pattern_cos, rx_normal_cos = rx_side_geometry(cfg, geom, theta_r)
        rx_amp = rx_pattern_cos ** (alpha_r / 2.0)
        rx_obliquity = 1.0 + rx_normal_cos

        phase_term = np.exp(-1j * geom.k0 * (geom.tx_to_cell_distance + rx_dist))
        denom = geom.tx_to_cell_distance * rx_dist
        field_sum_on = np.sum(
            tx_amp * rx_amp * tx_obliquity * rx_obliquity * gamma * phase_term / denom
        )
        field_sum_off = np.sum(
            tx_amp * rx_amp * tx_obliquity * rx_obliquity * gamma_off * phase_term / denom
        )

        transfer_scale = 3.0 * geom.wavelength_m / (16.0 * np.pi)
        transfer_on = transfer_scale * field_sum_on
        transfer_off = transfer_scale * field_sum_off

        prefactor = geom.pt_w * geom.gt_linear * geom.gr_linear * (geom.wavelength_m / (4.0 * np.pi)) ** 2
        pr_on[idx] = prefactor * np.abs(transfer_on) ** 2
        pr_off[idx] = prefactor * np.abs(transfer_off) ** 2

    return pr_on, pr_off


def to_dbm(power_w):
    return 10.0 * np.log10(np.maximum(power_w, np.finfo(float).tiny)) + 30.0


def normalize_db(power_w):
    dbm = to_dbm(power_w)
    return dbm - np.max(dbm)


def compute_rmse_db(reference_norm_db, candidate_norm_db):
    return float(np.sqrt(np.mean((reference_norm_db - candidate_norm_db) ** 2)))


def export_patterns_csv(path, sweep_deg, results, off_results):
    with path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(
            [
                "model_id",
                "steering_angle_deg",
                "rx_angle_deg",
                "power_w",
                "power_dbm",
                "normalized_db",
            ]
        )
        for model_id, per_steer in results.items():
            for steering_deg, power_w in per_steer.items():
                norm_db = normalize_db(power_w)
                for angle_deg, p_w, p_dbm, p_norm in zip(sweep_deg, power_w, to_dbm(power_w), norm_db):
                    writer.writerow([model_id, steering_deg, angle_deg, p_w, p_dbm, p_norm])
        for model_id, power_w in off_results.items():
            norm_db = normalize_db(power_w)
            for angle_deg, p_w, p_dbm, p_norm in zip(sweep_deg, power_w, to_dbm(power_w), norm_db):
                writer.writerow([model_id, float("nan"), angle_deg, p_w, p_dbm, p_norm])


def export_summary_csv(path, sweep_deg, results, off_results):
    with path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(
            [
                "model_id",
                "steering_angle_deg",
                "peak_angle_deg",
                "peak_power_dbm",
                "peak_gain_vs_matching_off_db",
                "rmse_vs_qub_full_db",
            ]
        )
        reference_id = "qub_full"
        for model_id, per_steer in results.items():
            for steering_deg, power_w in per_steer.items():
                peak_idx = int(np.argmax(power_w))
                peak_angle = float(sweep_deg[peak_idx])
                peak_power_dbm = float(to_dbm(power_w)[peak_idx])
                off_dbm = to_dbm(off_results["qub_off"] if model_id == "qub_full" else off_results["sionna_off"])
                gain_vs_off = peak_power_dbm - float(off_dbm[peak_idx])
                rmse = compute_rmse_db(
                    normalize_db(results[reference_id][steering_deg]),
                    normalize_db(power_w),
                )
                writer.writerow([model_id, steering_deg, peak_angle, peak_power_dbm, gain_vs_off, rmse])


def plot_patterns(output_dir, cfg, geom, results, off_results):
    if not HAVE_MATPLOTLIB:
        return

    fig, axes = plt.subplots(2, 2, figsize=(16, 10), sharex=True, sharey=True)
    axes = axes.flatten()

    styles = {
        "qub_full": dict(color="#1f77b4", linewidth=2.6, label="QUB kernel + QUB phase"),
        "sionna_qub_phase": dict(color="#d62728", linewidth=2.2, label="Sionna CIR + QUB phase"),
        "sionna_phase_gradient": dict(color="#2ca02c", linewidth=2.2, label="Sionna CIR + phase-gradient"),
        "sionna_focusing_lens": dict(color="#9467bd", linewidth=2.2, label="Sionna CIR + focusing-lens"),
    }

    for ax, steering_deg in zip(axes, cfg.steering_angles_deg):
        for model_id, style in styles.items():
            ax.plot(
                geom.rx_sweep_deg,
                normalize_db(results[model_id][steering_deg]),
                **style,
            )

        ax.plot(
            geom.rx_sweep_deg,
            normalize_db(off_results["qub_off"]),
            color="#666666",
            linestyle="--",
            linewidth=1.8,
            label="QUB off",
        )
        ax.plot(
            geom.rx_sweep_deg,
            normalize_db(off_results["sionna_off"]),
            color="#000000",
            linestyle=":",
            linewidth=1.8,
            label="Sionna off",
        )

        ax.axvline(steering_deg, color="#999999", linestyle=":", linewidth=1.2)
        ax.grid(True, alpha=0.35)
        ax.set_title(f"Steer to {int(steering_deg)} deg")
        ax.set_xlim([-90, 90])
        ax.set_ylim([-45, 2])
        ax.set_xlabel("Rx azimuth angle (deg)")
        ax.set_ylabel("Normalized received power (dB)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("RIS Sweep Comparison", y=0.985, fontsize=16)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncols=2,
        frameon=False,
        fontsize=10,
        columnspacing=1.6,
        handlelength=2.8,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.84])
    fig.savefig(output_dir / "ris_pattern_comparison.png", dpi=180)
    plt.close(fig)


def plot_summary(output_dir, cfg, geom, results):
    if not HAVE_MATPLOTLIB:
        return

    model_ids = [
        "qub_full",
        "sionna_qub_phase",
        "sionna_phase_gradient",
        "sionna_focusing_lens",
    ]
    labels = {
        "qub_full": "QUB",
        "sionna_qub_phase": "Sionna+QUB phase",
        "sionna_phase_gradient": "Sionna+phase-grad",
        "sionna_focusing_lens": "Sionna+lens",
    }
    colors = {
        "qub_full": "#1f77b4",
        "sionna_qub_phase": "#d62728",
        "sionna_phase_gradient": "#2ca02c",
        "sionna_focusing_lens": "#9467bd",
    }

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    for model_id in model_ids:
        peak_powers = []
        rmses = []
        for steering_deg in cfg.steering_angles_deg:
            power_w = results[model_id][steering_deg]
            ref_w = results["qub_full"][steering_deg]
            peak_powers.append(float(np.max(to_dbm(power_w))))
            rmses.append(compute_rmse_db(normalize_db(ref_w), normalize_db(power_w)))

        measured_peaks = [float(geom.rx_sweep_deg[np.argmax(results[model_id][s])]) for s in cfg.steering_angles_deg]
        axes[0].plot(cfg.steering_angles_deg, measured_peaks, marker="o", linewidth=2.0, color=colors[model_id], label=labels[model_id])
        axes[1].plot(cfg.steering_angles_deg, peak_powers, marker="o", linewidth=2.0, color=colors[model_id], label=labels[model_id])
        axes[2].plot(cfg.steering_angles_deg, rmses, marker="o", linewidth=2.0, color=colors[model_id], label=labels[model_id])

    axes[0].plot(cfg.steering_angles_deg, cfg.steering_angles_deg, "k--", linewidth=1.5, label="Ideal")
    axes[0].set_title("Peak angle")
    axes[0].set_xlabel("Commanded steering angle (deg)")
    axes[0].set_ylabel("Measured peak angle (deg)")
    axes[0].grid(True, alpha=0.35)

    axes[1].set_title("Peak received power")
    axes[1].set_xlabel("Commanded steering angle (deg)")
    axes[1].set_ylabel("Peak power (dBm)")
    axes[1].grid(True, alpha=0.35)

    axes[2].set_title("Pattern RMSE vs QUB")
    axes[2].set_xlabel("Commanded steering angle (deg)")
    axes[2].set_ylabel("RMSE on normalized pattern (dB)")
    axes[2].grid(True, alpha=0.35)

    handles, labels_out = axes[0].get_legend_handles_labels()
    fig.suptitle("RIS Summary Metrics", y=0.985, fontsize=16)
    fig.legend(
        handles,
        labels_out,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncols=3,
        frameon=False,
        fontsize=10,
        columnspacing=1.6,
        handlelength=2.8,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.84])
    fig.savefig(output_dir / "ris_summary_metrics.png", dpi=180)
    plt.close(fig)


def plot_phase_maps(output_dir, cfg, geom, phase_maps, steering_deg):
    if not HAVE_MATPLOTLIB:
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    titles = [
        "QUB reflectarray phase",
        "Sionna phase-gradient phase",
        "Sionna focusing-lens phase",
    ]

    for ax, title, phase_values in zip(axes, titles, phase_maps):
        image = np.mod(phase_values, 2.0 * np.pi).reshape((cfg.num_rows, cfg.num_cols), order="F")
        im = ax.imshow(
            image,
            extent=[geom.y_vec[0] * 1e3, geom.y_vec[-1] * 1e3, geom.z_vec[0] * 1e3, geom.z_vec[-1] * 1e3],
            origin="lower",
            aspect="equal",
            cmap="hsv",
            vmin=0.0,
            vmax=2.0 * np.pi,
        )
        ax.set_title(title)
        ax.set_xlabel("y (mm)")
        ax.set_ylabel("z (mm)")
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_ticks([0.0, np.pi, 2.0 * np.pi])
        cbar.set_ticklabels(["0", "pi", "2pi"])

    fig.suptitle(f"Phase Maps for Steering Target {int(steering_deg)} deg", y=0.98, fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    fig.savefig(output_dir / "ris_phase_maps.png", dpi=180)
    plt.close(fig)


def main():
    args = parse_args()
    cfg = build_config(args)
    geom = build_geometry(cfg)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "qub_full": {},
        "sionna_qub_phase": {},
        "sionna_phase_gradient": {},
        "sionna_focusing_lens": {},
    }
    off_results = {}
    phase_maps_for_plot = None

    for steering_deg in cfg.steering_angles_deg:
        target = rx_position(cfg.rx_distance_m, steering_deg)

        phase_qub = phase_qub_reflectarray(geom, steering_deg, cfg.qub_phase_bits)
        phase_pg = phase_sionna_phase_gradient(geom, geom.tx_position, target, cfg.sionna_phase_bits)
        phase_lens = phase_sionna_focusing_lens(geom, geom.tx_position, target, cfg.sionna_phase_bits)

        qub_on, qub_off = run_qub_model(cfg, geom, phase_qub)
        sionna_qub_on, sionna_off = run_sionna_cir_model(cfg, geom, phase_qub)
        sionna_pg_on, _ = run_sionna_cir_model(cfg, geom, phase_pg)
        sionna_lens_on, _ = run_sionna_cir_model(cfg, geom, phase_lens)

        results["qub_full"][steering_deg] = qub_on
        results["sionna_qub_phase"][steering_deg] = sionna_qub_on
        results["sionna_phase_gradient"][steering_deg] = sionna_pg_on
        results["sionna_focusing_lens"][steering_deg] = sionna_lens_on

        off_results["qub_off"] = qub_off
        off_results["sionna_off"] = sionna_off

        if phase_maps_for_plot is None or steering_deg == 45.0:
            phase_maps_for_plot = (steering_deg, [phase_qub, phase_pg, phase_lens])

    export_patterns_csv(output_dir / "ris_patterns.csv", geom.rx_sweep_deg, results, off_results)
    export_summary_csv(output_dir / "ris_summary.csv", geom.rx_sweep_deg, results, off_results)
    plot_patterns(output_dir, cfg, geom, results, off_results)
    plot_summary(output_dir, cfg, geom, results)
    if phase_maps_for_plot is not None:
        plot_phase_maps(output_dir, cfg, geom, phase_maps_for_plot[1], phase_maps_for_plot[0])

    print(f"Saved plots and CSV files to: {output_dir.resolve()}")
    print(
        f"QUB phase bits: {'continuous' if cfg.qub_phase_bits is None else cfg.qub_phase_bits} | "
        f"Sionna phase bits: {'continuous' if cfg.sionna_phase_bits is None else cfg.sionna_phase_bits}"
    )
    if not HAVE_MATPLOTLIB:
        print("Matplotlib not installed: skipped PNG generation and exported CSV data only.")
    print()
    for model_id, per_steer in results.items():
        print(model_id)
        for steering_deg in cfg.steering_angles_deg:
            power_w = per_steer[steering_deg]
            peak_idx = int(np.argmax(power_w))
            peak_angle = geom.rx_sweep_deg[peak_idx]
            peak_dbm = np.max(to_dbm(power_w))
            rmse = compute_rmse_db(normalize_db(results["qub_full"][steering_deg]), normalize_db(power_w))
            print(
                f"  steer {steering_deg:>5.1f} deg -> peak at {peak_angle:>5.1f} deg, "
                f"peak {peak_dbm:>8.2f} dBm, rmse-vs-qub {rmse:>6.2f} dB"
            )
        print()


if __name__ == "__main__":
    main()
