#!/usr/bin/env python3
"""Focus-tracking test for QUB 1-bit vs Sionna continuous RIS control.

For every target angle from -90 deg to +90 deg in 2 deg steps, this script:
- builds an optimal 1-bit target-focus map for the QUB RIS
- builds a continuous focusing-lens map for the Sionna RIS
- evaluates the received pattern over the full measurement sweep

Outputs:
- heatmaps of target angle vs measurement angle
- peak-angle / pointing-error / on-target-power summary plots
- CSV exports for post-processing
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

import ris_qub_sionna_compare as compare


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default="outputs_focus_tracking",
        help="Directory for plots and CSV files.",
    )
    parser.add_argument(
        "--cell-spacing-mode",
        choices=("qub", "sionna"),
        default="qub",
        help="Use the legacy spacing or enforce lambda/2 spacing.",
    )
    return parser.parse_args()


def export_patterns_csv(path, measurement_angles_deg, qub_patterns, sionna_patterns):
    with path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(
            [
                "model_id",
                "target_angle_deg",
                "measurement_angle_deg",
                "power_w",
                "power_dbm",
                "normalized_db",
            ]
        )
        for model_id, patterns in (
            ("qub_1bit_optimal", qub_patterns),
            ("sionna_continuous_focus", sionna_patterns),
        ):
            for target_angle, power_w in patterns.items():
                power_dbm = compare.to_dbm(power_w)
                norm_db = compare.normalize_db(power_w)
                for meas_angle, p_w, p_dbm, p_norm in zip(measurement_angles_deg, power_w, power_dbm, norm_db):
                    writer.writerow([model_id, target_angle, meas_angle, p_w, p_dbm, p_norm])


def export_summary_csv(path, measurement_angles_deg, qub_patterns, sionna_patterns):
    with path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(
            [
                "target_angle_deg",
                "qub_peak_angle_deg",
                "sionna_peak_angle_deg",
                "qub_pointing_error_deg",
                "sionna_pointing_error_deg",
                "qub_on_target_power_dbm",
                "sionna_on_target_power_dbm",
                "qub_peak_power_dbm",
                "sionna_peak_power_dbm",
                "pattern_rmse_db",
            ]
        )

        for target_angle in measurement_angles_deg:
            qub_power = qub_patterns[target_angle]
            sionna_power = sionna_patterns[target_angle]
            target_idx = int(np.argmin(np.abs(measurement_angles_deg - target_angle)))
            qub_peak_idx = int(np.argmax(qub_power))
            sionna_peak_idx = int(np.argmax(sionna_power))
            writer.writerow(
                [
                    target_angle,
                    float(measurement_angles_deg[qub_peak_idx]),
                    float(measurement_angles_deg[sionna_peak_idx]),
                    float(abs(measurement_angles_deg[qub_peak_idx] - target_angle)),
                    float(abs(measurement_angles_deg[sionna_peak_idx] - target_angle)),
                    float(compare.to_dbm(qub_power)[target_idx]),
                    float(compare.to_dbm(sionna_power)[target_idx]),
                    float(compare.to_dbm(qub_power)[qub_peak_idx]),
                    float(compare.to_dbm(sionna_power)[sionna_peak_idx]),
                    compare.compute_rmse_db(compare.normalize_db(qub_power), compare.normalize_db(sionna_power)),
                ]
            )


def pattern_matrix(measurement_angles_deg, patterns):
    rows = [compare.normalize_db(patterns[target_angle]) for target_angle in measurement_angles_deg]
    return np.vstack(rows)


def plot_heatmaps(output_dir, measurement_angles_deg, qub_patterns, sionna_patterns):
    if not compare.HAVE_MATPLOTLIB:
        return

    qub_matrix = pattern_matrix(measurement_angles_deg, qub_patterns)
    sionna_matrix = pattern_matrix(measurement_angles_deg, sionna_patterns)

    fig, axes = compare.plt.subplots(1, 2, figsize=(15.5, 6.8), sharex=True, sharey=True)
    extent = [
        measurement_angles_deg[0],
        measurement_angles_deg[-1],
        measurement_angles_deg[0],
        measurement_angles_deg[-1],
    ]

    for ax, data, title in (
        (axes[0], qub_matrix, "QUB 1-bit Optimal Focus"),
        (axes[1], sionna_matrix, "Sionna Continuous Focus"),
    ):
        im = ax.imshow(
            data,
            origin="lower",
            aspect="auto",
            extent=extent,
            cmap="viridis",
            vmin=-40,
            vmax=0,
        )
        ax.plot(measurement_angles_deg, measurement_angles_deg, "w--", linewidth=1.1)
        ax.set_title(title)
        ax.set_xlabel("Measurement angle (deg)")
        ax.set_ylabel("Target angle (deg)")
        cbar = compare.plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Normalized power (dB)")

    fig.suptitle("RIS Focus Tracking Across Full Angular Sweep", y=0.98, fontsize=16)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(output_dir / "focus_tracking_heatmaps.png", dpi=180)
    compare.plt.close(fig)


def plot_metrics(output_dir, measurement_angles_deg, qub_patterns, sionna_patterns):
    if not compare.HAVE_MATPLOTLIB:
        return

    qub_peak_angles = []
    sionna_peak_angles = []
    qub_errors = []
    sionna_errors = []
    qub_on_target_dbm = []
    sionna_on_target_dbm = []

    for target_angle in measurement_angles_deg:
        qub_power = qub_patterns[target_angle]
        sionna_power = sionna_patterns[target_angle]
        qub_peak_angle = float(measurement_angles_deg[np.argmax(qub_power)])
        sionna_peak_angle = float(measurement_angles_deg[np.argmax(sionna_power)])
        target_idx = int(np.argmin(np.abs(measurement_angles_deg - target_angle)))

        qub_peak_angles.append(qub_peak_angle)
        sionna_peak_angles.append(sionna_peak_angle)
        qub_errors.append(abs(qub_peak_angle - target_angle))
        sionna_errors.append(abs(sionna_peak_angle - target_angle))
        qub_on_target_dbm.append(float(compare.to_dbm(qub_power)[target_idx]))
        sionna_on_target_dbm.append(float(compare.to_dbm(sionna_power)[target_idx]))

    fig, axes = compare.plt.subplots(1, 3, figsize=(18, 5.8))

    axes[0].plot(measurement_angles_deg, qub_peak_angles, color="#1f77b4", linewidth=2.1, label="QUB 1-bit")
    axes[0].plot(measurement_angles_deg, sionna_peak_angles, color="#d62728", linewidth=2.1, label="Sionna continuous")
    axes[0].plot(measurement_angles_deg, measurement_angles_deg, "k--", linewidth=1.2, label="Ideal")
    axes[0].set_title("Peak Angle")
    axes[0].set_xlabel("Target angle (deg)")
    axes[0].set_ylabel("Measured peak angle (deg)")
    axes[0].grid(True, alpha=0.35)

    axes[1].plot(measurement_angles_deg, qub_errors, color="#1f77b4", linewidth=2.1, label="QUB 1-bit")
    axes[1].plot(measurement_angles_deg, sionna_errors, color="#d62728", linewidth=2.1, label="Sionna continuous")
    axes[1].set_title("Pointing Error")
    axes[1].set_xlabel("Target angle (deg)")
    axes[1].set_ylabel("Absolute error (deg)")
    axes[1].grid(True, alpha=0.35)

    axes[2].plot(measurement_angles_deg, qub_on_target_dbm, color="#1f77b4", linewidth=2.1, label="QUB 1-bit")
    axes[2].plot(measurement_angles_deg, sionna_on_target_dbm, color="#d62728", linewidth=2.1, label="Sionna continuous")
    axes[2].set_title("On-Target Power")
    axes[2].set_xlabel("Target angle (deg)")
    axes[2].set_ylabel("Power at target angle (dBm)")
    axes[2].grid(True, alpha=0.35)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Focus Tracking Metrics", y=0.985, fontsize=16)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncols=3,
        frameon=False,
        fontsize=10,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.85])
    fig.savefig(output_dir / "focus_tracking_metrics.png", dpi=180)
    compare.plt.close(fig)


def main():
    args = parse_args()
    cfg = compare.ExperimentConfig(qub_phase_bits=1, sionna_phase_bits=None)
    if args.cell_spacing_mode == "sionna":
        cfg.cell_spacing_m = 299792458.0 / cfg.frequency_hz / 2.0

    geom = compare.build_geometry(cfg)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    target_angles_deg = geom.rx_sweep_deg.copy()
    qub_patterns = {}
    sionna_patterns = {}

    for target_angle in target_angles_deg:
        target_position = compare.rx_position(cfg.rx_distance_m, target_angle)
        qub_phase = compare.phase_target_focus(
            geom,
            geom.tx_position,
            target_position,
            phase_bits=1,
            nearest_quantization=True,
        )
        sionna_phase = compare.phase_target_focus(
            geom,
            geom.tx_position,
            target_position,
            phase_bits=None,
            nearest_quantization=True,
        )

        qub_on, _ = compare.run_qub_model(cfg, geom, qub_phase)
        sionna_on, _ = compare.run_sionna_cir_model(cfg, geom, sionna_phase)
        qub_patterns[float(target_angle)] = qub_on
        sionna_patterns[float(target_angle)] = sionna_on

    export_patterns_csv(output_dir / "focus_tracking_patterns.csv", target_angles_deg, qub_patterns, sionna_patterns)
    export_summary_csv(output_dir / "focus_tracking_summary.csv", target_angles_deg, qub_patterns, sionna_patterns)
    plot_heatmaps(output_dir, target_angles_deg, qub_patterns, sionna_patterns)
    plot_metrics(output_dir, target_angles_deg, qub_patterns, sionna_patterns)

    qub_errors = []
    sionna_errors = []
    for target_angle in target_angles_deg:
        qub_peak = float(target_angles_deg[np.argmax(qub_patterns[float(target_angle)])])
        sionna_peak = float(target_angles_deg[np.argmax(sionna_patterns[float(target_angle)])])
        qub_errors.append(abs(qub_peak - target_angle))
        sionna_errors.append(abs(sionna_peak - target_angle))

    print(f"Saved focus-tracking outputs to: {output_dir.resolve()}")
    print("QUB phase bits: 1 (optimal nearest-state target-focus map)")
    print("Sionna phase bits: continuous (target-focus / focusing-lens style)")
    print(f"QUB mean abs pointing error: {np.mean(qub_errors):.3f} deg")
    print(f"Sionna mean abs pointing error: {np.mean(sionna_errors):.3f} deg")
    print(f"QUB max abs pointing error: {np.max(qub_errors):.3f} deg")
    print(f"Sionna max abs pointing error: {np.max(sionna_errors):.3f} deg")


if __name__ == "__main__":
    main()
