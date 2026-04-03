#!/usr/bin/env python3
"""Generate a focused QUB-vs-Sionna comparison output.

This script produces:
1. An ON-state comparison figure for:
   - QUB with 1-bit phase maps
   - Sionna with continuous focusing-lens phase maps
2. An OFF-state comparison figure for:
   - QUB off
   - Sionna off

The geometry matches ``ris_python_1.py``. The Sionna ON case uses the
continuous ``focusing_lens``-style phase law because this is the closest
Sionna steering model for the finite-distance Tx/Rx experiment.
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
        default="outputs_focused_qub1_vs_sionna_cont",
        help="Directory for PNG and CSV outputs.",
    )
    parser.add_argument(
        "--cell-spacing-mode",
        choices=("qub", "sionna"),
        default="qub",
        help="Use the legacy cell spacing or force lambda/2 spacing.",
    )
    return parser.parse_args()


def export_on_csv(path, sweep_deg, cfg, qub_results, sionna_results):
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
        for model_id, result_set in (
            ("qub_1bit_on", qub_results),
            ("sionna_continuous_on", sionna_results),
        ):
            for steering_deg, power_w in result_set.items():
                power_dbm = compare.to_dbm(power_w)
                norm_db = compare.normalize_db(power_w)
                for angle_deg, p_w, p_dbm, p_norm in zip(sweep_deg, power_w, power_dbm, norm_db):
                    writer.writerow([model_id, steering_deg, angle_deg, p_w, p_dbm, p_norm])


def export_off_csv(path, sweep_deg, qub_off, sionna_off):
    with path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(
            [
                "model_id",
                "rx_angle_deg",
                "power_w",
                "power_dbm",
                "normalized_db",
            ]
        )
        for model_id, power_w in (
            ("qub_off", qub_off),
            ("sionna_off", sionna_off),
        ):
            power_dbm = compare.to_dbm(power_w)
            norm_db = compare.normalize_db(power_w)
            for angle_deg, p_w, p_dbm, p_norm in zip(sweep_deg, power_w, power_dbm, norm_db):
                writer.writerow([model_id, angle_deg, p_w, p_dbm, p_norm])


def plot_on_figure(output_dir, cfg, geom, qub_results, sionna_results):
    if not compare.HAVE_MATPLOTLIB:
        return

    fig, axes = compare.plt.subplots(2, 2, figsize=(16, 10), sharex=True, sharey=True)
    axes = axes.flatten()

    for ax, steering_deg in zip(axes, cfg.steering_angles_deg):
        ax.plot(
            geom.rx_sweep_deg,
            compare.normalize_db(qub_results[steering_deg]),
            color="#1f77b4",
            linewidth=2.6,
            label="QUB 1-bit ON",
        )
        ax.plot(
            geom.rx_sweep_deg,
            compare.normalize_db(sionna_results[steering_deg]),
            color="#d62728",
            linewidth=2.6,
            label="Sionna continuous ON",
        )
        ax.axvline(steering_deg, color="#777777", linestyle=":", linewidth=1.2)
        ax.grid(True, alpha=0.35)
        ax.set_title(f"Steer to {int(steering_deg)} deg")
        ax.set_xlim([-90, 90])
        ax.set_ylim([-45, 2])
        ax.set_xlabel("Rx azimuth angle (deg)")
        ax.set_ylabel("Normalized received power (dB)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("QUB 1-bit ON vs Sionna Continuous ON", y=0.985, fontsize=16)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncols=2,
        frameon=False,
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.86])
    fig.savefig(output_dir / "qub1_vs_sionna_cont_on.png", dpi=180)
    compare.plt.close(fig)


def plot_off_figure(output_dir, geom, qub_off, sionna_off):
    if not compare.HAVE_MATPLOTLIB:
        return

    fig, ax = compare.plt.subplots(figsize=(11.5, 6.5))
    ax.plot(
        geom.rx_sweep_deg,
        compare.normalize_db(qub_off),
        color="#444444",
        linestyle="--",
        linewidth=2.4,
        label="QUB OFF",
    )
    ax.plot(
        geom.rx_sweep_deg,
        compare.normalize_db(sionna_off),
        color="#000000",
        linestyle="-",
        linewidth=2.4,
        label="Sionna OFF",
    )
    ax.grid(True, alpha=0.35)
    ax.set_xlim([-90, 90])
    ax.set_ylim([-45, 2])
    ax.set_xlabel("Rx azimuth angle (deg)")
    ax.set_ylabel("Normalized received power (dB)")
    ax.set_title("OFF-State Comparison")
    fig.suptitle("QUB OFF vs Sionna OFF", y=0.98, fontsize=16)
    fig.legend(loc="upper center", bbox_to_anchor=(0.5, 0.94), ncols=2, frameon=False, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    fig.savefig(output_dir / "qub_vs_sionna_off.png", dpi=180)
    compare.plt.close(fig)


def export_summary(path, cfg, geom, qub_results, sionna_results, qub_off, sionna_off):
    with path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(
            [
                "steering_angle_deg",
                "qub_peak_angle_deg",
                "sionna_peak_angle_deg",
                "qub_peak_power_dbm",
                "sionna_peak_power_dbm",
                "pattern_rmse_db",
                "qub_gain_vs_qub_off_db",
                "sionna_gain_vs_sionna_off_db",
            ]
        )
        for steering_deg in cfg.steering_angles_deg:
            qub_power = qub_results[steering_deg]
            sionna_power = sionna_results[steering_deg]
            qub_peak_idx = int(np.argmax(qub_power))
            sionna_peak_idx = int(np.argmax(sionna_power))
            writer.writerow(
                [
                    steering_deg,
                    float(geom.rx_sweep_deg[qub_peak_idx]),
                    float(geom.rx_sweep_deg[sionna_peak_idx]),
                    float(compare.to_dbm(qub_power)[qub_peak_idx]),
                    float(compare.to_dbm(sionna_power)[sionna_peak_idx]),
                    compare.compute_rmse_db(compare.normalize_db(qub_power), compare.normalize_db(sionna_power)),
                    float(compare.to_dbm(qub_power)[qub_peak_idx] - compare.to_dbm(qub_off)[qub_peak_idx]),
                    float(compare.to_dbm(sionna_power)[sionna_peak_idx] - compare.to_dbm(sionna_off)[sionna_peak_idx]),
                ]
            )


def main():
    args = parse_args()
    cfg = compare.ExperimentConfig(qub_phase_bits=1, sionna_phase_bits=None)
    if args.cell_spacing_mode == "sionna":
        cfg.cell_spacing_m = 299792458.0 / cfg.frequency_hz / 2.0

    geom = compare.build_geometry(cfg)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    qub_results = {}
    sionna_results = {}
    qub_off = None
    sionna_off = None

    for steering_deg in cfg.steering_angles_deg:
        target = compare.rx_position(cfg.rx_distance_m, steering_deg)
        qub_phase = compare.phase_qub_reflectarray(geom, steering_deg, cfg.qub_phase_bits)
        sionna_phase = compare.phase_sionna_focusing_lens(geom, geom.tx_position, target, cfg.sionna_phase_bits)

        qub_on, qub_off = compare.run_qub_model(cfg, geom, qub_phase)
        sionna_on, sionna_off = compare.run_sionna_cir_model(cfg, geom, sionna_phase)

        qub_results[steering_deg] = qub_on
        sionna_results[steering_deg] = sionna_on

    export_on_csv(output_dir / "qub1_vs_sionna_cont_on.csv", geom.rx_sweep_deg, cfg, qub_results, sionna_results)
    export_off_csv(output_dir / "qub_vs_sionna_off.csv", geom.rx_sweep_deg, qub_off, sionna_off)
    export_summary(output_dir / "qub1_vs_sionna_cont_summary.csv", cfg, geom, qub_results, sionna_results, qub_off, sionna_off)
    plot_on_figure(output_dir, cfg, geom, qub_results, sionna_results)
    plot_off_figure(output_dir, geom, qub_off, sionna_off)

    print(f"Saved focused comparison outputs to: {output_dir.resolve()}")
    print("QUB phase bits: 1 | Sionna phase bits: continuous")
    print("Sionna ON model: focusing_lens")


if __name__ == "__main__":
    main()
