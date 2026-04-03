#!/usr/bin/env python3
"""Plot all peak measurement angles from the focus-tracking summary."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-csv",
        default="results/outputs_focus_tracking/focus_tracking_summary.csv",
        help="Input summary CSV from ris_focus_tracking_test.py",
    )
    parser.add_argument(
        "--output-png",
        default="results/outputs_focus_tracking/peak_measurements_comparison.png",
        help="Output PNG path.",
    )
    parser.add_argument(
        "--output-power-png",
        default="results/outputs_focus_tracking/peak_powers_comparison.png",
        help="Output PNG path for the peak-power comparison.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    input_csv = Path(args.input_csv)
    output_png = Path(args.output_png)
    output_power_png = Path(args.output_power_png)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    output_power_png.parent.mkdir(parents=True, exist_ok=True)

    rows = list(csv.DictReader(input_csv.open("r", encoding="utf-8")))
    target_angles = np.array([float(r["target_angle_deg"]) for r in rows], dtype=float)
    qub_peaks = np.array([float(r["qub_peak_angle_deg"]) for r in rows], dtype=float)
    sionna_peaks = np.array([float(r["sionna_peak_angle_deg"]) for r in rows], dtype=float)
    qub_peak_power = np.array([float(r["qub_peak_power_dbm"]) for r in rows], dtype=float)
    sionna_peak_power = np.array([float(r["sionna_peak_power_dbm"]) for r in rows], dtype=float)

    fig, ax = plt.subplots(figsize=(11.5, 7.0))
    ax.plot(target_angles, target_angles, "k--", linewidth=1.6, label="Ideal")
    ax.plot(
        target_angles,
        qub_peaks,
        color="#1f77b4",
        linewidth=2.0,
        marker="o",
        markersize=3.2,
        label="QUB 1-bit peak measurement",
    )
    ax.plot(
        target_angles,
        sionna_peaks,
        color="#d62728",
        linewidth=2.0,
        marker="o",
        markersize=3.2,
        label="Sionna continuous peak measurement",
    )

    ax.set_xlim([-90, 90])
    ax.set_ylim([-90, 90])
    ax.set_xlabel("Target angle (deg)")
    ax.set_ylabel("Measured peak angle (deg)")
    ax.set_title("Peak Measurement Comparison Across 91 Target Angles")
    ax.grid(True, alpha=0.35)
    ax.legend(frameon=False)
    ax.set_aspect("equal", adjustable="box")

    fig.tight_layout()
    fig.savefig(output_png, dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11.5, 6.8))
    ax.plot(
        target_angles,
        qub_peak_power,
        color="#1f77b4",
        linewidth=2.0,
        marker="o",
        markersize=3.2,
        label="QUB 1-bit peak power",
    )
    ax.plot(
        target_angles,
        sionna_peak_power,
        color="#d62728",
        linewidth=2.0,
        marker="o",
        markersize=3.2,
        label="Sionna continuous peak power",
    )
    ax.set_xlim([-90, 90])
    ax.set_xlabel("Target angle (deg)")
    ax.set_ylabel("Peak power (dBm)")
    ax.set_title("Peak Power Comparison Across 91 Target Angles")
    ax.grid(True, alpha=0.35)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_power_png, dpi=180)
    plt.close(fig)

    print(f"Saved plot to: {output_png.resolve()}")
    print(f"Saved plot to: {output_power_png.resolve()}")


if __name__ == "__main__":
    main()
