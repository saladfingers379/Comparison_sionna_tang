#!/usr/bin/env python3
"""Export the QUB 1-bit phase maps used by the focus-tracking test."""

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
        default="outputs_focus_tracking_qub_phase_maps",
        help="Directory for exported QUB 1-bit phase maps.",
    )
    parser.add_argument(
        "--cell-spacing-mode",
        choices=("qub", "sionna"),
        default="qub",
        help="Use the legacy spacing or enforce lambda/2 spacing.",
    )
    return parser.parse_args()


def angle_label(angle_deg: float) -> str:
    sign = "m" if angle_deg < 0 else "p"
    return f"{sign}{abs(int(angle_deg)):03d}"


def save_csv(path: Path, phase_grid: np.ndarray, y_vec: np.ndarray, z_vec: np.ndarray):
    with path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["z_mm\\y_mm", *[f"{y*1e3:.3f}" for y in y_vec]])
        for z, row in zip(z_vec, phase_grid):
            writer.writerow([f"{z*1e3:.3f}", *row.tolist()])


def save_png(path: Path, phase_grid: np.ndarray, y_vec: np.ndarray, z_vec: np.ndarray, target_angle: float):
    if not compare.HAVE_MATPLOTLIB:
        return

    fig, ax = compare.plt.subplots(figsize=(5.4, 4.8))
    cmap = compare.plt.matplotlib.colors.ListedColormap(["#d62728", "#1f77b4"])
    image = (phase_grid > 0.5 * np.pi).astype(float)
    im = ax.imshow(
        image,
        extent=[y_vec[0] * 1e3, y_vec[-1] * 1e3, z_vec[0] * 1e3, z_vec[-1] * 1e3],
        origin="lower",
        aspect="equal",
        cmap=cmap,
        vmin=0,
        vmax=1,
    )
    ax.set_title(f"QUB 1-bit Phase Map @ {int(target_angle)} deg")
    ax.set_xlabel("y (mm)")
    ax.set_ylabel("z (mm)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(["0", "pi"])
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    compare.plt.close(fig)


def main():
    args = parse_args()
    cfg = compare.ExperimentConfig(qub_phase_bits=1, sionna_phase_bits=None)
    if args.cell_spacing_mode == "sionna":
        cfg.cell_spacing_m = 299792458.0 / cfg.frequency_hz / 2.0

    geom = compare.build_geometry(cfg)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    for target_angle in geom.rx_sweep_deg:
        target_position = compare.rx_position(cfg.rx_distance_m, float(target_angle))
        phase = compare.phase_target_focus(
            geom,
            geom.tx_position,
            target_position,
            phase_bits=1,
            nearest_quantization=True,
        )
        phase_grid = np.mod(phase, 2.0 * np.pi).reshape((cfg.num_rows, cfg.num_cols), order="F")
        label = angle_label(float(target_angle))
        csv_path = output_dir / f"qub_phase_map_target_{label}_deg.csv"
        png_path = output_dir / f"qub_phase_map_target_{label}_deg.png"
        save_csv(csv_path, phase_grid, geom.y_vec, geom.z_vec)
        save_png(png_path, phase_grid, geom.y_vec, geom.z_vec, float(target_angle))
        manifest_rows.append(
            [
                float(target_angle),
                csv_path.name,
                png_path.name,
                int(np.sum(phase_grid > 0.5 * np.pi)),
                int(np.sum(phase_grid <= 0.5 * np.pi)),
            ]
        )

    manifest_path = output_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["target_angle_deg", "csv_file", "png_file", "num_pi_cells", "num_zero_cells"])
        writer.writerows(manifest_rows)

    print(f"Saved {len(manifest_rows)} QUB phase maps to: {output_dir.resolve()}")
    print("These are the exact 1-bit target-focus maps used by the focus-tracking test.")


if __name__ == "__main__":
    main()
