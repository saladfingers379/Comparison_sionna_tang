#!/usr/bin/env python3
"""Export factor-breakdown comparisons across the full angular sweep."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

import ris_qub_sionna_compare as compare
import ris_factor_breakdown as breakdown


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-csv",
        default="results/factor_breakdown_sweep.csv",
        help="CSV file to write the sweep results to.",
    )
    parser.add_argument(
        "--summary-txt",
        default="results/factor_breakdown_sweep_summary.txt",
        help="Text summary file.",
    )
    parser.add_argument(
        "--qub-phase-bits",
        default="1",
        help="QUB phase quantization: integer bits or 'continuous'. Default: 1",
    )
    parser.add_argument(
        "--sionna-phase-bits",
        default="continuous",
        help="Sionna phase quantization: integer bits or 'continuous'. Default: continuous",
    )
    parser.add_argument(
        "--sionna-phase-model",
        choices=("focusing_lens", "phase_gradient", "qub_phase"),
        default="focusing_lens",
        help="Phase law used for the Sionna side.",
    )
    parser.add_argument(
        "--cell-spacing-mode",
        choices=("qub", "sionna"),
        default="qub",
        help="Use the legacy spacing or enforce lambda/2 spacing.",
    )
    return parser.parse_args()


def dbm(power_w: float) -> float:
    return float(compare.to_dbm(np.array([power_w]))[0])


def main():
    args = parse_args()
    cfg = compare.ExperimentConfig(
        qub_phase_bits=breakdown.parse_bits(args.qub_phase_bits),
        sionna_phase_bits=breakdown.parse_bits(args.sionna_phase_bits),
    )
    if args.cell_spacing_mode == "sionna":
        cfg.cell_spacing_m = 299792458.0 / cfg.frequency_hz / 2.0

    geom = compare.build_geometry(cfg)
    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for target_angle in geom.rx_sweep_deg:
        target_position = compare.rx_position(cfg.rx_distance_m, float(target_angle))

        qub_phase = compare.phase_target_focus(
            geom,
            geom.tx_position,
            target_position,
            phase_bits=cfg.qub_phase_bits,
            nearest_quantization=True,
        )
        sionna_phase = breakdown.build_sionna_phase(geom, cfg, target_position, args.sionna_phase_model)

        qub_pattern, _ = compare.run_qub_model(cfg, geom, qub_phase)
        sionna_pattern, _ = compare.run_sionna_cir_model(cfg, geom, sionna_phase)

        target_idx = int(np.argmin(np.abs(geom.rx_sweep_deg - target_angle)))
        qub_peak_idx = int(np.argmax(qub_pattern))
        sionna_peak_idx = int(np.argmax(sionna_pattern))

        qub_detail = breakdown.compute_qub_breakdown(cfg, geom, qub_phase, float(target_angle))
        sionna_detail = breakdown.compute_sionna_breakdown(cfg, geom, sionna_phase, float(target_angle))

        rows.append(
            {
                "target_angle_deg": float(target_angle),
                "measurement_angle_deg": float(target_angle),
                "qub_peak_angle_deg": float(geom.rx_sweep_deg[qub_peak_idx]),
                "sionna_peak_angle_deg": float(geom.rx_sweep_deg[sionna_peak_idx]),
                "qub_pointing_error_deg": float(abs(geom.rx_sweep_deg[qub_peak_idx] - target_angle)),
                "sionna_pointing_error_deg": float(abs(geom.rx_sweep_deg[sionna_peak_idx] - target_angle)),
                "qub_on_target_power_w": float(qub_detail["power_w"]),
                "sionna_on_target_power_w": float(sionna_detail["power_w"]),
                "qub_on_target_power_dbm": dbm(qub_detail["power_w"]),
                "sionna_on_target_power_dbm": dbm(sionna_detail["power_w"]),
                "power_ratio_sionna_over_qub": float(sionna_detail["power_w"] / qub_detail["power_w"]),
                "power_diff_db": dbm(sionna_detail["power_w"]) - dbm(qub_detail["power_w"]),
                "qub_field_sum_abs": float(np.abs(qub_detail["field_sum"])),
                "sionna_field_sum_abs": float(np.abs(sionna_detail["field_sum"])),
                "qub_weight_mean": float(np.mean(qub_detail["weight"])),
                "sionna_tx_obliquity_mean": float(np.mean(sionna_detail["tx_obliquity"])),
                "sionna_rx_obliquity_mean": float(np.mean(sionna_detail["rx_obliquity"])),
                "qub_prefactor": float(qub_detail["prefactor"]),
                "sionna_prefactor": float(sionna_detail["prefactor"]),
                "sionna_transfer_scale": float(sionna_detail["transfer_scale"]),
            }
        )

    fieldnames = list(rows[0].keys())
    with output_csv.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    power_diffs = np.array([r["power_diff_db"] for r in rows], dtype=float)
    qub_errors = np.array([r["qub_pointing_error_deg"] for r in rows], dtype=float)
    sionna_errors = np.array([r["sionna_pointing_error_deg"] for r in rows], dtype=float)
    non_edge_power_diffs = np.array(
        [r["power_diff_db"] for r in rows if abs(r["target_angle_deg"]) != 90.0],
        dtype=float,
    )

    summary_lines = [
        "RIS Factor Breakdown Sweep Summary",
        "==================================",
        "",
        f"QUB phase bits: {'continuous' if cfg.qub_phase_bits is None else cfg.qub_phase_bits}",
        f"Sionna phase bits: {'continuous' if cfg.sionna_phase_bits is None else cfg.sionna_phase_bits}",
        f"Sionna phase model: {args.sionna_phase_model}",
        f"Cell spacing: {cfg.cell_spacing_m:.6g} m",
        "",
        f"Rows exported: {len(rows)}",
        f"Mean power diff (Sionna - QUB): {np.mean(power_diffs):.3f} dB",
        f"Mean power diff excluding edge cases at ±90 deg: {np.mean(non_edge_power_diffs):.3f} dB",
        f"Min power diff (Sionna - QUB): {np.min(power_diffs):.3f} dB",
        f"Max power diff (Sionna - QUB): {np.max(power_diffs):.3f} dB",
        f"QUB mean pointing error: {np.mean(qub_errors):.3f} deg",
        f"Sionna mean pointing error: {np.mean(sionna_errors):.3f} deg",
        f"QUB max pointing error: {np.max(qub_errors):.3f} deg",
        f"Sionna max pointing error: {np.max(sionna_errors):.3f} deg",
    ]

    summary_path = Path(args.summary_txt)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_text = "\n".join(summary_lines) + "\n"
    summary_path.write_text(summary_text, encoding="utf-8")
    print(summary_text, end="")
    print(f"Saved CSV to: {output_csv.resolve()}")
    print(f"Saved summary to: {summary_path.resolve()}")


if __name__ == "__main__":
    main()
