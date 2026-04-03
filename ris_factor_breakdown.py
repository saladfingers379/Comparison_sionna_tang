#!/usr/bin/env python3
"""Print a side-by-side factor breakdown for QUB and Sionna RIS models."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import ris_qub_sionna_compare as compare


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-angle", type=float, default=45.0, help="Target steering angle in degrees.")
    parser.add_argument(
        "--measurement-angle",
        type=float,
        default=44.0,
        help="Measurement angle in degrees used to evaluate the received field.",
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
    parser.add_argument(
        "--output-file",
        default="results/factor_breakdown.txt",
        help="Text file to write the report to.",
    )
    return parser.parse_args()


def parse_bits(value: str):
    return None if str(value).lower() == "continuous" else int(value)


def array_stats(x):
    return {
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
    }


def fmt_stats(name, stats, unit=""):
    suffix = f" {unit}" if unit else ""
    return (
        f"{name}: min={stats['min']:.6g}{suffix}, max={stats['max']:.6g}{suffix}, "
        f"mean={stats['mean']:.6g}{suffix}, std={stats['std']:.6g}{suffix}"
    )


def build_sionna_phase(geom, cfg, target_position, phase_model):
    if phase_model == "focusing_lens":
        return compare.phase_sionna_focusing_lens(
            geom,
            geom.tx_position,
            target_position,
            cfg.sionna_phase_bits,
        )
    if phase_model == "phase_gradient":
        return compare.phase_sionna_phase_gradient(
            geom,
            geom.tx_position,
            target_position,
            cfg.sionna_phase_bits,
        )
    return compare.phase_qub_reflectarray(geom, target_position_angle_deg(target_position), cfg.sionna_phase_bits)


def target_position_angle_deg(target_position):
    return float(np.rad2deg(np.arctan2(target_position[1], target_position[0])))


def compute_qub_breakdown(cfg, geom, phase_values, measurement_angle):
    alpha_t = (geom.gt_linear / 2.0) - 1.0
    alpha_r = (geom.gr_linear / 2.0) - 1.0
    gamma = cfg.rho * np.exp(1j * phase_values)
    rx, rx_dist, rx_pattern_cos, rx_normal_cos = compare.rx_side_geometry(cfg, geom, measurement_angle)

    tx_amp = geom.tx_pattern_cos ** (alpha_t / 2.0)
    rx_amp = rx_pattern_cos ** (alpha_r / 2.0)
    tang_weight = tx_amp * rx_amp * np.sqrt(geom.tx_normal_cos * rx_normal_cos)
    phase_term = np.exp(-1j * geom.k0 * (geom.tx_to_cell_distance + rx_dist))
    denom = geom.tx_to_cell_distance * rx_dist
    field_contrib = tang_weight * gamma * phase_term / denom
    field_sum = np.sum(field_contrib)
    prefactor = (
        geom.pt_w
        * geom.gt_linear
        * geom.gr_linear
        * (cfg.cell_spacing_m**4)
        / (16.0 * np.pi**2)
    )
    power_w = prefactor * np.abs(field_sum) ** 2

    return {
        "rx_position": rx,
        "rx_dist": rx_dist,
        "rx_pattern_cos": rx_pattern_cos,
        "rx_normal_cos": rx_normal_cos,
        "tx_amp": tx_amp,
        "rx_amp": rx_amp,
        "weight": tang_weight,
        "gamma": gamma,
        "phase_term": phase_term,
        "denom": denom,
        "field_contrib": field_contrib,
        "field_sum": field_sum,
        "prefactor": prefactor,
        "power_w": power_w,
    }


def compute_sionna_breakdown(cfg, geom, phase_values, measurement_angle):
    alpha_t = (geom.gt_linear / 2.0) - 1.0
    alpha_r = (geom.gr_linear / 2.0) - 1.0
    gamma_mag = 1.0 if cfg.sionna_lossless else cfg.rho
    gamma = gamma_mag * np.exp(1j * phase_values)
    rx, rx_dist, rx_pattern_cos, rx_normal_cos = compare.rx_side_geometry(cfg, geom, measurement_angle)

    tx_amp = geom.tx_pattern_cos ** (alpha_t / 2.0)
    rx_amp = rx_pattern_cos ** (alpha_r / 2.0)
    tx_obliquity = 1.0 + geom.tx_normal_cos
    rx_obliquity = 1.0 + rx_normal_cos
    phase_term = np.exp(-1j * geom.k0 * (geom.tx_to_cell_distance + rx_dist))
    denom = geom.tx_to_cell_distance * rx_dist
    field_contrib = tx_amp * rx_amp * tx_obliquity * rx_obliquity * gamma * phase_term / denom
    field_sum = np.sum(field_contrib)
    transfer_scale = 3.0 * geom.wavelength_m / (16.0 * np.pi)
    transfer = transfer_scale * field_sum
    prefactor = geom.pt_w * geom.gt_linear * geom.gr_linear * (geom.wavelength_m / (4.0 * np.pi)) ** 2
    power_w = prefactor * np.abs(transfer) ** 2

    return {
        "rx_position": rx,
        "rx_dist": rx_dist,
        "rx_pattern_cos": rx_pattern_cos,
        "rx_normal_cos": rx_normal_cos,
        "tx_amp": tx_amp,
        "rx_amp": rx_amp,
        "tx_obliquity": tx_obliquity,
        "rx_obliquity": rx_obliquity,
        "gamma": gamma,
        "phase_term": phase_term,
        "denom": denom,
        "field_contrib": field_contrib,
        "field_sum": field_sum,
        "transfer_scale": transfer_scale,
        "transfer": transfer,
        "prefactor": prefactor,
        "power_w": power_w,
    }


def make_report(args, cfg, geom, qub_phase, sionna_phase, qub_data, sionna_data):
    lines = []
    lines.append("RIS Factor Breakdown")
    lines.append("====================")
    lines.append("")
    lines.append(f"Target angle: {args.target_angle:.2f} deg")
    lines.append(f"Measurement angle: {args.measurement_angle:.2f} deg")
    lines.append(f"Cell spacing: {cfg.cell_spacing_m:.6g} m")
    lines.append(f"Wavelength: {geom.wavelength_m:.6g} m")
    lines.append(f"QUB phase bits: {'continuous' if cfg.qub_phase_bits is None else cfg.qub_phase_bits}")
    lines.append(f"Sionna phase bits: {'continuous' if cfg.sionna_phase_bits is None else cfg.sionna_phase_bits}")
    lines.append(f"Sionna phase model: {args.sionna_phase_model}")
    lines.append("")
    lines.append("Common Geometry")
    lines.append("----------------")
    lines.append(fmt_stats("Tx->cell distance", array_stats(geom.tx_to_cell_distance), "m"))
    lines.append(fmt_stats("Rx->cell distance", array_stats(qub_data["rx_dist"]), "m"))
    lines.append(fmt_stats("Tx boresight cosine", array_stats(geom.tx_pattern_cos)))
    lines.append(fmt_stats("Tx normal cosine", array_stats(geom.tx_normal_cos)))
    lines.append(fmt_stats("Rx boresight cosine", array_stats(qub_data["rx_pattern_cos"])))
    lines.append(fmt_stats("Rx normal cosine", array_stats(qub_data["rx_normal_cos"])))
    lines.append("")
    lines.append("QUB Phase / Weighting")
    lines.append("----------------------")
    lines.append(fmt_stats("QUB phase", array_stats(np.mod(qub_phase, 2.0 * np.pi)), "rad"))
    lines.append(fmt_stats("QUB |gamma|", array_stats(np.abs(qub_data["gamma"]))))
    lines.append(fmt_stats("QUB Tang weight", array_stats(qub_data["weight"])))
    lines.append(fmt_stats("QUB distance denominator", array_stats(qub_data["denom"]), "m^2"))
    lines.append(f"QUB coherent field sum: {qub_data['field_sum'].real:.6e} + j{qub_data['field_sum'].imag:.6e}")
    lines.append(f"QUB prefactor: {qub_data['prefactor']:.6e}")
    lines.append(f"QUB received power: {qub_data['power_w']:.6e} W ({compare.to_dbm(np.array([qub_data['power_w']]))[0]:.3f} dBm)")
    lines.append("")
    lines.append("Sionna Phase / Weighting")
    lines.append("-------------------------")
    lines.append(fmt_stats("Sionna phase", array_stats(np.mod(sionna_phase, 2.0 * np.pi)), "rad"))
    lines.append(fmt_stats("Sionna |gamma|", array_stats(np.abs(sionna_data["gamma"]))))
    lines.append(fmt_stats("Sionna Tx obliquity (1+cos)", array_stats(sionna_data["tx_obliquity"])))
    lines.append(fmt_stats("Sionna Rx obliquity (1+cos)", array_stats(sionna_data["rx_obliquity"])))
    lines.append(fmt_stats("Sionna distance denominator", array_stats(sionna_data["denom"]), "m^2"))
    lines.append(f"Sionna coherent field sum: {sionna_data['field_sum'].real:.6e} + j{sionna_data['field_sum'].imag:.6e}")
    lines.append(f"Sionna transfer scale 3λ/(16π): {sionna_data['transfer_scale']:.6e}")
    lines.append(f"Sionna transfer: {sionna_data['transfer'].real:.6e} + j{sionna_data['transfer'].imag:.6e}")
    lines.append(f"Sionna prefactor: {sionna_data['prefactor']:.6e}")
    lines.append(f"Sionna received power: {sionna_data['power_w']:.6e} W ({compare.to_dbm(np.array([sionna_data['power_w']]))[0]:.3f} dBm)")
    lines.append("")
    lines.append("Direct Comparison")
    lines.append("------------------")
    lines.append(f"Power ratio Sionna/QUB: {sionna_data['power_w'] / qub_data['power_w']:.6g}")
    lines.append(
        f"Power difference Sionna-QUB: "
        f"{compare.to_dbm(np.array([sionna_data['power_w']]))[0] - compare.to_dbm(np.array([qub_data['power_w']]))[0]:.3f} dB"
    )
    lines.append("")
    lines.append("Interpretation")
    lines.append("--------------")
    lines.append("QUB uses a Tang-style scalar weight and lu^4 prefactor.")
    lines.append("Sionna uses the Degli-Esposti RIS field factor with (1+cos(theta_i))(1+cos(theta_r)) and 3λ/(16π).")
    lines.append("Both share the coherent 1/(distance product) sum, but the weighting and normalization differ.")
    return "\n".join(lines) + "\n"


def main():
    args = parse_args()
    cfg = compare.ExperimentConfig(
        qub_phase_bits=parse_bits(args.qub_phase_bits),
        sionna_phase_bits=parse_bits(args.sionna_phase_bits),
    )
    if args.cell_spacing_mode == "sionna":
        cfg.cell_spacing_m = 299792458.0 / cfg.frequency_hz / 2.0

    geom = compare.build_geometry(cfg)
    target_position = compare.rx_position(cfg.rx_distance_m, args.target_angle)

    qub_phase = compare.phase_target_focus(
        geom,
        geom.tx_position,
        target_position,
        phase_bits=cfg.qub_phase_bits,
        nearest_quantization=True,
    )
    sionna_phase = build_sionna_phase(geom, cfg, target_position, args.sionna_phase_model)

    qub_data = compute_qub_breakdown(cfg, geom, qub_phase, args.measurement_angle)
    sionna_data = compute_sionna_breakdown(cfg, geom, sionna_phase, args.measurement_angle)

    report = make_report(args, cfg, geom, qub_phase, sionna_phase, qub_data, sionna_data)
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")
    print(report, end="")
    print(f"Saved report to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
