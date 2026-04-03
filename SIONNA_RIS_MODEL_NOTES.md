# Sionna RIS Model Notes

Source pages:

- EM primer: https://jhoydis.github.io/sionna-0.19.2-doc/em_primer.html
- RT API: https://jhoydis.github.io/sionna-0.19.2-doc/api/rt.html

## What Sionna uses for RIS

Sionna describes the RIS spatial modulation coefficient as

`Gamma(y,z) = sum_m sqrt(p_m) A_m(y,z) exp(j chi_m(y,z))`

where:

- `p_m` is the reradiation-mode power split
- `A_m(y,z)` is the amplitude profile for mode `m`
- `chi_m(y,z)` is the phase profile for mode `m`

The EM primer states that, for channel impulse response calculations
(`compute_paths()`), the reradiated field is modeled with the Degli-Esposti
surface sum:

`E_r(S') = sum_cells Gamma(y_u,z_v) * (3 lambda / (16 pi)) * (1 + cos(theta_i)) * (1 + cos(theta_r)) * exp(-j k0 (s_i + s_r)) / (s_i s_r) * polarization_term`

with:

- `s_i`: source-to-cell distance
- `s_r`: cell-to-observer distance
- `theta_i`: incidence angle relative to the RIS normal
- `theta_r`: reradiation angle relative to the RIS normal

The primer also states:

- RIS is assumed lossless
- front-side incidence produces reradiated modes only
- back-side incidence is absorbed
- specular and diffuse reflections are not added on top of the RIS reradiation

## Sionna steering laws

### 1. `phase_gradient_reflector()`

The RT API gives the phase gradient as

`grad chi_m = k0 * (I - n n^T) * (k_i - k_r)`

and the phase profile is formed by integrating that linear gradient across the
 surface.

This is a local plane-wave steering law.

### 2. `focusing_lens()`

The RT API describes this as a phase profile that undoes the source-to-cell and
cell-to-target distance phase so all reradiated contributions add coherently at
the target.

In the comparison script, this is implemented as:

`chi(x) = k0 * (|x - s| + |x - t|) + constant`

The additive constant does not matter because the reradiated field depends on
`exp(j chi(x))`.

## How this relates to the QUB script

Your current QUB script uses:

- Tang-style cosine weighting
- a scalar coherent sum over all cells
- a reflectarray phase law

`chi_qub(x) = k0 * (|x - s| - x . k_hat_r) + constant`

This is the far-field form of a focusing-lens phase law when the target is a
direction instead of a finite point.

## What the comparison script changes

`ris_qub_sionna_compare.py` runs four variants on the same sweep:

1. QUB kernel + QUB phase
2. Sionna CIR kernel + QUB phase
3. Sionna CIR kernel + Sionna phase-gradient phase
4. Sionna CIR kernel + Sionna focusing-lens phase

The script intentionally keeps the same Tx/Rx cosine-pattern approximation used
in the QUB script when evaluating the Sionna CIR kernel. This isolates RIS
propagation and phase-profile differences instead of also changing the antenna
model at the same time.
