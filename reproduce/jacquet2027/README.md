# Classical and quantum correlations of twin beams from a quantum fluid of light

Scripts of the article of that title (M. J. Jacquet, 2027). A polariton fluid at rest, seeded by a probe at the
wavevector k, emits a conjugate beam at −k. The scripts compute the noise of the two beams, the correlation of their
intensities and the entanglement of their fields, with the vacuum of the two mirrors, the reservoir of dark excitons, the
phonons of the lattice and the detection, and compare them with the measurements of chapter 6 of K. Falque's PhD thesis
(Sorbonne Université, 2025, HAL tel-05238306).

The theory is in the package: `src/probed_uniform.jl` (uniform fluid), `src/probed_radial.jl` (round spot, weak probe)
and `src/probed_planar.jl` (spot in the plane, probe of any strength), described in `docs/methods.md`, section 9. The
stochastic simulations use the two-dimensional truncated Wigner code of the package (`nc_twa.jl`).

## Setup

From the root of the repository, with `D` the path of this folder:

```bash
D=reproduce/jacquet2027
julia --project=$D -e 'using Pkg; Pkg.instantiate()'
export NC_CACHE=$PWD/$D/output OPENBLAS_NUM_THREADS=1
julia -t 4 --project=$D $D/nc_study_run.jl maps fit
```

`Manifest.toml` pins the versions of the packages that produced the figures of the article (Julia 1.11). Every script is run in this way. The scripts named `*_run.jl` compute and store their results in `NC_CACHE`, one file per
path of pump powers or per trajectory. A finished file is skipped, so that a run can be stopped and started again. The
other scripts read these files and print tables or draw figures. The runs take from minutes to several hours each on a
laptop with 4 threads; the figures take less than a minute once the results are stored.

| Variable | Meaning |
|---|---|
| `NC_CACHE` | folder of the stored results (required) |
| `NC_MODES=open` | detected modes of the homodyne detection: Gaussian local oscillators and no pinholes, as in the figures of the article; the results go to folders with the suffix `_open`. Without it: iris and pinholes of the experiment |
| `NC_PLAIN` | folder of the figures without text in the panels, which are those of the article. Without it the figures carry labels and go to `docs/figures` |
| `NC_TRAJ`, `NC_T` | number of trajectories per case (4) and their duration in ps (10⁶) in `nc_checks_run.jl` |

## Order of the runs

1. `nc_study_run.jl maps fit`: stationary states of the fluid with its probe along the bistability loop (`maps`), and at
   the six pump powers and detected fluxes of the measurement (`fit`). A suffix selects another reservoir: `maps049`,
   `maps32` for β = 0.49 and 3.2.
2. `nc_modes_run.jl align`, then `nc_modes_run.jl compare`: alignment of the Gaussian local oscillators, and comparison
   of the detected modes.
3. `nc_field_run.jl 1.84 0.49 3.2`, with and without `NC_MODES=open`: covariance matrix of the fields of the two beams
   along the loop and against the wavevector of the probe.
4. `nc_iris_run.jl`, `nc_wedge_run.jl`, `nc_reservoir_run.jl` (the last one with and without `NC_MODES=open`),
   `nc_thesis_run.jl`: radius of the iris, wedge of the cavity, effects of the reservoir, and the case of the experiment.
5. `nc_checks_run.jl`, then `nc_checks_table.jl`: truncated Wigner trajectories in two dimensions and their comparison
   with the linear theory.
6. `nc_loop_disorder.jl`: hysteresis loop of the spot with a wedge and a random potential.

## Figures of the article

All with `NC_PLAIN` set; figures 2 to 6 also with `NC_MODES=open`.

| Figure | Script | File |
|---|---|---|
| 1 | `nc_scheme_figure.jl` | `noise_correlations_scheme.pdf` |
| 2 | `nc_study_figure.jl` | `noise_correlations_checks.pdf` |
| 3 | `nc_study_figure.jl` | `noise_correlations_thesis.pdf` |
| 4 | `nc_study_figure.jl` | `noise_correlations_homodyne.pdf` |
| 5 | `nc_study_figure.jl` | `noise_correlations_iris.pdf` |
| 6 | `nc_study_figure.jl` | `noise_correlations_reservoir.pdf` |
| 7 | `nc_loop_figure.jl` | `noise_correlations_loop.pdf` |

## Other scripts

- Shared definitions: `nc_common.jl` (data read from the figures of the thesis, parameters of the fluid), `nc_spot.jl`,
  `nc_spot_scan.jl`, `nc_study.jl`, `nc_loop.jl`, `nc_loop_data.jl`, `nc_twa.jl`.
- Tables: `nc_study_table.jl`, `nc_best.jl`, `nc_field_table.jl`, `nc_wedge_table.jl`, `nc_reservoir_table.jl`,
  `nc_study_fit.jl`, `nc_thesis_fit.jl`, `nc_budget.jl` (light budget of the detection).
- Hysteresis loop: `nc_loop_fit.jl`, `nc_loop_defect.jl`, `nc_loop_probe.jl`.
- Earlier steps of the study, with the uniform fluid and the round spot: `nc_scan.jl`, `nc_fit.jl`, `nc_figure.jl`,
  `nc_spot_fit.jl`, `nc_spot_figure.jl`, `nc_predict.jl`, `nc_twa_run.jl`, `nc_twa_theory.jl`, `nc_twa_figure.jl`,
  and the check with a weaker interaction, `nc_checks_weak.jl`.
