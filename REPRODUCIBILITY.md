# Reproduction guide

Run commands from the repository root unless a different directory is shown.
Install `requirements.txt` in a virtual environment. All paths in the scientific
programs are relative or explicit command-line arguments; the archived directory
structure must be retained.

## Read-only integrity and regeneration

```bash
python reproduce.py verify
python reproduce.py tables --out reproduced/article
```

The second command validates the 528 aligned timing records and recreates
`sections/observed_order.tex`, `sections/time_comparison.tex`,
`figures/work_precision.pdf` and `regeneration_checks.json` in its output directory.
PDF metadata can differ between runs; the table text is deterministic.
The script uses every campaign's own median ratios. It does not rerun benchmarks.

## Mathematical and numerical checks

```bash
python reproduce.py checks --out reproduced/checks
python reproduce.py endpoint --out reproduced/endpoint
```

The check launcher runs the observation identities, sweep counts, terminal
transfer, 37 ordinary and 589 coloured tree certificates, ASC bridge, rational
kernel, rotated bounded cascade, source-transfer checks, moment checks and
additional identities reconstructed from the displayed formulas. It makes a
temporary copy because the historical scripts write adjacent output files.

The endpoint replay tests all 48 policies/configurations in the aligned campaign.
The underlying historical script reports booleans rather than a failing exit
status; `reproduce.py` explicitly checks those booleans and fails if the selected
criterion is not met. `--allow-platform-differences` is an opt-in for the error-norm
tolerance specified in README. It never changes the recorded data, allows
different counters, or relaxes the common ceilings.

## Additional archived analyses

The following programs are supplied for narrower investigations. They should be
run in a **separate copy** because they write results beside their sources:

| Analysis | Program |
|---|---|
| Initial layers and Bernstein certificate | `revision/ASC_TRBDF2_Fase6B_20261125/run_phase6b.py` |
| Obstruction regimes and terminal degrees | `revision/ASC_TRBDF2_Fase6D_20261126/code/check_obstruction.py` |
| Defective dissipative matrix and irregular meshes | `original/new/defective_mesh.py` |
| General split and refreshed Jacobian | `original/data/analytic/check_unknown_split.py` |
| History stability and order | `original/data/history/certificate.py`, `verify_history.py` |
| Further ASC source/vector/Peano checks | `original/data/antecedentes_locales/` |

Read each script's arguments and the preserved `original/README.md` before
starting broader experiments. The original data document which environment and
protocol produced each campaign. The four `.npz` reference trajectories are part
of the deposited data and are retained unchanged.

## New timing experiments (optional, not required to reproduce the tables)

Wall-clock timings depend on hardware, Python/BLAS, thread settings, CPU affinity
and system load. A rerun produces a new experiment and must not replace the
archived records. For the revised ESDIRK campaigns:

```bash
mkdir -p reproduced/new_timings
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python \
  revision/ASC_TRBDF2_Fase6A_20261125/run_phase6a.py \
  --supplement original \
  --prior revision/ASC_TRBDF2_Fase6A_20261125/review_tolerances.json \
  --output reproduced/new_timings --repeats 11

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python \
  revision/ASC_TRBDF2_Fase6A_20261125/aligned_precision.py \
  --supplement original --output reproduced/new_timings --repeats 11
```

The first command supplies `fixed_sensitivity.json`, which the second command
needs before it can start. Both commands calibrate and time methods; neither is
a simple checksum/regeneration command. The original benchmark drivers also
write beside their sources, so execute them in a disposable copy.

## Interpretation

- Calibration uses exact/reference solutions offline. The integrators do not
  receive exact solutions as runtime error estimators.
- The revised target is a common ceiling. The loose coupled ESDIRK solution is
  appreciably more accurate than its ASC partner; see the compact pair table.
- The article's experimental trajectory error is sampled. Its theoretical
  continuous-in-time bound is a separate statement under explicit assumptions.
- Four sweeps currently perform 28 remainder evaluations; the possible cache
  saving described in the article was not implemented or timed.
- The timings are historical measurements, and the internal checks were
  AI-assisted. Neither is represented as independent external peer review.

## Integrity

`SHA256SUMS` covers all deposited files except itself. `original/SHA256SUMS`
also checks the original 88 source/data files. `provenance.json` records the
input archives and the unmodified scientific files selected from them. Git's
line-ending conversion is disabled for this distribution to preserve those
bytes across WSL/Windows checkouts.
