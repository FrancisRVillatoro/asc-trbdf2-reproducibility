# Asymptotic successive corrections (ASC) for TR-BDF2
## Computational supplement to “Asymptotic successive corrections (ASC) for TR-BDF2: endpoint obstructions and uniform sixth-order stage corrections”

This supplement contains the code, algebraic certificates, reference solutions, individual timings and figure inputs used in the manuscript. All commands below start in the extracted `ASC_TRBDF2_supplement` directory. Python 3.12.14 and the exact module versions recorded in `requirements.txt` were used. The earlier work–precision campaigns and the ESDIRK stopping-tolerance experiment retain their own environment records. The pure-Python codes and the supplied data run locally. Single-threaded BLAS was used for timings. Calibration files contain attempted parameter values, including unsuccessful attempts in the history-method campaign.

### Regenerate the manuscript figure and tables

Execute the following with the requirements installed. `regenerated` will contain `figures/work_precision.pdf` and the two LaTeX tables in `sections`. To replace the same files in an extracted manuscript source tree, set `--paper` to that tree. The generator computes quartiles and median ratios directly from individual timed repetitions.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python new/figures.py --data data --paper regenerated
```

### What to run for each result

| Manuscript result | Program and archived outcome |
|---|---|
| Filter-independent transfer into the neutral component | `data/lit/verificar_no_uniformidad.py` and `no_uniformidad.json` simulate the original cascade. `new/check_terminal_transfer.py` and its JSON provide a symbolic check. |
| Rotated example with a common cubic physical solution and bounded smooth forcing | `new/check_bounded_cascade.py` and `new/bounded_cascade.json` compute the full steps with 260-decimal arithmetic. |
| Information criterion for forcing samples and jets | `new/check_observations.py` and its JSON check the invisible forcing identities on a confluent instance. `data/lit/verify_priority.py` independently certifies moment/endpoint identities and the real-axis history bounds. |
| Fixed-field ASC transfer and sweep counts | `data/antecedentes_locales/` contains the source coefficients, exact-arithmetic certificates, Hermite lift, direct scalar and nonlinear-vector checks, and the coloured-tree expansions. `new/check_sweep_counts.py` computes the leading coefficients for the sharpness examples. |
| Uniform-order numerical checks | `data/analytic/check_unknown_split.py` uses the full field and an initial or refreshed Jacobian at 65 decimal digits. `new/defective_mesh.py` uses a defective dissipative block and a family of increasingly irregular meshes. Both record refined-mesh errors in their adjacent JSON files. |
| Rational implementation and matched trajectory-error comparisons with Radau | `data/pilot/` contains model definitions, degree-six output, independent kernel check, step controller and runs. `data/pilot/measurements/` contains the per-run timings, selected meshes, calibration history, reference trajectories and convergence/acceptance records. |
| ESDIRK endpoint comparison | `data/esdirk/` contains the published eight-stage tableau, its upstream MIT license, the solver and all raw results. `new/esdirk_stopping.py` and `new/esdirk_stopping.json` give the separate stage-tolerance sensitivity study and 168 individual timing records. |
| Adams–Padé history and startup | `data/history/` contains the seven-location history implementation, a scalar root-condition certificate, stage validations, startup cost records and raw results. |
| Fixed split vs. stepwise Jacobian | `data/analytic/coste_jacobiano.py` and `coste_jacobiano.json` report matched-error timings including the eigendecomposition at each step. |

### Re-execute checks and timings

All programs use relative paths resolved from their own location or accept input/output paths. Certificate programs and benchmark drivers write outcomes next to the inputs. To retain the exact archived raw timings when re-running benchmarks, use a separate extraction of this archive. Elapsed times are machine dependent.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python new/check_observations.py
python new/check_sweep_counts.py
python new/check_terminal_transfer.py
python new/check_bounded_cascade.py
python new/defective_mesh.py
python data/lit/verify_priority.py
python data/lit/verificar_cuadratura.py
python data/lit/verificar_no_uniformidad.py
python data/antecedentes_locales/canonical/certify.py
python data/antecedentes_locales/bridge/verify_bridge.py
python data/antecedentes_locales/split/verify_split.py
python data/antecedentes_locales/nonlinear/verify_nonlinear.py
python data/antecedentes_locales/nonlinear/verify_vector.py
python data/antecedentes_locales/trees/colored_trees.py
python data/antecedentes_locales/uniform/verify_peano.py
python data/pilot/verify_kernel.py
python data/analytic/check_unknown_split.py
python data/pilot/run.py all --repeats 7
python data/pilot/check_reference.py
python data/pilot/adaptive.py --repeats 5
python data/pilot/adaptive_match.py
python data/esdirk/compare.py all --repeats 7
python new/esdirk_stopping.py --data data
python data/history/certificate.py
python data/history/verify_history.py
python data/history/benchmark.py calibrate
python data/history/benchmark.py measure --repeats 7
python data/analytic/coste_jacobiano.py
python new/figures.py --data data --paper regenerated
```

The `.npz` files contain the observation grids and reference values. The scalar error used in the main comparison is the maximum absolute component error on the common observation grid. The ESDIRK campaign compares the error only at the final time. Measures from different campaigns should be compared through the pairs timed together in each campaign. The new ESDIRK sensitivity experiment accepts `--output filename.json` for a separate results file.

`SHA256SUMS` lists the digest for each other file in this distribution. Run `sha256sum -c SHA256SUMS` before modifying any files to check the extracted contents.
