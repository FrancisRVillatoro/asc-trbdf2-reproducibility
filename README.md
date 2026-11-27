# ASC TR-BDF2: reproducibility software and data

Version **1.0.0** accompanies:

**Francisco R. Villatoro. Asymptotic successive corrections (ASC) for TR-BDF2:
endpoint obstructions and uniform sixth-order stage corrections.**

Universidad de Málaga · [ORCID 0000-0003-4314-6213](https://orcid.org/0000-0003-4314-6213)

This package contains the implementations, reference trajectories, symbolic
certificates, raw measurements, calibration attempts and figure/table generators
supporting the article. The current scientific results are frozen here. The
manuscript, cover letter and internal editorial reports are maintained separately.

## Reproduce the article

The integrity check needs only the Python standard library:

```bash
python3 reproduce.py verify
```

For numerical/symbolic checks and table generation, create an environment with
the pinned dependencies. The archived experiments record their original Python
versions separately; use Python 3.12 or 3.13 for reproduction.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py tables
python reproduce.py checks
python reproduce.py endpoint
```

`tables` regenerates the **current** two tables and work–precision figure from
archived measurements. It takes no new timings. `checks` executes eleven
symbolic/numerical checks in a disposable copy. `endpoint` reintegrates the
48 aligned configurations and verifies errors, counters and accuracy ceilings;
it also takes no new timings. Outputs go to the ignored `reproduced/` directory.
The archived scientific files are checked again after each command.

An exact floating-point match is tested explicitly, rather than promised across
platforms. If needed, `endpoint --allow-platform-differences` additionally allows
the documented tolerance of relative `2e-5`, absolute `2e-14` for the error norm,
while still requiring identical work counters and satisfaction of the ceilings.
The report always distinguishes exact and tolerance-based agreement.

## Contents

| Path | Purpose |
|---|---|
| `original/` | Original implementations and evidence, unchanged; includes its own 88-file checksum manifest |
| `revision/ASC_TRBDF2_Fase6A_20261125/` | ESDIRK stopping sensitivity, calibration and the two revised timing campaigns |
| `revision/ASC_TRBDF2_Fase6B_20261125/` | Initial-layer calculations, exact certificate and plots |
| `revision/ASC_TRBDF2_Fase6C_20261126/` | Rational/exponential moment checks |
| `revision/ASC_TRBDF2_Fase6D_20261126/` | Obstruction formulas, regimes, terminal degrees and controls |
| `revision/ASC_TRBDF2_Fase6E_20261126/` | ASC source-transfer checks and tree certificates |
| `checks/` | Additional formula-based checks and endpoint replay |
| `validation/` | Archived check outputs and the eight endpoint pairs in a compact CSV |
| `regenerate_article.py` | Authoritative generator of the current article tables and figure |
| `provenance.json`, `SHA256SUMS` | Input provenance and complete public-package integrity |

The phase names identify the provenance of the computations; they are not
separate software versions. The small copy of `rational.py` in the initial-layer
directory is an intentional dependency of that check. The duplicate original
ZIP and editorial patch fragments are not needed for reproduction and are omitted.

## Scope of the evidence

The uniform error result concerns finite-dimensional dissipative principal
matrices under the trajectory, remainder and splitting hypotheses stated in
the article. Unresolved initial layers need not be accurately represented by
the dense output. The adaptive controller is empirical. Certificate scripts
check specified identities and finite tree sets; they do not constitute a
machine-checked formal proof of the complete theorems.

The revised ESDIRK comparison uses a **common one-sided endpoint-error ceiling**,
not identical errors. Seven ESDIRK/ASC error ratios lie between about 0.91 and
1.24; the loose coupled case has ratio about 0.53. See
`validation/endpoint_pairs.csv`. Timings compare medians **within** each paired
campaign. Absolute times from different campaigns are not mixed. The two
revision campaigns contain 715 and 528 retained timings; failed calibration
attempts are preserved separately.

The original README and historical plotting utilities remain unchanged for
provenance. Their older ESDIRK table is superseded. Use `python reproduce.py tables`
or the root `regenerate_article.py` for the current manuscript.

## Citation and archive

The intended repository is
[FrancisRVillatoro/asc-trbdf2-reproducibility](https://github.com/FrancisRVillatoro/asc-trbdf2-reproducibility).
The DOI is assigned by Zenodo when the enabled GitHub release is archived.
Use the **version-specific DOI of v1.0.0**, as shown on that record, to cite the
evidence used in the article. No DOI is preassigned in this archive. `CITATION.cff`
provides GitHub citation metadata; `.zenodo.json` supplies Zenodo's release metadata.

## Licenses and development assistance

The software is **MIT**. Original data, plots and documentation are **CC BY 4.0**;
see `LICENSE` for precise scopes. The ESDIRK tableau retains its upstream MIT
notice (copyright 2025 abhibsws). Dependencies are not vendored.

OpenAI ChatGPT assisted in code development, computational/symbolic checking,
literature checking and drafting during the revision. The internal checks in
this package are not external human peer review. Scientific interpretation and
the submitted article remain the author's responsibility.

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for individual commands and their
write effects. For implementation questions contact **frvillatoro@uma.es**.
