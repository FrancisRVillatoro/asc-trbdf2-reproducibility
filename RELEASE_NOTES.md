# ASC TR-BDF2 reproducibility package v1.0.0

First archived version supporting “Asymptotic successive corrections (ASC) for
TR-BDF2: endpoint obstructions and uniform sixth-order stage corrections” by
Francisco R. Villatoro.

Includes solvers, reference trajectories, raw timing and calibration data,
ordinary/coloured tree certificates, initial-layer and obstruction checks,
the revised common-ceiling ESDIRK comparison, and the current table/figure
generator. The original scientific files retain their bytes and attribution.

Start with `python3 reproduce.py verify`; see README and REPRODUCIBILITY.md.
No benchmarks need to be rerun to reconstruct the reported tables. New timings
are hardware dependent. Software: MIT; accompanying original data and
documentation: CC BY 4.0; third-party tableau: its preserved upstream MIT notice.

Zenodo assigns the version DOI after archiving this release. Cite that exact
version DOI in the article. The manuscript and editorial files are separate,
so inserting its DOI does not require changing this tag or making a new release.
