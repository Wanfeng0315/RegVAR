# RegVAR scores

The companion archive includes one TSV for each complete external test cohort. The study tables contain `variant_id`, `chr`, `pos`, `ref`, `alt`, `label`, `RegVAR`, `main_snv` and `strict_snv`.

- `RegVAR` is the continuous score from the distributed seed-42 model. Higher values indicate higher priority.
- `main_snv = 1` marks the paper's primary shared SNVs for that cohort. For example, ClinVar T2 contributes 3,968 of its 4,437 rows.
- `strict_snv = 1` marks the separate, fixed strict intersection. Compute AUROC and average precision (AP) within each cohort, then average each metric across the ten cohorts with equal weight.

Run `python regvar.py verify` from the repository root. With the reference data, the strict macro AUROC is 0.92170729 and macro AP is 0.88299943. The score replay tolerance is 0.000002 in absolute units. Hardware and library builds can introduce small floating-point differences.

A fresh prediction carries the supplied sample columns and a `RegVAR` column. Study subset membership is stored only in the reference tables.
