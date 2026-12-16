# Prediction Outputs

`output/predictions/` (included in `RegVAR-data.zip`) provides reference RegVAR scores for all ten external test cohorts. Each TSV contains:

- `variant_id`, `chr`, `pos`, `ref`, `alt`, `label`: GRCh37 variant metadata and cohort label.
- `RegVAR`: continuous RegVAR prioritization score (higher indicates higher priority).
- `main_snv`: `1` for variants in the primary shared SNV benchmark (Table 1).
- `strict_snv`: `1` for variants in the ten-cohort strict intersection.

Run `python regvar.py verify` from the repository root to verify exact score replay and reproduce the benchmark AUROC and AP metrics across all ten cohorts.
