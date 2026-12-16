# Study Datasets

The companion archive (`RegVAR-data.zip`, available on GitHub Releases) provides the curated variant tables, aligned feature matrices and reference RegVAR scores for the training set and ten external benchmark cohorts.

| Dataset | Variants | Source and endpoint |
| --- | ---: | --- |
| `train_info` | 7,508 | ClinVar (28 Sep 2025, Pathogenic/Benign) + RegBase-CAN |
| `val_t2_info` | 4,437 | ClinVar (28 Dec 2025, >= 2 submissions) |
| `val_t3_info` | 1,943 | ClinVar (28 Dec 2025, >= 3 submissions) |
| `val_t5_info` | 773 | ClinVar (28 Dec 2025, >= 5 submissions) |
| `val_ClinGen_info` | 39 | ClinGen cancer Variant Curation Expert Panels |
| `val_cosmic_info` | 2,398 | COSMIC v103 recurrent vs singleton noncoding SNVs |
| `val_intogen_info` | 1,359 | IntOGen 2016.5 canonical splice-site drivers vs matched controls |
| `val_eqtl_info` | 7,511 | Somatic eQTL benchmark from regBase |
| `val_BAP1_info` | 2,756 | *BAP1* saturation genome editing (depleted vs unchanged) |
| `val_SeqSplice_info` | 108 | *BRCA1*/*BRCA2* SeqSplice minigene splicing assay |
| `val_cancer_starr_info` | 132 | Cancer-risk-locus STARR-seq reporter assay |

## Directory Layout

- `data/raw/<dataset>/`: GRCh37 variant tables and 1,000-bp paired Ref/Alt sequences (see [raw/README.md](raw/README.md)).
- `data/finalfea/<dataset>/`: `samples.tsv`, `evo2.npy`, `alphagenome.parquet`, `omics.parquet` and `score.parquet`.
- `data/finalfea/manifest.json` & `data/finalfea/schema/feature_schema.tsv`: feature dimensions and exact column order.
- `data/SHA256SUMS`: SHA-256 checksums for all files in `RegVAR-data.zip`.

## Upstream Sources

Clinical and somatic data were sourced from [ClinVar](https://www.ncbi.nlm.nih.gov/clinvar/), [ClinGen](https://erepo.clinicalgenome.org/), [COSMIC v103](https://cancer.sanger.ac.uk/cosmic/), [IntOGen](https://www.intogen.org/) and regBase; experimental benchmarks were compiled from the published studies cited in the RegVAR manuscript. Upstream datasets and pretrained model resources (including [AlphaGenome](https://alphagenome.google/terms) and [COSMIC](https://cancer.sanger.ac.uk/license)) remain subject to their respective licences and terms of use.
