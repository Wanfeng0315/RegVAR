# Study inputs

The companion archive contains the curated variant tables and final feature matrices. Each `val_` dataset is an external test cohort. Row counts refer to complete cohorts. The ClinVar cohorts overlap.

| Dataset | Rows | Source and target |
| --- | ---: | --- |
| `train_info` | 7,508 | ClinVar Pathogenic and Benign records from 28 September 2025 and the RegBase-CAN somatic benchmark |
| `val_t2_info` | 4,437 | ClinVar, at least two submissions |
| `val_t3_info` | 1,943 | ClinVar, at least three submissions |
| `val_t5_info` | 773 | ClinVar, at least five submissions |
| `val_ClinGen_info` | 39 | ClinGen cancer expert-panel classifications |
| `val_cosmic_info` | 2,398 | COSMIC v103, recurrent versus singleton noncoding mutations |
| `val_intogen_info` | 1,359 | IntOGen 2016.5 splice-site driver evidence and matched controls |
| `val_eqtl_info` | 7,511 | Somatic eQTL expression-association benchmark from regBase |
| `val_BAP1_info` | 2,756 | BAP1 saturation genome editing, depleted versus unchanged alleles |
| `val_SeqSplice_info` | 108 | BRCA1 and BRCA2 minigene assays, strong versus low or undetected splicing changes |
| `val_cancer_starr_info` | 132 | Cancer-risk-locus STARR-seq, allelic effects versus controls |

The ClinVar test sets use the 28 December 2025 snapshot after exclusion of earlier records. They include Likely categories. See [class counts](finalfea/datasets.tsv) and the study Methods for inclusion criteria. A label records evidence specific to the cohort. The endpoints are not interchangeable.

## File layout

- [Raw data](raw/README.md) include allele tables and paired sequence windows.
- Each study folder in `finalfea/` contains `samples.tsv`, `evo2.npy`, `alphagenome.parquet`, `omics.parquet` and `score.parquet`.
- [manifest.json](finalfea/manifest.json) records input dimensions and the encoder version. [feature_schema.tsv](finalfea/schema/feature_schema.tsv) gives the complete feature order.
- [SHA256SUMS](SHA256SUMS) lists the 87 files in the companion archive, relative to the repository root. See [prediction fields](../output/predictions/README.md).

## Sources and use

The clinical and somatic sources include [ClinVar](https://www.ncbi.nlm.nih.gov/clinvar/), [ClinGen](https://clinicalgenome.org/), [COSMIC v103](https://cancer.sanger.ac.uk/cosmic/), [IntOGen](https://www.intogen.org/) and regBase. Functional endpoints come from the studies identified in the RegVAR Methods. Use the original studies for biological interpretation and cite them with RegVAR.

The regulatory features summarize predictions generated with AlphaGenome from Google DeepMind. Consult the [AlphaGenome terms](https://alphagenome.google/terms) and [official FAQ](https://www.alphagenomedocs.com/faqs.html) before using or redistributing predictions, derived data or models. This software does not grant permission to train on restricted outputs. Use only data for which you have appropriate rights.

COSMIC data are from the Catalogue of Somatic Mutations in Cancer, version 103, Wellcome Sanger Institute. Consult the [COSMIC licensing information](https://cancer.sanger.ac.uk/license) for permitted uses. Other upstream resources retain their respective terms. No third-party license is superseded by this package.
