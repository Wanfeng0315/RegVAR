# Variant and sequence tables

Each dataset directory in the study archive contains two tab-separated tables with matching row order.

| File example | Columns |
| --- | --- |
| `train_info/train_info.tsv` | `chr`, `pos`, `ref`, `alt`, `label` |
| `train_info/train_seq.tsv` | `ref_seq`, `alt_seq`, `label` |

Coordinates use GRCh37/hg19 and one-based positions. A variant ID joins the chromosome without a chr prefix, position and alleles, as in `11:108106566:G>A`. Both sequence windows contain 1,000 bases. Preserve row order when extracting features. Labels describe the [cohort endpoint](../README.md).

These tables are study inputs. Original database dumps and patient-level records are outside the package.
