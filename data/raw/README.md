# Variant and Sequence Tables

Each dataset folder in `data/raw/` contains two row-aligned TSV files:

| File | Columns |
| --- | --- |
| `<dataset>.tsv` | `chr`, `pos`, `ref`, `alt`, `label` |
| `<dataset>_seq.tsv` | `ref_seq`, `alt_seq`, `label` |

Coordinates are 1-based GRCh37/hg19 (chromosomes without `chr` prefix; `variant_id` formatted as `chr:pos:ref>alt`, e.g., `11:108106566:G>A`). Each sequence window is 1,000 bp centred on the variant.
