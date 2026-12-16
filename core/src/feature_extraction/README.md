# Feature Preparation

This guide describes how to prepare inputs for scoring custom GRCh37 noncoding variants.

## 1. Aligning and Projecting Features

Prepare a GRCh37 variant TSV (`chr`, `pos`, `ref`, `alt`, optional `label`) together with the four feature blocks matching [feature_schema.tsv](../../../data/finalfea/schema/feature_schema.tsv):

- `evo2.npy`: `(N, 4096)` float32 array in the exact row order of `variants.tsv`.
- `alphagenome.parquet`, `omics.parquet`, and conservation table(s) (Parquet or TSV) indexed by `variant_id` or `chr`/`pos`/`ref`/`alt`.

Project all inputs into a RegVAR dataset directory and run inference:

```bash
python -m core.src.feature_extraction.prepare \
    --variants variants.tsv \
    --evo2 evo2.npy \
    --alphagenome alpha.parquet \
    --omics omics.parquet \
    --score conservation.tsv \
    --dataset my_variants \
    --feature-root runs/inputs

python regvar.py predict --feature-root runs/inputs --dataset my_variants --output runs/scores.tsv
```

Conservation tables can be passed as one merged file or multiple files after `--score`; only the five Score5 columns (`phyloP`, `phastCons`, `GERP++ RS`, and SiPhy omega/pi) are retained. Pass `--allow-missing-alpha` if liftover failures should be imputed using training medians.

## 2. Evo 2 Sequence Features (Optional GPU Step)

In a GPU environment with [Evo 2](https://github.com/ArcInstitute/evo2) (`v0.5.3`) and the [Evo 2-7B checkpoint](https://huggingface.co/arcinstitute/evo2_7b):

```bash
python -m core.src.feature_extraction.evo extract \
    --base /path/to/evo2_7b.pt \
    --pairs pairs.tsv \
    --output evo2.npy
```

`pairs.tsv` requires 1,000-bp `ref_seq` and `alt_seq` columns in variant-table order. The script applies `weights/best_delta.pt` by default and computes mean-pooled `blocks.28.mlp.l3` embedding differences (`Alt - Ref`).

## 3. AlphaGenome Regulatory Features (Optional)

Requires the [AlphaGenome Python SDK](https://github.com/google-deepmind/alphagenome) (`v0.3.0`), `pyliftover==0.4.1`, `pyfaidx==0.9.0.3`, the [UCSC hg19ToHg38 chain](https://hgdownload.soe.ucsc.edu/goldenPath/hg19/liftOver/), an indexed hg38 FASTA, and `ALPHAGENOME_API_KEY` set in the environment:

```bash
export ALPHAGENOME_API_KEY="your_api_key"
python -m core.src.feature_extraction.alphagenome.precompute \
    --input-tsv variants.tsv \
    --liftover-chain hg19ToHg38.over.chain.gz \
    --target-fasta hg38.fa \
    --output-parquet alpha.parquet \
    --failures-tsv failures.tsv
```

Each variant is lifted over to GRCh38, verified against the reference genome, and queried over a 131,072-bp window across 11 assay groups (38 summary statistics each, 418 features total).
