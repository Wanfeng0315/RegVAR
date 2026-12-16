# Preparing features

Run from the repository root. For the study cohorts, use the supplied features directly. The following steps are for new variants or for regenerating individual blocks.

## Inputs for a new cohort

1. Provide a tab-separated GRCh37 table with columns `chr`, `pos`, `ref` and `alt`. The optional `label` field is carried through to the output. Use one row per unique alternate allele.
2. Provide the aligned Evo2 array, in exactly the same row order. A NumPy matrix carries no variant IDs.
3. Supply AlphaGenome and Omics tables and one or more conservation tables in Parquet or TSV format. Each table needs a unique `variant_id` or the four coordinate columns. The [schema](../../../data/finalfea/schema/feature_schema.tsv) lists every required field. Omics requires 53 context features, 84 VEP annotations and 224 additional annotations. The software expects these annotations to be prepared externally.
4. Project all fields to the released schema and run the classifier. Choose an unused output directory.

```bash
python -m core.src.feature_extraction.prepare --variants variants.tsv --evo2 evo2.npy --alphagenome alpha.parquet --omics omics.parquet --score conservation.tsv --dataset my_variants --feature-root runs/inputs
python regvar.py predict --feature-root runs/inputs --dataset my_variants --output runs/scores.tsv
```

For conservation, the four source tables can be provided together after `--score`. Only phyloP, phastCons, GERP RS and the distinct SiPhy omega and pi statistics in the contract are retained. The adapter accepts AlphaGenome and conservation names with or without their respective prefixes. It checks uniqueness and reorders tables by ID. Missing AlphaGenome rows cause an error by default. Use `--allow-missing-alpha` only after reviewing mapping failures. Such rows use the model's training-derived imputation parameters.

## Evo2 sequence block

Use a separate GPU environment with the [Evo2 implementation](https://github.com/ArcInstitute/evo2) and [Evo2-7B base checkpoint](https://huggingface.co/arcinstitute/evo2_7b). The project source checkout identifies Evo2 version 0.5.3. Provide a local checkpoint using `--base`. The default adapter is `weights/best_delta.pt`.

```bash
python -m core.src.feature_extraction.evo extract --base /path/to/evo2_7b.pt --pairs pairs.tsv --output evo2.npy
```

The input columns are `ref_seq` and `alt_seq`, each with exactly 1,000 bases. Keep the variant-table order. The extractor averages the activations at `blocks.28.mlp.l3` over positions and subtracts the reference embedding from the alternate embedding. The resulting array has 4,096 columns. Checkpoint compatibility matters. A base-only embedding cannot substitute for an adapted one.

## AlphaGenome regulatory block

This optional client queries an external service. Submit only variants authorized for that service and check the [applicable output terms](https://alphagenome.google/terms) for your intended use. The saved matrices support offline inference.

The source checkout used the AlphaGenome Python client version 0.3.0. See the [upstream SDK](https://github.com/google-deepmind/alphagenome) for installation. Coordinate conversion uses `pyliftover==0.4.1` and `pyfaidx==0.9.0.3`. Provide the [UCSC hg19 to hg38 chain](https://hgdownload.soe.ucsc.edu/goldenPath/hg19/liftOver/) and indexed hg38 FASTA separately. Set `ALPHAGENOME_API_KEY` in the environment. Keep credentials outside the repository.

```bash
python -m core.src.feature_extraction.alphagenome.precompute --input-tsv variants.tsv --liftover-chain hg19ToHg38.over.chain.gz --target-fasta hg38.fa --output-parquet alpha.parquet --failures-tsv failures.tsv
```

The default GRCh37 conversion checks the target reference and records a mapping audit. The query window spans 131,072 bases. Eleven assay groups contribute 38 summaries each. Inspect the failure report before projecting the 418 features. Changes in upstream models or API versions may affect regenerated values.
