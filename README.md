<p align="center">
  <img src="images/RegVAR-logo.png" alt="RegVAR" width="360">
</p>

<p align="center">
  <strong>Variant-adaptive integration of sequence, regulatory and genomic annotations to prioritize cancer-associated noncoding mutations</strong>
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#study-data">Study data</a> ·
  <a href="#model">Model</a> ·
  <a href="#new-variants">New variants</a> ·
  <a href="#training">Training</a> ·
  <a href="data/README.md">Data sources</a>
</p>

## Overview

RegVAR is a multimodal framework for prioritizing cancer-associated noncoding variants. For each variant independently, it integrates local DNA sequence shifts (LoRA-adapted Evo 2-7B), predicted regulatory effects (AlphaGenome) and regional genomic annotations (Omics) through per-variant adaptive weighting, together with an independent evolutionary conservation branch (Score5), to output a continuous prioritization score (`RegVAR`).

[![Figure 1. Overview of RegVAR.](images/Fig1.png)](images/Fig1.png)

**Figure 1. Overview of RegVAR.** (a) Data collection and variant curation. (b) Multimodal feature extraction from Evo 2, AlphaGenome, genomic annotations and conservation scores. (c) Variant-specific adaptive weighting of the three primary branches and addition of the independent Score5 term.

## Quick start

Run from the repository root in a **Python 3.11** environment (tested with `scikit-learn==1.7.2`):

```bash
python -m pip install -r requirements.txt
python regvar.py test
python regvar.py predict --dataset demo --output runs/demo.tsv
```

`regvar.py test` checks model checksums and verifies predictions on the bundled example (`data/finalfea/demo/`) against [examples/expected.tsv](examples/expected.tsv).

## Study data

Precomputed features, variant tables and reference RegVAR scores for the training set and ten external benchmark cohorts are available in **RegVAR-data.zip** on [GitHub Releases](https://github.com/Wanfeng0315/RegVAR/releases) (cohort summary in [data/README.md](data/README.md)).

Extract the archive in the repository root and run prediction or verification:

```bash
python -m zipfile -e RegVAR-data.zip .
python regvar.py predict --dataset val_ClinGen_info --output runs/clingen.tsv
python regvar.py verify
```

`regvar.py verify` checks file integrity and reproduces RegVAR scores and benchmark metrics across all ten external test cohorts (21,456 variants; output format in [output/predictions/README.md](output/predictions/README.md)).

## Model

| Modality | Dimensions | Processing |
| --- | ---: | --- |
| Evo 2 | 4,096 | Alternate minus reference embedding from LoRA-adapted Evo 2-7B (PCA to 64 dims) |
| AlphaGenome | 418 | Regulatory predictions across transcription, chromatin and splicing (PCA to 32 dims) plus local splice-site-usage change |
| Omics | 361 | Regional epigenomic, regulatory, gene-association and sequence-context annotations (PCA to 32 dims) |
| Score5 | 5 | Independent evolutionary conservation branch (phyloP, phastCons, GERP++ RS, SiPhy omega/pi) |

Each primary branch (`Evo 2`, `AlphaGenome`, `Omics`) produces a branch score and gate logit combined via per-variant Softmax weights, with the `Score5` term added outside gating ([dyam.py](core/src/production/dyam.py), [predict.py](core/src/production/predict.py)).

| File | Description |
| --- | --- |
| [weights/model.joblib](weights/model.joblib) | Trained RegVAR model for prepared features |
| [weights/best_delta.pt](weights/best_delta.pt) | LoRA adapter for Evo 2-7B sequence feature extraction |
| [data/finalfea/schema/feature_schema.tsv](data/finalfea/schema/feature_schema.tsv) | Exact feature names, order and modality mapping |

## New variants

To score custom GRCh37 noncoding variants, align the four feature blocks to the RegVAR schema and run `predict`:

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

See [core/src/feature_extraction/README.md](core/src/feature_extraction/README.md) for Evo 2 and AlphaGenome feature extraction steps.

## Training

See [core/src/training/README.md](core/src/training/README.md) for instructions on nested Evo 2 LoRA fine-tuning, branch fitting and fusion training.

## Citation

If you use RegVAR in your research, please cite the accompanying RegVAR manuscript and the upstream resources used in your analysis ([data/README.md](data/README.md)).
