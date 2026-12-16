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

RegVAR ranks noncoding variants for follow-up. It scores each allele independently from sequence changes, predicted regulatory effects and genomic annotations. Higher scores indicate higher priority for experimental investigation. The **RegVAR score** is an uncalibrated fusion logit. It has no probability or PHRED interpretation. Use it for research only.

[![Figure 1. RegVAR curates noncoding variants, prepares sequence, regulatory and omics features, and combines three weighted branches with a separate conservation term.](images/Fig1.png)](images/Fig1.png)

**Figure 1. Overview of RegVAR.** (a) Data collection and variant curation. (b) Feature extraction from Evo2, AlphaGenome, genomic annotations and conservation scores. (c) Variant-specific weighting of the three primary branches and addition of the independent Score5 term.

## Quick start

Run these commands from the repository root in a Python 3.11 environment. The bundled example runs on a CPU without a network connection once dependencies are installed.

```bash
python -m pip install -r requirements.txt
python regvar.py test
python regvar.py predict --dataset demo --output runs/demo.tsv
```

The three [example rows](data/finalfea/demo/samples.tsv) are synthetic, with no clinical or biological interpretation. Compare the output with [expected.tsv](examples/expected.tsv). The test also checks that a score is stable when other rows are reordered, added or removed. Use a fresh output filename for each run.

The fitted model uses scikit-learn 1.7.2. Keep the supplied module layout for deserialization, and load only trusted model files. [SHA-256 digests](weights/SHA256SUMS) cover both weights and the feature contracts.

## Study data

The optional **RegVAR-data.zip** asset holds the training set, ten external test cohorts and the corresponding external RegVAR scores. Download it from the [GitHub Releases](https://github.com/Wanfeng0315/RegVAR/releases) page (subject to the upstream terms in [data/README.md](data/README.md)). Extract it in the repository root so that `data/raw/`, `data/finalfea/` and `output/predictions/` merge with the existing directories. The code archive alone supports the synthetic example.

```bash
python -m zipfile -e RegVAR-data.zip .
python regvar.py predict --dataset val_ClinGen_info --output runs/clingen.tsv
python regvar.py verify
```

The example cohort has 39 variants. The verification command checks [all data files](data/SHA256SUMS), scores 21,456 rows across the ten cohorts and checks allele IDs, labels and scores against the reference outputs. It reports the paper's main SNV results and the strict-intersection macro averages separately. See the [output definitions](output/predictions/README.md).

## Model

The distributed classifier uses seed 42 and 19 fusion epochs. It contains the fitted preprocessing, experts, fixed AlphaGenome transform and fusion parameters.

| Input | Features | Processing |
| --- | ---: | --- |
| Evo2 | 4,096 | Alternate minus reference embedding from adapted Evo2-7B, PCA to 64 dimensions |
| AlphaGenome | 418 | PCA to 32 dimensions plus a fixed splice-site usage signal |
| Omics | 361 | Genomic annotations, PCA to 32 dimensions |
| Score5 | 5 | Separate conservation classifier |

The three primary branches receive per-variant softmax weights. The conservation classifier contributes an additive term outside the gate. All transformations are fixed at inference. The submitted cohort provides no normalization statistics. The [fusion code](core/src/production/dyam.py) and [inference code](core/src/production/predict.py) implement this calculation.

| File | Purpose |
| --- | --- |
| [model.joblib](weights/model.joblib) | RegVAR classifier for prepared features |
| [best_delta.pt](weights/best_delta.pt) | LoRA adapter for optional sequence feature extraction with the separate Evo2-7B base checkpoint |
| [Feature schema](data/finalfea/schema/feature_schema.tsv) | Exact names, order and roles of the four input blocks |

## New variants

Supply a GRCh37 variant table and four aligned feature blocks. Labels are optional for prediction. The [feature preparation guide](core/src/feature_extraction/README.md) covers extraction, projection and scoring. A list of coordinates alone is insufficient. RegVAR requires external genomic annotations and conservation data.

## Training

The [training guide](core/src/training/README.md) describes the nested sequence adaptation, branch fitting and fusion optimizer. The study archive contains the final-encoder inputs. Rebuilding training requires generating five additional fold-specific matrices. The software computes fold assignments and out-of-fold expert predictions locally. No saved fold matrices or intermediate predictions are distributed.

## Scope and attribution

The study used internal validation AP to select encoder checkpoints. External test results informed model-version and evaluation-scope decisions. ClinVar T2, T3 and T5 are nested cohorts. Interpret the reported performance in that context.

Please cite the accompanying RegVAR study and the upstream resources used in your analysis. [Data sources and terms](data/README.md) describe the sources and intended use. Third-party terms continue to apply. This repository includes no Evo2 base weights, AlphaGenome model weights or API credentials.
