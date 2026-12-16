# Training RegVAR

The supplied classifier runs without training. This guide describes how to regenerate the inputs for a new fit. Use appropriately authorized features and follow [upstream terms](../../../data/README.md). All model-fitting commands use `train_info` only.

## Sequence adaptation

The [split code](splits.py) generates five stratified folds grouped by genomic locus with seed 42. All substitutions at an identical position remain together. Nearby sequence windows can still overlap. For each encoder, exclude the outer holdout and pairs with more than 5% undetermined bases in either sequence. Use the first split of a ten-fold stratified group partition of the eligible rows for internal validation.

The [Evo2 utility](../feature_extraction/evo.py) fits a rank-8 LoRA adapter on block 28 and a linear head on paired embeddings. It chooses the highest internal AP over three epochs. The final encoder is trained separately without an outer holdout. The study's final checkpoint selected epoch one. Only its adapter is needed for feature extraction.

## Rebuild the five training matrices

The study data asset supplies `data/raw/train_info/` and `data/finalfea/train_info/`. For each of the five outer folds, start from the same independent Evo2-7B base checkpoint. Each trained encoder must embed **all 7,508 training rows** so that the branch can fit on one subset and predict its held-out subset in the same representation.

Example for a Bash shell with the optional [GPU environment](../feature_extraction/README.md) and an authorized local checkpoint.

```bash
set -e
BASE=/path/to/evo2_7b.pt
for i in 0 1 2 3 4
do
    python -m core.src.feature_extraction.evo fit --base "$BASE" --run "fold_$i" --out-dir "runs/fold_$i"
    python -m core.src.feature_extraction.evo extract --base "$BASE" --delta "runs/fold_$i/best_delta.pt" --pairs data/raw/train_info/train_seq.tsv --output "runs/folds/fold_$i.npy"
done
```

To fit a separate final encoder, use `--run final` with a fresh output directory. The study features use the released final adapter. Keep the same final encoder for the full-data sequence branch and its inference inputs. Never substitute the final supervised matrix for a held-out encoder.

## Fit the experts and fusion model

```bash
python regvar.py train --fold-dir runs/folds --output runs/refit.joblib
python regvar.py predict --dataset val_ClinGen_info --model runs/refit.joblib --output runs/refit-clingen.tsv
```

The training command expects `fold_0.npy` through `fold_4.npy` in the exact order of the training allele table. Each matrix is float32 with shape (7508, 4096). These intermediate files are generated locally. The optional upstream work requires substantial GPU resources. Hardware and dependency versions can affect the regenerated matrices.

For each training fold, the code fits preprocessing, PCA, logistic classifiers and the AlphaGenome transform on its fitting rows. It uses held-out predictions to train the 15-parameter fusion model in memory. The optimizer is AdamW with weighted binary cross-entropy, a learning rate of 0.003, a batch size of 512 and 19 epochs at seed 42. Deployment experts are fitted on the complete training set. The public training entry point creates a new model and leaves the distributed weights unchanged.
