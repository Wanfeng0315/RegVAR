# Training RegVAR

RegVAR can be used directly for inference with `weights/model.joblib`. To retrain from scratch on `data/finalfea/train_info/`, follow the two steps below.

## 1. Nested Five-Fold Evo 2 LoRA Fine-Tuning (GPU)

[splits.py](splits.py) builds five locus-grouped stratified folds (`seed=42`) so alternative alleles at the same genomic coordinate remain in the same fold. For each outer fold `0..4`, fine-tune a rank-8 LoRA adapter on `blocks.28` of Evo 2-7B and extract the `(7508, 4096)` sequence matrix for `train_seq.tsv`:

```bash
set -e
BASE=/path/to/evo2_7b.pt
for i in 0 1 2 3 4; do
    python -m core.src.feature_extraction.evo fit --base "$BASE" --run "fold_$i" --out-dir "runs/fold_$i"
    python -m core.src.feature_extraction.evo extract --base "$BASE" --delta "runs/fold_$i/best_delta.pt" --pairs data/raw/train_info/train_seq.tsv --output "runs/folds/fold_$i.npy"
done
```

To train the final inference adapter on the full training set, run `--run final`.

## 2. Fit Branch Predictors and Adaptive Fusion

With `fold_0.npy` through `fold_4.npy` in `runs/folds/`, fit the branch predictors (PCA + L2 logistic regression) and the 15-parameter adaptive fusion layer (AdamW, lr `0.003`, weight decay `0.01`, batch size `512`, 19 epochs):

```bash
python regvar.py train --fold-dir runs/folds --output runs/refit.joblib
python regvar.py predict --dataset val_ClinGen_info --model runs/refit.joblib --output runs/refit-clingen.tsv
```
