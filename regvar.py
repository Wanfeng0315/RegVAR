"""Score noncoding variants, verify the release or train RegVAR."""
import argparse
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "4"

import core  # Register the src.* modules used by the fitted model.
from src.paths import DATA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    score = sub.add_parser("predict", help="Score a directory of prepared features")
    score.add_argument("--dataset", required=True, help="Folder name, e.g. demo or val_ClinGen_info")
    score.add_argument("--feature-root", type=Path, default=DATA / "finalfea")
    score.add_argument("--model", type=Path, help="Optional trusted RegVAR joblib file")
    score.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    score.add_argument("--output", type=Path, required=True, help="New TSV file")
    sub.add_parser("test", help="Check the packaged model on synthetic input, offline")
    sub.add_parser("verify", help="Verify the study data and replay all ten external test cohorts")
    fit = sub.add_parser("train", help="Fit the experts and fusion model from training inputs")
    fit.add_argument("--fold-dir", type=Path, required=True, help="Directory with five held-out encoder matrices")
    fit.add_argument("--output", type=Path, required=True, help="New trained model file")
    args = parser.parse_args()
    if args.command in ("test", "verify"):
        from src.checks import test, verify
        test()
        if args.command == "verify":
            verify()
    elif args.command == "train":
        from src.training.train import train
        train(args.fold_dir, args.output)
    else:
        from src.production.predict import load_model, predict_dataset
        if args.output.exists():
            parser.error(f"Choose a new output path. {args.output} already exists.")
        bundle, model, device = load_model(args.model, args.device)
        result = predict_dataset(bundle, model, device, args.feature_root, args.dataset)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(args.output, sep="\t", index=False, mode="x", float_format="%.17g")
        print(f"Scored {len(result)} variants. Saved {args.output}")


if __name__ == "__main__":
    main()
