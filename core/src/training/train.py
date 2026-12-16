"""Fit RegVAR from train_info and independent fold-specific sequence representations."""
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.paths import DATA, ROOT
from src.production import dyam, predict
from src.training.feature_inputs import load_dataset, load_primary_matrix, read_json
from src.training.fusion_utils import select_alpha_expert
from src.training.splits import outer_folds
from src.training.trimodal_architecture import fit_compressed_expert

DIMS = {"evo2": 64, "alphagenome": 32, "omics": 32}


def fit_branches(frame, matrices, labels, columns, score_columns, seed):
    branches = {}
    for name, dim in DIMS.items():
        expert = fit_compressed_expert(matrices[name], labels, n_components=dim,
                                       c_value=.1, seed=seed, iterated_power=4)
        branches[name + "_compressed"] = dict(
            kind="pca", modality=name, columns=columns[name], expert=expert, C=.1)
    anchor, _ = select_alpha_expert(frame, labels, 1)
    transform = predict.fit_anchor_transform(anchor, frame)
    branches["alpha_anchor"] = dict(kind="alpha", expert=anchor, selected=anchor.selected)
    prior = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(C=.3, class_weight="balanced",
                                          max_iter=3000, random_state=seed)),
    ])
    prior.fit(frame.loc[:, score_columns], labels)
    branches["score_prior"] = dict(kind="ridge", columns=score_columns, expert=prior, C=.3)
    return dict(branches={k: branches[k] for k in predict.EXPERTS}, anchor_transform=transform)


def train(fold_dir: Path, output: Path):
    """Each fold matrix has one row per training allele, in train_info order."""
    if output.exists():
        raise FileExistsError(output)
    paths = [fold_dir / f"fold_{i}.npy" for i in range(5)]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"{path} missing. Generate the five encoder matrices first.")
    root = DATA / "finalfea"
    dataset = load_dataset(root, "train_info")
    manifest = read_json(root / "manifest.json")
    features, labels = dataset.features, dataset.labels
    contract = (ROOT / "core/src/production/feature_contract.json").read_bytes()
    score_columns = json.loads(contract)["score_columns"]
    matrices, columns = {}, {}
    for name in DIMS:
        matrices[name], columns[name] = load_primary_matrix(root, dataset, name)
    oof = pd.DataFrame(np.nan, index=features.index, columns=predict.EXPERTS)
    with threadpool_limits(limits=4):
        for fold, fit, held in outer_folds(dataset.samples):
            seq = np.load(paths[fold], mmap_mode="r", allow_pickle=False)
            if seq.shape != matrices["evo2"].shape or seq.dtype != np.float32:
                raise ValueError(f"Invalid fold matrix {paths[fold]}")
            if np.array_equal(seq, matrices["evo2"]):
                raise ValueError("Final supervised features cannot replace a held-out encoder")
            fold_inputs = dict(matrices, evo2=seq)
            subset = {k: v[fit] for k, v in fold_inputs.items()}
            experts = fit_branches(features.iloc[fit], subset, labels[fit],
                                   columns, score_columns, 42 + fold)
            values = predict.expert_inputs(experts, features.iloc[held],
                                           {k: v[held] for k, v in fold_inputs.items()})
            oof.iloc[held] = values[list(predict.EXPERTS)].to_numpy()
            print(f"Fold {fold} scored {len(held)} held-out variants", flush=True)
        if not np.isfinite(oof.to_numpy()).all():
            raise ValueError("Incomplete out-of-fold predictions")
        model, history = dyam.fit(oof.assign(label=labels), seed=42, epochs=19)
        fitted = fit_branches(features, matrices, labels, columns, score_columns, 42)
    fitted.update(release_id="RegVAR", feature_contract_sha256=sha256(contract).hexdigest(),
                  state_dict=model.cpu().state_dict(), seed=42, epochs=19,
                  input_transform="fixed_samplewise",
                  evo2_feature_release=manifest["evo2_feature_release"],
                  score_feature_release=manifest["score_feature_release"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        joblib.dump(fitted, stream, compress=3)
    print(f"Saved {output} (final loss {history[-1]['loss']:.6f})")
