"""Offline checks for the example, fitted model and optional study data."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.paths import DATA, ROOT
from src.production import predict


def check_files(manifest: Path):
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        path = ROOT / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing {name}. Check the code and data package locations.")
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != digest:
            raise ValueError(f"Checksum mismatch for {name}")


def check_scores(predicted, reference):
    pd.testing.assert_series_equal(predicted.variant_id, reference.variant_id)
    if "label" in reference:
        pd.testing.assert_series_equal(predicted.label, reference.label)
    np.testing.assert_allclose(predicted.RegVAR, reference.RegVAR, rtol=0, atol=2e-6)
    return float((predicted.RegVAR - reference.RegVAR).abs().max())


def test():
    check_files(ROOT / "weights/SHA256SUMS")
    bundle, model, device = predict.load_model(device="cpu")
    dataset, matrices = predict.load_inputs(bundle, DATA / "finalfea", "demo")
    reference = pd.read_csv(ROOT / "examples/expected.tsv", sep="\t", float_precision="round_trip")
    result = predict.predict_dataset(bundle, model, device, DATA / "finalfea", "demo")
    check_scores(result, reference)
    for ix in ([2, 1, 0], [1], [0, 2, 2, 1]):
        inputs = predict.expert_inputs(bundle, dataset.features.iloc[ix],
                                       {k: v[ix] for k, v in matrices.items()})
        scores = predict.predict_inputs(model, inputs, device)
        np.testing.assert_allclose(scores, reference.RegVAR.iloc[ix], rtol=0, atol=1e-5)
    print("PASS  RegVAR weights, synthetic features and row-wise scoring")


def metrics(frame):
    return roc_auc_score(frame.label, frame.RegVAR), average_precision_score(frame.label, frame.RegVAR)


def verify():
    check_files(DATA / "SHA256SUMS")
    bundle, model, device = predict.load_model(device="cpu")
    datasets = pd.read_csv(DATA / "finalfea/datasets.tsv", sep="\t")
    strict = []
    count = 0
    print("Cohort                All   Main SNVs   Main AUROC    Main AP   Max score error")
    for row in datasets.itertuples():
        tag = row.dataset
        if tag == "train_info":
            continue
        ref = pd.read_csv(ROOT / "output/predictions" / f"{tag}.tsv",
                          sep="\t", float_precision="round_trip")
        actual = predict.predict_dataset(bundle, model, device, DATA / "finalfea", tag)
        if len(actual) != row.rows:
            raise ValueError(f"Unexpected row count for {tag}")
        error = check_scores(actual, ref)
        main = actual[ref.main_snv.eq(1)]
        roc, ap = metrics(main)
        strict.append(metrics(actual[ref.strict_snv.eq(1)]))
        count += len(actual)
        print(f"{tag:21} {len(actual):4} {len(main):11} {roc:12.6f} {ap:10.6f} {error:17.3g}")
    if len(strict) != 10 or count != 21456:
        raise ValueError("Incomplete set of external test cohorts")
    roc, ap = np.mean(strict, axis=0)
    print(f"PASS  {count} cohort rows. Strict macro AUROC {roc:.8f}, AP {ap:.8f}")
