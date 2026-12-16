"""Training-only splits. All alleles at a locus stay together."""
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def outer_folds(samples):
    if set(samples.label.unique()) != {0, 1} or samples.locus_group.isna().any():
        raise ValueError("Training requires binary labels and nonempty locus groups")
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    for fold, (train, held) in enumerate(cv.split(samples, samples.label, samples.locus_group)):
        if set(samples.locus_group.iloc[train]) & set(samples.locus_group.iloc[held]):
            raise ValueError("Locus overlap across folds")
        yield fold, train, held


def encoder_split(samples, sequences, run):
    """Select an internal validation set after removing the outer fold and high-N pairs."""
    if not samples.label.equals(sequences.label):
        raise ValueError("Sequence labels or row order differ from train_info")
    eligible = np.ones(len(samples), dtype=bool)
    if run != "final":
        held = next(test for i, _, test in outer_folds(samples) if run == f"fold_{i}")
        eligible[held] = False
    for col in ("ref_seq", "alt_seq"):
        seq = sequences[col].str.upper()
        eligible &= (seq.str.count("N") <= seq.str.len() * .05).to_numpy()
    rows = np.flatnonzero(eligible)
    cv = StratifiedGroupKFold(10, shuffle=True, random_state=42)
    fit, dev = next(cv.split(rows, samples.label.iloc[rows], samples.locus_group.iloc[rows]))
    return rows[fit], rows[dev]
