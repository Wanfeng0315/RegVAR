"""Finalfea input schemas and feature-matrix loading for RegVAR."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from src.training.feature_contract import validate_columns, validate_manifest


BLOCK_FILES = {
    "alphagenome": "alphagenome.parquet",
    "omics": "omics.parquet",
    "score": "score.parquet",
}

COMPONENT_PREFIXES = {
    "alphagenome": ("alphagenome:",),
    "evo2": ("evo2:",),
    "variant_cancer_context": ("old_context:",),
    "vep": ("vep:",),
    "regulatory_genomic_annotations": ("omics_v2:",),
    "score": ("score:",),
}

PRIMARY_MODALITIES = ("evo2", "alphagenome", "omics")


@dataclass(frozen=True)
class Dataset:
    tag: str
    samples: pd.DataFrame
    features: pd.DataFrame

    @property
    def labels(self) -> np.ndarray:
        return self.samples["label"].to_numpy(dtype=np.int64)

    @property
    def groups(self) -> np.ndarray:
        return self.samples["locus_group"].astype(str).to_numpy()


def read_json(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def columns_with_prefixes(
    columns: Sequence[str], prefixes: Sequence[str]
) -> list[str]:
    return [
        str(column)
        for column in columns
        if any(str(column).startswith(prefix) for prefix in prefixes)
    ]


def load_dataset(root: Path, tag: str) -> Dataset:
    manifest = read_json(root / "manifest.json")
    validate_manifest(manifest)
    if not tag or tag in (".", "..") or Path(tag).name != tag:
        raise ValueError("Expected a dataset folder name")
    folder = root / tag
    samples_path = folder / "samples.tsv"
    if not samples_path.exists():
        raise FileNotFoundError(f"missing samples file: {samples_path}")

    samples = pd.read_csv(samples_path, sep="\t")
    required = {"variant_id", "locus_group", "ref", "alt"}
    missing = required - set(samples.columns)
    if missing:
        raise ValueError(f"{tag}: samples.tsv is missing columns {sorted(missing)}")
    if samples.empty or samples["variant_id"].isna().any():
        raise ValueError(f"{tag}: empty dataset or missing variant IDs")
    if "row_index" in samples and not np.array_equal(samples.row_index, np.arange(len(samples))):
        raise ValueError(f"{tag}: samples must remain in Evo2 matrix order")
    if samples["variant_id"].duplicated().any():
        raise ValueError(f"{tag}: duplicate variant_id values in samples.tsv")

    variant_ids = pd.Index(samples["variant_id"].astype(str), name="variant_id")
    parts = []
    for block, filename in BLOCK_FILES.items():
        path = folder / filename
        frame = pd.read_parquet(path)
        if "variant_id" not in frame.columns:
            raise ValueError(f"{tag}/{filename}: missing variant_id")
        if frame["variant_id"].duplicated().any():
            raise ValueError(f"{tag}/{filename}: duplicate variant_id values")
        frame = frame.set_index(frame["variant_id"].astype(str)).drop(
            columns="variant_id"
        )
        missing_ids = variant_ids.difference(frame.index)
        extra_ids = frame.index.difference(variant_ids)
        if len(missing_ids) or len(extra_ids):
            raise ValueError(
                f"{tag}/{filename}: sample/feature ID mismatch "
                f"(missing={len(missing_ids)}, extra={len(extra_ids)})"
            )
        frame = frame.reindex(variant_ids)
        frame.columns = frame.columns.astype(str)
        if frame.columns.duplicated().any():
            raise ValueError(f"{tag}/{filename}: duplicate feature columns")
        validate_columns(block, frame.columns)
        if block == "omics" and (root / "manifest.json").exists():
            manifest = read_json(root / "manifest.json")
            schema_path = root / manifest.get("schema", "schema/feature_schema.tsv")
            expected = None
            if schema_path.exists():
                schema = pd.read_csv(schema_path, sep="\t")
                expected = schema.loc[schema.modality.eq("omics"), "column"].tolist()
            validate_omics_columns(frame.columns, manifest["feature_counts"]["omics"], expected)
        parts.append(frame)

    features = pd.concat(parts, axis=1)
    if features.columns.duplicated().any():
        duplicated = features.columns[features.columns.duplicated()].tolist()
        raise ValueError(f"{tag}: duplicate cross-block features: {duplicated[:5]}")
    return Dataset(
        tag=tag,
        samples=samples.reset_index(drop=True),
        features=features.reset_index(drop=True),
    )


def load_primary_matrix(
    root: Path,
    dataset: Dataset,
    modality: str,
    expected_columns: Sequence[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    if modality == "evo2":
        matrix = np.load(root / dataset.tag / "evo2.npy").astype(np.float32)
        columns = [f"evo2:{index}" for index in range(matrix.shape[1])]
        validate_columns("evo2", columns)
    elif modality == "alphagenome":
        columns = columns_with_prefixes(
            dataset.features.columns, COMPONENT_PREFIXES["alphagenome"]
        )
        matrix = dataset.features.loc[:, columns].to_numpy(dtype=np.float32)
    elif modality == "omics":
        prefixes = (
            *COMPONENT_PREFIXES["variant_cancer_context"],
            *COMPONENT_PREFIXES["vep"],
            *COMPONENT_PREFIXES["regulatory_genomic_annotations"],
        )
        columns = columns_with_prefixes(dataset.features.columns, prefixes)
        matrix = dataset.features.loc[:, columns].to_numpy(dtype=np.float32)
    else:
        raise ValueError(f"unsupported primary modality: {modality}")

    if expected_columns is not None:
        expected = list(expected_columns)
        if expected != columns:
            raise ValueError(f'{dataset.tag}/{modality}: feature names/order differ from the fitted model')

    if len(matrix) != len(dataset.samples):
        raise ValueError(
            f"{dataset.tag}/{modality}: rows={len(matrix)} "
            f"but samples={len(dataset.samples)}"
        )
    return matrix, columns


def validate_omics_columns(
    columns: Sequence[str], expected_count: int,
    expected_columns: Sequence[str] | None = None,
) -> None:
    """Require the released Omics schema; no model-time filtering is applied."""

    columns = list(map(str, columns))
    if len(columns) != int(expected_count):
        raise ValueError(
            f"expected {int(expected_count)} released Omics features, "
            f"got {len(columns)}"
        )
    if len(set(columns)) != len(columns):
        raise ValueError("released Omics feature names must be unique")
    if expected_columns is not None and columns != list(expected_columns):
        raise ValueError("Omics column names/order differ from the released feature schema")
