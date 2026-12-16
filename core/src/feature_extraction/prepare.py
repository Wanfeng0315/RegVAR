"""Align existing annotations to a GRCh37 variant table and apply the RegVAR schema."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from src.paths import DATA
from src.training.feature_contract import validate_columns


def read_table(path):
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, sep="\t", float_precision="round_trip")


def identifiers(frame):
    chrom = frame.chr.astype(str).str.removeprefix("chr")
    return chrom + ":" + frame.pos.astype(str) + ":" + frame.ref + ">" + frame.alt


def project(paths, block, ids, columns, allow_missing=False):
    tables = []
    for path in paths:
        frame = read_table(path)
        keys = frame.variant_id if "variant_id" in frame else identifiers(frame)
        frame.index = pd.Index(keys.astype(str), name="variant_id")
        if not frame.index.is_unique or frame.index.difference(ids).size:
            raise ValueError(f"{path} has duplicate or unexpected variant IDs")
        missing = ids.difference(frame.index)
        if len(missing):
            if not allow_missing or len(missing) == len(ids):
                raise ValueError(f"{path} lacks {len(missing)} requested variants")
            print(f"Using missing values for {len(missing)} AlphaGenome rows")
        rename = {}
        for name in columns:
            short = name.removeprefix(block + ":")
            if name in frame:
                rename[name] = name
            elif short in frame:
                rename[short] = name
        tables.append(frame.loc[:, list(rename)].rename(columns=rename).reindex(ids))
    joined = pd.concat(tables, axis=1, verify_integrity=True)
    absent = set(columns).difference(joined.columns)
    if absent:
        raise ValueError(f"{block} lacks {len(absent)} features, including {sorted(absent)[:3]}")
    out = joined.loc[:, columns].astype("float64" if block == "score" else "float32")
    validate_columns(block, out.columns)
    return out.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", type=Path, required=True, help="GRCh37 TSV in Evo2 row order")
    parser.add_argument("--evo2", type=Path, required=True, help="Final encoder N x 4096 NPY")
    parser.add_argument("--alphagenome", type=Path, required=True)
    parser.add_argument("--omics", type=Path, required=True)
    parser.add_argument("--score", type=Path, nargs="+", required=True,
                        help="One merged table or separate phyloP, phastCons, GERP and SiPhy tables")
    parser.add_argument("--allow-missing-alpha", action="store_true",
                        help="Treat verified mapping failures as missing AlphaGenome rows")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--feature-root", type=Path, required=True, help="A new feature directory")
    args = parser.parse_args()
    if not args.dataset or args.dataset in (".", "..") or Path(args.dataset).name != args.dataset:
        parser.error("Provide a simple dataset name")
    if args.feature_root.exists():
        parser.error("Use a new feature root to avoid changing existing data")
    frame = read_table(args.variants)
    keep = ["chr", "pos", "ref", "alt"] + (["label"] if "label" in frame else [])
    if frame.empty or frame[keep].isna().any().any():
        parser.error("A complete variant table is required")
    samples = frame[keep].copy()
    samples["chr"] = samples.chr.astype(str).str.removeprefix("chr")
    samples["locus_group"] = samples.chr + ":" + samples.pos.astype(str)
    samples.insert(0, "variant_id", identifiers(samples))
    samples.insert(0, "dataset", args.dataset)
    samples.insert(0, "row_index", np.arange(len(samples)))
    ids = pd.Index(samples.variant_id, name="variant_id")
    if not ids.is_unique:
        parser.error("Duplicate variants")
    matrix = np.load(args.evo2, allow_pickle=False)
    if matrix.shape != (len(samples), 4096) or not np.isfinite(matrix).all():
        parser.error("Expected finite N x 4096 Evo2 features in the order of the input variants")
    base = DATA / "finalfea"
    schema = read_table(base / "schema/feature_schema.tsv")
    blocks = {}
    for block, paths in [("score", args.score), ("alphagenome", [args.alphagenome]),
                         ("omics", [args.omics])]:
        columns = schema.loc[schema.modality.eq(block), "column"].tolist()
        blocks[block] = project(paths, block, ids, columns,
                                allow_missing=block == "alphagenome" and args.allow_missing_alpha)
    out = args.feature_root / args.dataset
    out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    manifest.update(datasets=[args.dataset], train_tag=None)
    (args.feature_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    shutil.copytree(base / "schema", args.feature_root / "schema")
    samples.to_csv(out / "samples.tsv", sep="\t", index=False)
    np.save(out / "evo2.npy", matrix.astype(np.float32), allow_pickle=False)
    for name, table in blocks.items():
        table.to_parquet(out / (name + ".parquet"), index=False)
    print(f"Prepared {len(samples)} rows in {out}")


if __name__ == "__main__":
    main()
