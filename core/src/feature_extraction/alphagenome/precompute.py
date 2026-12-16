"""CLI tool to precompute AlphaGenome feature tables."""
import argparse
import csv
import os
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

try:
    from .client import AlphaGenomeBatchScorer
    from .liftover import Hg19ToHg38Converter
except ImportError:
    from client import AlphaGenomeBatchScorer
    from liftover import Hg19ToHg38Converter

SUPPORTED_SEQUENCE_LENGTHS = [2048, 16384, 131072, 524288, 1048576]
RESOURCE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resources")
DEFAULT_LIFTOVER_CHAIN = os.path.join(RESOURCE_DIR, "hg19ToHg38.over.chain.gz")
DEFAULT_HG38_FASTA = str(Path(__file__).resolve().parents[4] / "data/reference/genome/hg38.fa")
AG_ASSAY_GROUPS = {
    "expression": ("rna_seq", "cage", "procap"),
    "rna_seq": ("rna_seq",),
    "cage": ("cage",),
    "procap": ("procap",),
    "chromatin": ("dnase", "atac", "chip_histone", "chip_tf"),
    "dnase": ("dnase",),
    "atac": ("atac",),
    "chip_histone": ("chip_histone",),
    "chip_tf": ("chip_tf",),
    "splice": ("splice_sites", "splice_junctions", "splice_site_usage"),
    "splice_sites": ("splice_sites",),
    "splice_junctions": ("splice_junctions",),
    "splice_site_usage": ("splice_site_usage",),
    "contact": ("contact_maps",),
    "contact_maps": ("contact_maps",),
}


def load_tsv_chunks(filepath: str, chunk_size: int = 1000):
    for chunk in pd.read_csv(filepath, sep="\t", chunksize=chunk_size):
        yield chunk


def _normalize_assays(scorers: List[str]) -> List[str]:
    return [str(s).strip().lower() for s in (scorers or [])]


def _split_feature_mode(mode: str) -> set[str]:
    mode = str(mode or "all").strip().lower()
    for sep in ["+", ",", "|", ";"]:
        mode = mode.replace(sep, " ")
    return {x for x in mode.split() if x}


def _filter_feature_columns(columns: List[str], mode: str) -> List[str]:
    tokens = _split_feature_mode(mode)
    if not tokens or tokens == {"all"}:
        return list(columns)

    filters = []
    state_tokens = tokens & {"ref", "alt", "delta", "delta_alt"}
    if state_tokens:
        include_ref = "ref" in state_tokens
        include_alt = "alt" in state_tokens or "delta_alt" in state_tokens
        include_delta = "delta" in state_tokens or "delta_alt" in state_tokens
        filters.append(
            lambda c: (include_ref and "_ref_" in c)
            or (include_alt and "_alt_" in c)
            or (include_delta and "_delta_" in c)
        )
    if "global" in tokens:
        filters.append(lambda c: "_global_" in c)
    if "center" in tokens or "local" in tokens:
        filters.append(lambda c: "_local_" in c)
    if "abs" in tokens:
        filters.append(lambda c: "_abs_" in c)
    if "direction" in tokens:
        filters.append(lambda c: c.endswith("_pos_frac") or c.endswith("_neg_frac") or c.endswith("_nonzero_frac"))

    assay_tokens = set()
    for token, assays in AG_ASSAY_GROUPS.items():
        if token in tokens:
            assay_tokens.update(assays)
    if assay_tokens:
        filters.append(lambda c: any(c.startswith(f"{assay}_") for assay in assay_tokens))

    if not filters:
        return list(columns)
    return [c for c in columns if all(fn(c) for fn in filters)]


def _summary_columns_basic(assays: List[str], include_counts: bool = False) -> List[str]:
    cols: List[str] = []
    for assay in assays:
        cols.extend(
            [
                f"{assay}_ref_mean",
                f"{assay}_ref_max",
                f"{assay}_ref_std",
                f"{assay}_alt_mean",
                f"{assay}_alt_max",
                f"{assay}_alt_std",
                f"{assay}_delta_mean",
                f"{assay}_delta_max",
                f"{assay}_delta_std",
            ]
        )
        if include_counts:
            cols.extend(
                [
                    f"{assay}_ref_count",
                    f"{assay}_alt_count",
                    f"{assay}_delta_count",
                ]
            )
    return cols


def _profile_stat_columns(prefix: str, include_abs: bool = False, include_sign: bool = False) -> List[str]:
    cols = [
        f"{prefix}_mean",
        f"{prefix}_max",
        f"{prefix}_std",
        f"{prefix}_min",
        f"{prefix}_q25",
        f"{prefix}_q50",
        f"{prefix}_q75",
    ]
    if include_abs:
        cols.extend([f"{prefix}_abs_mean", f"{prefix}_abs_max"])
    if include_sign:
        cols.extend([f"{prefix}_pos_frac", f"{prefix}_neg_frac", f"{prefix}_nonzero_frac"])
    return cols


def _summary_columns_rich(assays: List[str]) -> List[str]:
    cols: List[str] = []
    for assay in assays:
        cols.extend(_profile_stat_columns(f"{assay}_ref_global"))
        cols.extend(_profile_stat_columns(f"{assay}_alt_global"))
        cols.extend(_profile_stat_columns(f"{assay}_delta_global", include_abs=True, include_sign=True))
        cols.extend(_profile_stat_columns(f"{assay}_delta_local", include_abs=True, include_sign=True))
    return cols


def _feature_columns(
    assays: List[str],
    include_summary: bool = True,
    include_counts: bool = False,
    summary_profile: str = "rich",
    window_fracs: Optional[List[float]] = None,
) -> List[str]:
    cols: List[str] = []
    if include_summary:
        if str(summary_profile).strip().lower() == "basic":
            cols.extend(_summary_columns_basic(assays, include_counts=include_counts))
        else:
            cols.extend(_summary_columns_rich(assays))
    return cols


def _is_count_col(col: str) -> bool:
    return col.endswith("_count")


def _safe_int(x: Any) -> Optional[int]:
    if x is None:
        return None
    if isinstance(x, (int, np.integer)):
        return int(x)
    try:
        s = str(x)
        if s.isdigit() or (s.startswith("-") and s[1:].isdigit()):
            return int(s)
    except Exception:
        return None
    return None


def _make_variant_id(payload: Dict[str, Any]) -> str:
    chrom = payload.get("CHROM") or payload.get("chr") or ""
    pos = payload.get("POS") or payload.get("pos") or ""
    ref = payload.get("REF") or payload.get("ref") or ""
    alt = payload.get("ALT") or payload.get("alt") or ""
    return f"{chrom}:{pos}:{ref}>{alt}"


def _arrow_schema(feature_cols: List[str]) -> pa.Schema:
    fields = [
        pa.field("variant_id", pa.string()),
        pa.field("CHROM", pa.string()),
        pa.field("POS", pa.int64()),
        pa.field("REF", pa.string()),
        pa.field("ALT", pa.string()),
    ]
    for col in feature_cols:
        if _is_count_col(col):
            fields.append(pa.field(col, pa.int64()))
        else:
            fields.append(pa.field(col, pa.float32()))
    return pa.schema(fields)


def _payload_to_row(
    payload: Dict[str, Any],
    feature_cols: List[str],
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    if not payload:
        return None, None
    if "error" in payload:
        failure = {
            "variant_id": payload.get("variant_id") or _make_variant_id(payload),
            "CHROM": str(payload.get("CHROM") or payload.get("chr") or ""),
            "POS": payload.get("POS") or payload.get("pos"),
            "REF": payload.get("REF") or payload.get("ref"),
            "ALT": payload.get("ALT") or payload.get("alt"),
            "error": payload.get("error"),
        }
        return None, failure

    row: Dict[str, Any] = {
        "variant_id": payload.get("variant_id") or _make_variant_id(payload),
        "CHROM": str(payload.get("CHROM") or payload.get("chr") or ""),
        "POS": _safe_int(payload.get("POS") or payload.get("pos")),
        "REF": payload.get("REF") or payload.get("ref"),
        "ALT": payload.get("ALT") or payload.get("alt"),
    }

    for col in feature_cols:
        v = payload.get(col)
        if v is None:
            if _is_count_col(col):
                row[col] = 0
            else:
                row[col] = np.nan
        else:
            row[col] = int(v) if _is_count_col(col) else float(v)
    return row, None


def main():
    parser = argparse.ArgumentParser(description="Precompute AlphaGenome features")
    parser.add_argument("--input-tsv", required=True)
    parser.add_argument("--output-parquet", default="alphagenome_features.parquet")
    parser.add_argument("--failures-tsv", default="failures.tsv")
    parser.add_argument("--input-genome-build", choices=["hg19", "hg38"], default="hg19")
    parser.add_argument(
        "--liftover-chain",
        default=DEFAULT_LIFTOVER_CHAIN,
        help=f"hg19-to-hg38 chain (default: {DEFAULT_LIFTOVER_CHAIN})",
    )
    parser.add_argument(
        "--target-fasta",
        default=DEFAULT_HG38_FASTA,
        help=f"indexed hg38 FASTA (default: {DEFAULT_HG38_FASTA})",
    )
    parser.add_argument("--mapping-tsv", default=None, help="hg19-to-hg38 audit table; defaults beside output parquet")
    parser.add_argument("--mapping-only", action="store_true", help="Validate/write hg38 mappings without calling AlphaGenome")
    parser.add_argument("--organism", default="HOMO_SAPIENS")
    parser.add_argument("--sequence-length", type=int, default=131072, choices=SUPPORTED_SEQUENCE_LENGTHS)
    parser.add_argument("--scorers", nargs="+", default=["ATAC", "CAGE", "DNASE", "RNA_SEQ", "CHIP_HISTONE", "CHIP_TF", "SPLICE_SITES", "SPLICE_SITE_USAGE", "SPLICE_JUNCTIONS", "CONTACT_MAPS", "PROCAP"])
    parser.add_argument("--cache-dir", default="ag_cache")
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--max-pending-futures", type=int, default=0)
    parser.add_argument("--rate-limit", type=float, default=2.0)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--chunk-size", type=int, default=100)
    parser.add_argument("--write-batch-size", type=int, default=64)
    parser.add_argument("--max-scorers-per-request", type=int, default=2)
    parser.add_argument(
        "--heavy-scorers",
        nargs="+",
        default=["CONTACT_MAPS", "CHIP_HISTONE", "CHIP_TF", "SPLICE_JUNCTIONS", "SPLICE_SITE_USAGE"],
    )
    parser.add_argument("--heavy-max-in-flight", type=int, default=1)
    parser.add_argument("--include-summary", action="store_true", default=True)
    parser.add_argument("--no-include-summary", dest="include_summary", action="store_false")
    parser.add_argument("--include-counts", action="store_true", default=False)
    parser.add_argument("--summary-profile", choices=["basic", "rich"], default="rich")
    parser.add_argument("--local-window-bp", type=int, default=1024)
    parser.add_argument("--contact-radius-bins", type=int, default=1, help="1 gives a 3x3 local contact-map submatrix")
    parser.add_argument("--nonzero-abs-epsilon", type=float, default=1e-6)
    parser.add_argument("--nonzero-rel-epsilon", type=float, default=1e-4)
    parser.add_argument(
        "--feature-mode",
        default="all",
        help="Column subset to write, e.g. 'chromatin delta'. Requested scorers still control API outputs.",
    )
    args = parser.parse_args()

    converter = None
    mapping_path = args.mapping_tsv or f"{os.path.splitext(args.output_parquet)[0]}_hg19_to_hg38.tsv"
    targets = [] if args.mapping_only else [args.output_parquet, args.failures_tsv]
    if args.input_genome_build == "hg19":
        targets.append(mapping_path)
    if len({Path(path).resolve() for path in targets}) != len(targets):
        parser.error("Use distinct output paths")
    for path in targets:
        if Path(path).exists():
            parser.error(f"Choose a new output path. {path} already exists.")
    if args.input_genome_build == "hg19":
        if not os.path.isfile(args.liftover_chain):
            parser.error(f"liftover chain not found: {args.liftover_chain}")
        if not os.path.isfile(args.target_fasta):
            parser.error(f"hg38 FASTA not found: {args.target_fasta}")
        converter = Hg19ToHg38Converter(args.liftover_chain, args.target_fasta)
    elif args.mapping_only:
        parser.error("--mapping-only is only meaningful with --input-genome-build hg19")

    mapping_fields = [
        "variant_id", "source_build", "source_chrom", "source_pos", "source_ref", "source_alt",
        "target_build", "target_chrom", "target_pos", "target_ref", "target_alt", "strand", "status", "reason",
    ]
    if args.mapping_only:
        os.makedirs(os.path.dirname(mapping_path) or ".", exist_ok=True)
        ok = failed = 0
        with open(mapping_path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=mapping_fields, delimiter="\t")
            writer.writeheader()
            for chunk in load_tsv_chunks(args.input_tsv, args.chunk_size):
                for source_row in chunk.to_dict("records"):
                    _, audit = converter.convert(source_row)
                    writer.writerow(audit)
                    ok += audit["status"] == "ok"
                    failed += audit["status"] != "ok"
        print(f"[LiftOver] mapping-only ok={ok} failed={failed} audit={mapping_path}")
        return

    api_key = os.environ.get("ALPHAGENOME_API_KEY")
    if not api_key:
        parser.error("Set ALPHAGENOME_API_KEY in your environment")

    scorer = AlphaGenomeBatchScorer(
        api_key=api_key,
        organism=args.organism,
        seq_len=args.sequence_length,
        scorers=args.scorers,
        cache_dir=args.cache_dir,
        max_workers=args.max_workers,
        max_pending_futures=args.max_pending_futures,
        rate_limit=args.rate_limit,
        max_retries=args.max_retries,
        max_scorers_per_request=args.max_scorers_per_request,
        heavy_scorers=args.heavy_scorers,
        heavy_max_in_flight=args.heavy_max_in_flight,
        include_summary=args.include_summary,
        summary_profile=args.summary_profile,
        local_window_bp=args.local_window_bp,
        contact_radius_bins=args.contact_radius_bins,
        nonzero_abs_epsilon=args.nonzero_abs_epsilon,
        nonzero_rel_epsilon=args.nonzero_rel_epsilon,
    )

    out_dir = os.path.dirname(args.output_parquet)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fail_dir = os.path.dirname(args.failures_tsv)
    if fail_dir:
        os.makedirs(fail_dir, exist_ok=True)

    assays = _normalize_assays(args.scorers)
    feature_cols = _feature_columns(
        assays,
        include_summary=args.include_summary,
        include_counts=args.include_counts,
        summary_profile=args.summary_profile,
    )
    # The rich-v3 schema is deliberately fixed at 38 features per assay and
    # never computes counts. Counts describe tensor shape, not regulatory signal.
    if args.summary_profile == "rich" or not args.include_counts:
        feature_cols = [col for col in feature_cols if not _is_count_col(col)]
    feature_cols = _filter_feature_columns(feature_cols, args.feature_mode)
    if not feature_cols:
        raise ValueError(f"No AlphaGenome feature columns selected by --feature-mode {args.feature_mode!r}")
    schema = _arrow_schema(feature_cols)

    successes = 0
    failures = 0
    batch_rows: List[Dict[str, Any]] = []

    mapping_handle = None
    mapping_writer = None
    if converter is not None:
        os.makedirs(os.path.dirname(mapping_path) or ".", exist_ok=True)
        mapping_handle = open(mapping_path, "w", encoding="utf-8", newline="")
        mapping_writer = csv.DictWriter(mapping_handle, fieldnames=mapping_fields, delimiter="\t")
        mapping_writer.writeheader()

    with open(args.failures_tsv, "w", encoding="utf-8", newline="") as f_fail:
        fail_writer = csv.DictWriter(
            f_fail,
            fieldnames=["variant_id", "CHROM", "POS", "REF", "ALT", "error"],
            delimiter="\t",
        )
        fail_writer.writeheader()

        with pq.ParquetWriter(args.output_parquet, schema=schema, compression="snappy") as writer:
            for i, chunk in enumerate(load_tsv_chunks(args.input_tsv, args.chunk_size)):
                print(f"Processing chunk {i+1}")
                rows = []
                for source_row in chunk.to_dict("records"):
                    if converter is None:
                        rows.append(source_row)
                        continue
                    converted, audit = converter.convert(source_row)
                    mapping_writer.writerow(audit)
                    if converted is None:
                        fail_writer.writerow({
                            "variant_id": audit["variant_id"], "CHROM": audit["source_chrom"],
                            "POS": audit["source_pos"], "REF": audit["source_ref"], "ALT": audit["source_alt"],
                            "error": f"hg19_to_hg38:{audit['reason']}",
                        })
                        failures += 1
                    else:
                        rows.append(converted)
                for _, payload in scorer.score_many_iter(rows):
                    row, failure = _payload_to_row(
                        payload,
                        feature_cols,
                    )
                    if failure is not None:
                        fail_writer.writerow(failure)
                        failures += 1
                        continue
                    if row is None:
                        continue
                    batch_rows.append(row)
                    successes += 1
                    if len(batch_rows) >= args.write_batch_size:
                        table = pa.Table.from_pylist(batch_rows, schema=schema)
                        writer.write_table(table)
                        batch_rows.clear()
            if batch_rows:
                table = pa.Table.from_pylist(batch_rows, schema=schema)
                writer.write_table(table)
                batch_rows.clear()

    if mapping_handle is not None:
        mapping_handle.close()

    print(f"[AG] saved {successes} rows to {args.output_parquet}")
    print(f"[AG] saved {failures} failures to {args.failures_tsv}")
    print("Feature precomputation completed!")


if __name__ == "__main__":
    main()
