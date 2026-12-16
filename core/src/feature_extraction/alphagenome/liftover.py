"""Strict hg19-to-hg38 variant conversion for AlphaGenome queries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


def _reverse_complement(seq: str) -> str:
    return seq.upper().translate(str.maketrans("ACGTN", "TGCAN"))[::-1]


def _chrom(value: Any) -> str:
    text = str(value)
    return text if text.lower().startswith("chr") else f"chr{text}"


def _original_variant_id(row: dict[str, Any]) -> str:
    chrom = str(row.get("CHROM") or row.get("chr") or "").replace("chr", "")
    pos = row.get("POS") or row.get("pos") or ""
    ref = str(row.get("REF") or row.get("ref") or "").upper()
    alt = str(row.get("ALT") or row.get("alt") or "").upper()
    return str(row.get("variant_id") or f"{chrom}:{pos}:{ref}>{alt}")


@dataclass
class Hg19ToHg38Converter:
    chain_path: str
    hg38_fasta_path: str

    def __post_init__(self) -> None:
        try:
            from pyliftover import LiftOver
            from pyfaidx import Fasta
        except ImportError as exc:
            raise ImportError(
                "hg19->hg38 conversion requires pyliftover and pyfaidx"
            ) from exc
        self._lo = LiftOver(self.chain_path)
        self._fasta = Fasta(self.hg38_fasta_path, as_raw=True, sequence_always_upper=True)

    def _fetch(self, chrom: str, start0: int, end0: int) -> str:
        try:
            return str(self._fasta[chrom][start0:end0]).upper()
        except KeyError:
            no_chr = chrom[3:] if chrom.startswith("chr") else chrom
            return str(self._fasta[no_chr][start0:end0]).upper()

    @staticmethod
    def _normalize(pos1: int, ref: str, alt: str, fetch_prev) -> tuple[int, str, str]:
        ref, alt = ref.upper(), alt.upper()
        while len(ref) > 1 and len(alt) > 1 and ref[-1] == alt[-1]:
            ref, alt = ref[:-1], alt[:-1]
        while len(ref) > 1 and len(alt) > 1 and ref[0] == alt[0]:
            ref, alt, pos1 = ref[1:], alt[1:], pos1 + 1
        while len(ref) != len(alt) and pos1 > 1 and ref[-1] == alt[-1]:
            prev = fetch_prev(pos1 - 2, pos1 - 1)
            if len(prev) != 1:
                break
            ref, alt, pos1 = prev + ref[:-1], prev + alt[:-1], pos1 - 1
        return pos1, ref, alt

    def convert(self, row: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        original_id = _original_variant_id(row)
        source_chrom = _chrom(row.get("CHROM") or row.get("chr"))
        source_pos = int(row.get("POS") or row.get("pos"))
        source_ref = str(row.get("REF") or row.get("ref")).upper()
        source_alt = str(row.get("ALT") or row.get("alt")).upper()
        audit = {
            "variant_id": original_id, "source_build": "hg19",
            "source_chrom": source_chrom, "source_pos": source_pos,
            "source_ref": source_ref, "source_alt": source_alt,
            "target_build": "hg38", "target_chrom": "", "target_pos": "",
            "target_ref": "", "target_alt": "", "strand": "",
            "status": "failed", "reason": "",
        }
        try:
            start_hits = self._lo.convert_coordinate(source_chrom, source_pos - 1)
            end_hits = self._lo.convert_coordinate(source_chrom, source_pos + len(source_ref) - 2)
            compatible = [
                (a, b) for a in start_hits for b in end_hits
                if a[0] == b[0] and a[2] == b[2]
                and abs(int(b[1]) - int(a[1])) == len(source_ref) - 1
            ]
            if len(compatible) != 1:
                audit["reason"] = f"expected_one_contiguous_mapping_got_{len(compatible)}"
                return None, audit
            left, right = compatible[0]
            target_chrom, strand = str(left[0]), str(left[2])
            target_pos = min(int(left[1]), int(right[1])) + 1
            target_ref, target_alt = source_ref, source_alt
            if strand == "-":
                target_ref = _reverse_complement(target_ref)
                target_alt = _reverse_complement(target_alt)
            observed = self._fetch(target_chrom, target_pos - 1, target_pos - 1 + len(target_ref))
            if observed != target_ref:
                audit.update(target_chrom=target_chrom, target_pos=target_pos, target_ref=observed, target_alt=target_alt, strand=strand)
                audit["reason"] = f"hg38_ref_mismatch_expected_{target_ref}_observed_{observed}"
                return None, audit
            target_pos, target_ref, target_alt = self._normalize(
                target_pos, target_ref, target_alt,
                lambda start, end: self._fetch(target_chrom, start, end),
            )
            converted = dict(row)
            converted.update(variant_id=original_id, CHROM=target_chrom.replace("chr", ""), POS=target_pos, REF=target_ref, ALT=target_alt)
            audit.update(target_chrom=target_chrom, target_pos=target_pos, target_ref=target_ref, target_alt=target_alt, strand=strand, status="ok", reason="")
            return converted, audit
        except Exception as exc:
            audit["reason"] = f"conversion_error:{type(exc).__name__}:{exc}"
            return None, audit
