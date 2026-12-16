"""
AlphaGenome Batch Scorer with concurrency, rate limiting, caching and resume capabilities.

This client can export either compact or richer summary statistics per variant.
"""
import os
import json
import hashlib
import time
import threading
import re
import gc
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from typing import List, Dict, Any, Iterable, Iterator, Tuple, Optional, Sequence

import numpy as np
import tqdm

try:
    from alphagenome.models import dna_client as _dna_client  # type: ignore
    from alphagenome.data import genome as _genome  # type: ignore
except ImportError:
    _dna_client = None
    _genome = None


class AlphaGenomeBatchScorer:
    def __init__(
        self,
        api_key: str,
        organism: str = "HOMO_SAPIENS",
        seq_len: int = 131072,
        scorers: List[str] = None,
        cache_dir: str = "ag_cache",
        max_workers: int = 12,
        rate_limit: float = 8.0,
        max_retries: int = 5,
        max_scorers_per_request: int = 0,
        heavy_scorers: Optional[List[str]] = None,
        heavy_max_in_flight: int = 1,
        include_summary: bool = True,
        summary_profile: str = "rich",
        local_window_bp: int = 1024,
        contact_radius_bins: int = 1,
        nonzero_abs_epsilon: float = 1e-6,
        nonzero_rel_epsilon: float = 1e-4,
        max_pending_futures: int = 0,
    ):
        self.api_key = api_key
        self.organism = organism
        self.seq_len = seq_len
        self.scorers = scorers or ["RNA_SEQ"]
        self.cache_dir = cache_dir
        self.max_workers = max_workers
        self.rate_limit = rate_limit
        self.max_retries = max_retries
        self.max_scorers_per_request = max_scorers_per_request
        self.heavy_scorers = set(self._normalize_scorer_name(s) for s in (heavy_scorers or ["CONTACT_MAPS"]))
        self.heavy_max_in_flight = int(heavy_max_in_flight)
        self.include_summary = bool(include_summary)
        self.summary_profile = str(summary_profile).strip().lower()
        self.local_window_bp = int(local_window_bp)
        self.contact_radius_bins = int(contact_radius_bins)
        self.nonzero_abs_epsilon = float(nonzero_abs_epsilon)
        self.nonzero_rel_epsilon = float(nonzero_rel_epsilon)
        self.max_pending_futures = int(max_pending_futures or 0)

        if self.local_window_bp <= 0 or self.local_window_bp % 2:
            raise ValueError("local_window_bp must be a positive even integer")
        if self.contact_radius_bins < 0:
            raise ValueError("contact_radius_bins must be >= 0")

        os.makedirs(self.cache_dir, exist_ok=True)

        if _dna_client is None or _genome is None:
            raise ImportError("Install the AlphaGenome Python client to run API queries.")

        self._dna_client = _dna_client
        self._genome = _genome
        self.client = self._dna_client.create(api_key)

        self._last_request_time = 0.0
        self._lock = threading.Lock()
        self._num_pat = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
        self._heavy_sema = threading.Semaphore(self.heavy_max_in_flight if self.heavy_max_in_flight > 0 else 1)

    # --------------------------- basic helpers ---------------------------
    def _normalize_scorer_name(self, scorer: str) -> str:
        return str(scorer).strip().lower()

    def _is_heavy_scorer(self, scorer: str) -> bool:
        return self._normalize_scorer_name(scorer) in self.heavy_scorers

    def _split_scorers_for_requests(self) -> List[List[str]]:
        groups: List[List[str]] = []
        cur: List[str] = []
        max_n = int(self.max_scorers_per_request or 0)
        for s in (self.scorers or []):
            if self._is_heavy_scorer(s):
                if cur:
                    groups.append(cur)
                    cur = []
                groups.append([s])
                continue
            if max_n > 0 and len(cur) >= max_n:
                groups.append(cur)
                cur = []
            cur.append(s)
        if cur:
            groups.append(cur)
        return groups or [[]]

    def _output_types_for_group(self, scorers_group: List[str]) -> List[Any]:
        output_types: List[Any] = []
        output_enum = getattr(self._dna_client, "OutputType", None)
        if output_enum is None:
            output_enum = getattr(getattr(self._dna_client, "dna_output", object()), "OutputType", None)
        for scorer in scorers_group:
            if output_enum is not None and hasattr(output_enum, scorer):
                output_types.append(getattr(output_enum, scorer))
            elif output_enum is not None and hasattr(output_enum, scorer.upper()):
                output_types.append(getattr(output_enum, scorer.upper()))
            else:
                print(f"Warning: Unknown output type {scorer}")
        return output_types

    def _predict_variant_outputs(self, interval: Any, variant: Any, output_types: List[Any]) -> Any:
        return self.client.predict_variants(
            intervals=[interval],
            variants=[variant],
            requested_outputs=output_types,
            ontology_terms=None,
        )

    def _cache_key(self, row: Dict[str, Any]) -> str:
        chrom = row.get("CHROM") or row.get("chr", "")
        pos = row.get("POS") or row.get("pos", "")
        ref = row.get("REF") or row.get("ref", "")
        alt = row.get("ALT") or row.get("alt", "")
        key_string = (
            f"{chrom}:{pos}:{ref}>{alt}:"
            f"{self.seq_len}:{self.organism}:{sorted(self.scorers)}:"
            f"summary={self.include_summary}:profile={self.summary_profile}:"
            f"local_bp={self.local_window_bp}:contact_radius={self.contact_radius_bins}:"
            f"eps_abs={self.nonzero_abs_epsilon}:eps_rel={self.nonzero_rel_epsilon}:summary_only=v3_418"
        )
        return hashlib.sha1(key_string.encode()).hexdigest()

    def _json_cache_path(self, key: str) -> str:
        return os.path.join(self.cache_dir, f"{key}.json")

    def _build_cache_index(self) -> set:
        cache_index = set()
        if os.path.exists(self.cache_dir):
            for file_name in os.listdir(self.cache_dir):
                if file_name.endswith(".json"):
                    cache_index.add(file_name[:-5])
        return cache_index

    def _from_cache(self, key: str) -> Optional[Dict[str, Any]]:
        cache_file = self._json_cache_path(key)
        if os.path.exists(cache_file):
            with open(cache_file, "r", encoding="utf-8") as f:
                cached_result = json.load(f)
                if cached_result is not None:
                    # Inject diagnosis info
                    cached_result = dict(cached_result)
                    cached_result["_cache_key"] = key
                    cached_result["_source"] = "cache"
                    cached_result["_scorers_signature"] = "|".join(sorted(self.scorers or []))
                return cached_result
        return None

    def _to_cache(self, key: str, payload: Dict[str, Any]) -> None:
        cache_file = self._json_cache_path(key)
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)

    # --------------------------- object access ---------------------------
    def _get_attr_or_key(self, obj: Any, name: str) -> Any:
        if obj is None:
            return None
        if isinstance(obj, dict):
            if name in obj:
                return obj[name]
            if name.lower() in obj:
                return obj[name.lower()]
            if name.upper() in obj:
                return obj[name.upper()]
            return None
        if hasattr(obj, name):
            return getattr(obj, name)
        if hasattr(obj, name.lower()):
            return getattr(obj, name.lower())
        if hasattr(obj, name.upper()):
            return getattr(obj, name.upper())
        return None

    def _flatten_numbers(self, obj: Any) -> np.ndarray:
        if obj is None:
            return np.array([], dtype=np.float32)
        if isinstance(obj, str):
            vals = [float(x) for x in self._num_pat.findall(obj)]
            return np.asarray(vals, dtype=np.float32)
        try:
            arr = np.asarray(obj).ravel()
            if arr.size == 0:
                return np.array([], dtype=np.float32)
            if arr.dtype.kind not in ("i", "u", "f", "b"):
                return np.array([], dtype=np.float32)
            return arr.astype(np.float32, copy=False)
        except Exception:
            return np.array([], dtype=np.float32)


    def _stats_1d(self, arr: np.ndarray) -> Tuple[float, float, float, int]:
        arr = np.asarray(arr) if arr is not None else np.array([], dtype=np.float32)
        if arr.size == 0:
            return 0.0, 0.0, 0.0, 0
        arr = arr.ravel()
        m = np.isfinite(arr)
        cnt = int(m.sum())
        if cnt == 0:
            return 0.0, 0.0, 0.0, 0
        vals = arr[m]
        return float(vals.mean()), float(vals.max()), float(vals.std()), int(vals.size)

    def _finite_vals(self, arr: np.ndarray) -> np.ndarray:
        arr = np.asarray(arr) if arr is not None else np.array([], dtype=np.float32)
        if arr.size == 0:
            return np.array([], dtype=np.float32)
        arr = arr.ravel()
        mask = np.isfinite(arr)
        if not mask.any():
            return np.array([], dtype=np.float32)
        if mask.all():
            return arr.astype(np.float32, copy=False)
        return arr[mask].astype(np.float32, copy=False)

    def _profile_stats(
        self,
        arr: np.ndarray,
        prefix: str,
        include_abs: bool = False,
        include_sign: bool = False,
        epsilon: float = 0.0,
    ) -> Dict[str, Any]:
        vals = self._finite_vals(arr)
        return self._profile_stats_from_finite(vals, prefix, include_abs, include_sign, epsilon)

    def _profile_stats_from_finite(
        self,
        vals: np.ndarray,
        prefix: str,
        include_abs: bool = False,
        include_sign: bool = False,
        epsilon: float = 0.0,
    ) -> Dict[str, Any]:
        """Summarize an already flattened, finite array without rescanning it."""
        if vals.size == 0:
            stats = {
                f"{prefix}_mean": 0.0,
                f"{prefix}_max": 0.0,
                f"{prefix}_std": 0.0,
                f"{prefix}_min": 0.0,
                f"{prefix}_q25": 0.0,
                f"{prefix}_q50": 0.0,
                f"{prefix}_q75": 0.0,
            }
            if include_abs:
                stats[f"{prefix}_abs_mean"] = 0.0
                stats[f"{prefix}_abs_max"] = 0.0
            if include_sign:
                stats[f"{prefix}_pos_frac"] = 0.0
                stats[f"{prefix}_neg_frac"] = 0.0
                stats[f"{prefix}_nonzero_frac"] = 0.0
            return stats

        # One quantile call partitions the array once. The previous three
        # separate calls were a major CPU cost for large AlphaGenome tensors.
        q25, q50, q75 = np.quantile(vals, [0.25, 0.50, 0.75])
        stats = {
            f"{prefix}_mean": float(vals.mean()),
            f"{prefix}_max": float(vals.max()),
            f"{prefix}_std": float(vals.std()),
            f"{prefix}_min": float(vals.min()),
            f"{prefix}_q25": float(q25),
            f"{prefix}_q50": float(q50),
            f"{prefix}_q75": float(q75),
        }
        abs_vals = None
        if include_abs:
            abs_vals = np.abs(vals)
            stats[f"{prefix}_abs_mean"] = float(abs_vals.mean())
            stats[f"{prefix}_abs_max"] = float(abs_vals.max())
        if include_sign:
            eps = max(0.0, float(epsilon))
            stats[f"{prefix}_pos_frac"] = float((vals > eps).mean())
            stats[f"{prefix}_neg_frac"] = float((vals < -eps).mean())
            if abs_vals is None:
                abs_vals = np.abs(vals)
            stats[f"{prefix}_nonzero_frac"] = float((abs_vals > eps).mean())
        return stats

    def _aligned_ref_alt(self, r: np.ndarray, a: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        r = np.asarray(r).ravel()
        a = np.asarray(a).ravel()
        n = min(r.size, a.size)
        if n == 0:
            return np.array([], dtype=np.float32), np.array([], dtype=np.float32)
        return r[:n], a[:n]

    def _get_track(self, section: Any, assay: str) -> Any:
        track = self._get_attr_or_key(section, assay)
        if track is None and isinstance(section, dict):
            track = section.get(self._normalize_scorer_name(assay))
        return track

    def _track_values(self, track: Any) -> np.ndarray:
        if track is None:
            return np.array([], dtype=np.float32)
        values = track.get("values") if isinstance(track, dict) else getattr(track, "values", track)
        try:
            arr = np.asarray(values)
            if arr.dtype.kind not in ("i", "u", "f", "b"):
                return np.array([], dtype=np.float32)
            return arr.astype(np.float32, copy=False)
        except Exception:
            return np.array([], dtype=np.float32)

    def _align_arrays(self, r: np.ndarray, a: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        r, a = np.asarray(r), np.asarray(a)
        if r.ndim != a.ndim or r.ndim == 0:
            return self._aligned_ref_alt(r, a)
        shape = tuple(min(x, y) for x, y in zip(r.shape, a.shape))
        if not shape or any(n == 0 for n in shape):
            return np.array([], dtype=np.float32), np.array([], dtype=np.float32)
        sl = tuple(slice(0, n) for n in shape)
        return r[sl], a[sl]

    def _epsilon_from_finite(self, rv: np.ndarray, av: np.ndarray) -> float:
        scales = [1e-3]
        if rv.size:
            scales.append(float(np.quantile(np.abs(rv), 0.95)))
        if av.size:
            scales.append(float(np.quantile(np.abs(av), 0.95)))
        return max(self.nonzero_abs_epsilon, self.nonzero_rel_epsilon * max(scales))

    def _dense_local_values(self, track: Any, variant_start: int) -> np.ndarray:
        values = self._track_values(track)
        if values.ndim < 2:
            return values
        interval = getattr(track, "interval", None)
        resolution = max(1, int(getattr(track, "resolution", 1) or 1))
        center = ((variant_start - int(interval.start)) // resolution) if interval is not None else values.shape[0] // 2
        half = self.local_window_bp // 2
        left_bp = variant_start - half
        right_bp = variant_start + half
        if interval is not None:
            # Select bins by their genomic centers. This preserves the exact
            # half-open window semantics and gives 8 bins for a 1024-bp ChIP
            # window at 128-bp resolution, regardless of variant alignment.
            origin = int(interval.start) + resolution / 2.0
            start = int(np.ceil((left_bp - origin) / resolution))
            end = int(np.ceil((right_bp - origin) / resolution))
        else:
            half_bins = max(1, int(np.ceil(half / resolution)))
            start, end = center - half_bins, center + half_bins
        start, end = max(0, start), min(values.shape[0], end)
        return values[start:end, ...]

    def _contact_local_values(self, track: Any, variant_start: int) -> np.ndarray:
        values = self._track_values(track)
        if values.ndim < 3:
            return self._dense_local_values(track, variant_start)
        interval = getattr(track, "interval", None)
        resolution = max(1, int(getattr(track, "resolution", 1) or 1))
        center = ((variant_start - int(interval.start)) // resolution) if interval is not None else values.shape[0] // 2
        radius = self.contact_radius_bins
        start = max(0, center - radius)
        end = min(values.shape[0], center + radius + 1)
        return values[start:end, start:end, ...]

    def _junction_local_values(self, track: Any, variant_start: int) -> np.ndarray:
        values = self._track_values(track)
        junctions = getattr(track, "junctions", None)
        if junctions is None or values.ndim < 2:
            return values
        half = self.local_window_bp // 2
        left, right = variant_start - half, variant_start + half
        mask = np.asarray([
            (left <= int(j.start) < right) or (left <= int(j.end) < right)
            for j in junctions
        ], dtype=bool)
        n = min(mask.size, values.shape[0])
        return values[:n][mask[:n]]

    def _maybe_extract_single_variant_output(self, result: Any) -> Any:
        if result is None:
            return None
        for attr in ("variant_outputs", "outputs", "predictions", "results"):
            if hasattr(result, attr):
                cand = getattr(result, attr)
                if isinstance(cand, (list, tuple)) and len(cand) > 0:
                    return cand[0]
        if isinstance(result, (list, tuple)) and len(result) > 0:
            return result[0]
        return result

    # --------------------------- summary layer ---------------------------
    def _summarize_variant_output(self, obj: Any, assays: List[str], variant_start: int) -> Optional[Dict[str, Any]]:
        if obj is None:
            return None

        ref = self._get_attr_or_key(obj, "reference")
        alt = self._get_attr_or_key(obj, "alternate") or self._get_attr_or_key(obj, "mutated")
        if ref is None and alt is None and isinstance(obj, dict):
            ref = obj.get("reference")
            alt = obj.get("alternate") or obj.get("mutated")
        if ref is None and alt is None:
            return None

        feats: Dict[str, Any] = {}
        for assay in assays:
            r_track = self._get_track(ref, assay)
            a_track = self._get_track(alt, assay)
            r = self._track_values(r_track)
            a = self._track_values(a_track)
            r_aligned, a_aligned = self._align_arrays(r, a)
            d = a_aligned - r_aligned if r_aligned.size and a_aligned.size else np.array([], dtype=np.float32)
            if self.summary_profile == "basic":
                r_mean, r_max, r_std, r_cnt = self._stats_1d(r)
                a_mean, a_max, a_std, a_cnt = self._stats_1d(a)
                d_mean, d_max, d_std, d_cnt = self._stats_1d(d)
                feats[f"{assay}_ref_mean"] = r_mean
                feats[f"{assay}_ref_max"] = r_max
                feats[f"{assay}_ref_std"] = r_std
                feats[f"{assay}_ref_count"] = r_cnt
                feats[f"{assay}_alt_mean"] = a_mean
                feats[f"{assay}_alt_max"] = a_max
                feats[f"{assay}_alt_std"] = a_std
                feats[f"{assay}_alt_count"] = a_cnt
                feats[f"{assay}_delta_mean"] = d_mean
                feats[f"{assay}_delta_max"] = d_max
                feats[f"{assay}_delta_std"] = d_std
                feats[f"{assay}_delta_count"] = d_cnt
                continue

            rv = self._finite_vals(r_aligned)
            av = self._finite_vals(a_aligned)
            epsilon = self._epsilon_from_finite(rv, av)
            feats.update(self._profile_stats_from_finite(rv, f"{assay}_ref_global"))
            feats.update(self._profile_stats_from_finite(av, f"{assay}_alt_global"))
            dv = self._finite_vals(d)
            feats.update(self._profile_stats_from_finite(
                dv, f"{assay}_delta_global", include_abs=True, include_sign=True, epsilon=epsilon
            ))

            if assay == "contact_maps":
                r_local = self._contact_local_values(r_track, variant_start)
                a_local = self._contact_local_values(a_track, variant_start)
            elif assay == "splice_junctions":
                r_local = self._junction_local_values(r_track, variant_start)
                a_local = self._junction_local_values(a_track, variant_start)
            else:
                r_local = self._dense_local_values(r_track, variant_start)
                a_local = self._dense_local_values(a_track, variant_start)
            r_local, a_local = self._align_arrays(r_local, a_local)
            d_local = a_local - r_local if r_local.size and a_local.size else np.array([], dtype=np.float32)
            d_local_vals = self._finite_vals(d_local)
            feats.update(self._profile_stats_from_finite(
                d_local_vals, f"{assay}_delta_local", include_abs=True, include_sign=True, epsilon=epsilon
            ))
        return feats

    def _chrom_for_api(self, chrom: Any) -> str:
        chrom = str(chrom)
        return chrom if chrom.startswith("chr") else f"chr{chrom}"

    # ------------------------------- runner -------------------------------
    def _score_one(self, row: Dict[str, Any]) -> Dict[str, Any]:
        cache_key = self._cache_key(row)
        cached_result = self._from_cache(cache_key)
        if cached_result is not None:
            return cached_result

        with self._lock:
            elapsed = time.time() - self._last_request_time
            if elapsed < 1.0 / self.rate_limit:
                time.sleep(1.0 / self.rate_limit - elapsed)
            self._last_request_time = time.time()

        chrom = str(row.get("CHROM") or row.get("chr") or "")
        pos = row.get("POS") or row.get("pos", "")
        ref = row.get("REF") or row.get("ref", "")
        alt = row.get("ALT") or row.get("alt", "")
        variant_id = row.get("variant_id", f"{chrom}:{pos}:{ref}>{alt}")


        for attempt in range(self.max_retries):
            try:
                chrom_api = self._chrom_for_api(chrom)
                variant = self._genome.Variant(
                    chromosome=chrom_api,
                    position=int(pos),
                    reference_bases=ref,
                    alternate_bases=alt,
                    name=variant_id,
                )
                interval = variant.reference_interval.resize(self.seq_len)

                summary_feats: Dict[str, Any] = {}

                if hasattr(self.client, "predict_variants") and self.include_summary:
                    for scorers_group in self._split_scorers_for_requests():
                        output_types = self._output_types_for_group(scorers_group)
                        if not output_types:
                            continue
                        need_heavy_gate = any(self._is_heavy_scorer(s) for s in scorers_group)
                        if need_heavy_gate:
                            self._heavy_sema.acquire()
                        try:
                            result = self._predict_variant_outputs(interval, variant, output_types)
                        finally:
                            if need_heavy_gate:
                                self._heavy_sema.release()
                        
                        variant_output = self._maybe_extract_single_variant_output(result)
                        part = self._summarize_variant_output(
                            variant_output,
                            [self._normalize_scorer_name(s) for s in scorers_group],
                            variant.start,
                        )
                        if part is not None:
                            summary_feats.update(part)
                        del variant_output
                        del result
                        if need_heavy_gate:
                            gc.collect()

                result_dict = {
                    "variant_id": variant_id,
                    "CHROM": chrom,
                    "POS": int(pos) if str(pos).isdigit() else pos,
                    "REF": ref,
                    "ALT": alt,
                    **summary_feats,
                }
                result_dict["_cache_key"] = cache_key
                result_dict["_source"] = "fresh"
                result_dict["_scorers_signature"] = "|".join(sorted(self.scorers or []))


                self._to_cache(cache_key, result_dict)
                return result_dict

            except Exception as e:
                if attempt == self.max_retries - 1:
                    return {
                        "variant_id": variant_id,
                        "CHROM": chrom,
                        "POS": pos,
                        "REF": ref,
                        "ALT": alt,
                        "error": str(e),
                    }
                sleep_time = (2 ** attempt) + np.random.uniform(0, 1)
                time.sleep(sleep_time)
        return None

    def score_many_iter(self, rows_iterable: Iterable[Dict[str, Any]]) -> Iterator[Tuple[int, Dict[str, Any]]]:
        rows = list(rows_iterable)
        print("Building cache index...")
        cache_index = self._build_cache_index()
        cached_count = 0
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_index: Dict[Any, int] = {}
            max_pending = self.max_pending_futures if self.max_pending_futures > 0 else max(self.max_workers * 2, 1)

            def _yield_completed(done_futures):
                for future in done_futures:
                    index = future_to_index.pop(future)
                    try:
                        yield index, future.result()
                    except Exception as e:
                        row = rows[index]
                        chrom = row.get("CHROM") or row.get("chr", "")
                        pos = row.get("POS") or row.get("pos", "")
                        ref = row.get("REF") or row.get("ref", "")
                        alt = row.get("ALT") or row.get("alt", "")
                        variant_id = row.get("variant_id", f"{chrom}:{pos}:{ref}>{alt}")
                        yield index, {
                            "variant_id": variant_id,
                            "CHROM": chrom,
                            "POS": pos,
                            "REF": ref,
                            "ALT": alt,
                            "error": str(e),
                        }

            for i, row in enumerate(rows):
                cache_key = self._cache_key(row)
                if cache_key in cache_index:
                    cached_result = self._from_cache(cache_key)
                    if cached_result is not None:
                        cached_count += 1
                        yield i, cached_result
                        continue
                future_to_index[executor.submit(self._score_one, row)] = i
                if len(future_to_index) >= max_pending:
                    done, _ = wait(list(future_to_index.keys()), return_when=FIRST_COMPLETED)
                    for item in _yield_completed(done):
                        yield item

            print(f"Found {cached_count} cached results out of {len(rows)} total variants")
            print(f"Submitting {len(future_to_index)} variants for processing...")
            if future_to_index:
                for future in tqdm.tqdm(as_completed(list(future_to_index.keys())), total=len(future_to_index), desc="Scoring variants"):
                    for item in _yield_completed([future]):
                        yield item
            else:
                print("All variants are already cached. No processing needed.")

    def score_many(self, rows_iterable: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for _, payload in self.score_many_iter(rows_iterable):
            out.append(payload)
        return out
