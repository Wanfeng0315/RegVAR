"""Optional GPU utilities for Evo2-7B. No Evo2 dependency for normal scoring."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "4"

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import average_precision_score
from tqdm import tqdm

from src.paths import DATA, ROOT
from src.training.splits import encoder_split

LAYER = "blocks.28.mlp.l3"


class LoRALinear(nn.Module):
    def __init__(self, linear: nn.Linear, r: int, alpha: int, dropout: float):
        super().__init__()
        self.linear = linear
        self.r = int(r)
        self.scaling = float(alpha) / float(r)
        self.dropout = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(torch.zeros((r, linear.in_features), dtype=linear.weight.dtype, device=linear.weight.device))
        self.lora_B = nn.Parameter(torch.zeros((linear.out_features, r), dtype=linear.weight.dtype, device=linear.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)
        for param in self.linear.parameters():
            param.requires_grad_(False)

    def forward(self, x):
        return self.linear(x) + F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B) * self.scaling


def resolve_parent(root: torch.nn.Module, dotted_name: str):
    parent = root
    parts = dotted_name.split('.')
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def inject_lora_from_metadata(model: torch.nn.Module, metadata: dict) -> int:
    modules = metadata.get('lora_modules') or []
    if not modules:
        return 0
    r = int(metadata.get('lora_r') or 8)
    alpha = int(metadata.get('lora_alpha') or 16)
    dropout = float(metadata.get('lora_dropout') or 0.0)
    injected = 0
    for name in modules:
        try:
            parent, local = resolve_parent(model, name)
            module = getattr(parent, local)
        except AttributeError:
            continue
        if isinstance(module, nn.Linear):
            setattr(parent, local, LoRALinear(module, r, alpha, dropout))
            injected += 1
    return injected


def tokenize_batch(tokenizer, seqs: list[str], device: str) -> torch.Tensor:
    rows = [tokenizer.tokenize(str(seq).upper()) for seq in seqs]
    lengths = {len(row) for row in rows}
    if len(lengths) != 1:
        raise ValueError(f"all sequences in a batch must have the same token length, got {sorted(lengths)}")
    return torch.tensor(rows, dtype=torch.long, device=device)


def mean_pool_embedding(emb: torch.Tensor) -> np.ndarray:
    return emb.mean(dim=1).float().cpu().numpy()


def apply_delta(model: torch.nn.Module, checkpoint_path: Path) -> dict:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    metadata = payload.get("metadata", {})
    metadata["injected_lora_modules"] = inject_lora_from_metadata(model, metadata)
    delta = payload.get("delta_state_dict", payload)
    current = model.state_dict()
    applied = 0
    for name, tensor in delta.items():
        if name in current and tuple(current[name].shape) == tuple(tensor.shape):
            current[name].copy_(tensor.to(device=current[name].device, dtype=current[name].dtype))
            applied += 1
    if not metadata.get("lora_modules") or not delta or applied != len(delta) or metadata["injected_lora_modules"] != len(metadata.get("lora_modules", [])):
        raise ValueError("Incomplete Evo2 adapter or delta checkpoint")
    model.load_state_dict(current, strict=False)
    metadata["applied_tensors"] = applied
    return metadata


def batch_embeddings(model, tokenizer, seqs: list[str], layer_name: str, batch_size: int, device: str) -> np.ndarray:
    chunks = []
    for start in tqdm(range(0, len(seqs), batch_size), desc=f"embedding {layer_name}", leave=False):
        batch = tokenize_batch(tokenizer, seqs[start : start + batch_size], device)
        with torch.no_grad():
            _, embeddings = model(batch, return_embeddings=True, layer_names=[layer_name])
        chunks.append(mean_pool_embedding(embeddings[layer_name]))
        del batch, embeddings
    return np.concatenate(chunks, axis=0)


def freeze_and_clone(model: nn.Module) -> None:
    for module in model.modules():
        for local_name, old_param in list(module._parameters.items()):
            if old_param is not None:
                module._parameters[local_name] = nn.Parameter(old_param.detach().clone(), requires_grad=False)
        for local_name, old_buffer in list(module._buffers.items()):
            if torch.is_tensor(old_buffer):
                module._buffers[local_name] = old_buffer.detach().clone()


class FeatureReady(Exception):
    pass


def pooled_features(model, ids):
    activations = []

    def capture(module, args, output):
        activations.append(output.mean(dim=1).float())
        raise FeatureReady()

    handle = model.get_submodule(LAYER).register_forward_hook(capture)
    try:
        model(ids)
    except FeatureReady:
        pass
    finally:
        handle.remove()
    ref, alt = activations[0].unbind()
    return alt - ref


def train(args, frame, out):
    from evo2 import Evo2
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required for train")
    if (out / "best_delta.pt").exists():
        raise FileExistsError("Use a fresh --out-dir for a new training run")
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    evo = Evo2("evo2_7b", local_path=str(args.base))
    model = evo.model
    # The inference loader may return inference tensors. Use ordinary frozen weights.
    freeze_and_clone(model)
    modules = []
    with torch.random.fork_rng(devices=[0]):
        for name, module in list(model.named_modules()):
            if name.startswith("blocks.28.") and isinstance(module, torch.nn.Linear):
                parent, attr = resolve_parent(model, name)
                setattr(parent, attr, LoRALinear(module, 8, 16, 0.05))
                modules.append(name)
    names = {name for name, _ in model.named_parameters()
             if name.endswith(("lora_A", "lora_B"))}
    meta = dict(lora_modules=modules, lora_r=8, lora_alpha=16, lora_dropout=0.05)
    adapters = []
    for name, parameter in model.named_parameters():
        active = name.startswith("blocks.28.") and name.endswith(("lora_A", "lora_B"))
        parameter.requires_grad_(active)
        if active:
            adapters.append(parameter)
    if not adapters:
        raise ValueError("No block 28 adapters were found")
    # Deterministic paired embeddings (including identical dropout treatment for REF and ALT).
    model.eval()
    head = torch.nn.Linear(4096, 1, device="cuda")
    optimizer = torch.optim.AdamW([{"params": adapters, "lr": 1e-5},
                                   {"params": head.parameters(), "lr": 1e-3}])
    train_rows = frame[frame.split == "train"]
    dev_rows = frame[frame.split == "internal_val"]
    best = -np.inf

    def score(row):
        ids = tokenize_batch(evo.tokenizer, [row.ref_seq, row.alt_seq], "cuda")
        return head(pooled_features(model, ids)).reshape(())

    for epoch in range(1, 4):
        order = rng.permutation(len(train_rows))
        for start in range(0, len(order), 8):
            batch = train_rows.iloc[order[start:start + 8]]
            optimizer.zero_grad(set_to_none=True)
            for row in batch.itertuples():
                logit = score(row)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    logit, logit.new_tensor(float(row.label)))
                (loss / len(batch)).backward()
            if start == 0 and not any(p.grad is not None and p.grad.count_nonzero() for p in adapters):
                raise RuntimeError("No gradient reached the Evo2 adapter")
            torch.nn.utils.clip_grad_norm_(adapters + list(head.parameters()), 1., error_if_nonfinite=True)
            optimizer.step()
        with torch.no_grad():
            scores = [score(row).item() for row in dev_rows.itertuples()]
        ap = average_precision_score(dev_rows.label, scores)
        print(f"epoch={epoch} internal_average_precision={ap:.6f}", flush=True)
        if ap > best:
            best = ap
            state = {k: v.detach().cpu() for k, v in model.state_dict().items() if k in names}
            payload = dict(delta_state_dict=state, head_state_dict=head.state_dict(),
                           metadata=dict(meta, objective="variant_bce", parent="evo2_7b",
                                         epoch=epoch, internal_average_precision=float(ap)))
            torch.save(payload, out / "best.tmp")
            os.replace(out / "best.tmp", out / "best_delta.pt")


def load_pairs(path):
    pairs = pd.read_csv(path, sep="\t")
    for col in ("ref_seq", "alt_seq"):
        if not pairs[col].str.fullmatch(r"[ACGTNacgtn]{1000}", na=False).all():
            raise ValueError(f"{col} must contain 1,000 bases per row")
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    fit = tasks.add_parser("fit", help="Fit one encoder with internal AP selection")
    fit.add_argument("--run", required=True, choices=["final", *(f"fold_{i}" for i in range(5))])
    fit.add_argument("--base", required=True, type=Path)
    fit.add_argument("--out-dir", required=True, type=Path)
    extract = tasks.add_parser("extract", help="Write alternate-minus-reference E4096 rows")
    extract.add_argument("--base", required=True, type=Path)
    extract.add_argument("--pairs", required=True, type=Path)
    extract.add_argument("--delta", type=Path, default=ROOT / "weights/best_delta.pt")
    extract.add_argument("--batch-size", type=int, default=1)
    extract.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.base.is_file():
        parser.error("Provide a local Evo2-7B checkpoint")
    if args.task == "fit":
        pairs = load_pairs(DATA / "raw/train_info/train_seq.tsv")
        raw = pd.read_csv(DATA / "raw/train_info/train_info.tsv", sep="\t")
        samples = pd.read_csv(DATA / "finalfea/train_info/samples.tsv", sep="\t")
        if not samples[list(raw.columns)].equals(raw):
            raise ValueError("Training rows differ from raw input order")
        fit_idx, dev_idx = encoder_split(samples, pairs, args.run)
        pairs["split"] = "excluded"
        pairs.loc[fit_idx, "split"] = "train"
        pairs.loc[dev_idx, "split"] = "internal_val"
        args.out_dir.mkdir(parents=True, exist_ok=True)
        train(args, pairs, args.out_dir)
        return
    if args.output.suffix != ".npy" or args.output.exists() or args.batch_size < 1:
        parser.error("Choose a new .npy file and a positive batch size")
    from evo2 import Evo2
    pairs = load_pairs(args.pairs)
    evo = Evo2("evo2_7b", local_path=str(args.base))
    apply_delta(evo.model, args.delta)
    evo.model.eval()

    def encode(col):
        return batch_embeddings(evo, evo.tokenizer, pairs[col].str.upper().tolist(),
                                LAYER, args.batch_size, "cuda:0")

    features = (encode("alt_seq") - encode("ref_seq")).astype(np.float32)
    if features.shape != (len(pairs), 4096) or not np.isfinite(features).all():
        raise ValueError("Invalid Evo2 features")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.save(stream, features, allow_pickle=False)


if __name__ == "__main__":
    main()
