"""RegVAR fusion and optimizer. Input order and state names match the fitted model."""
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

GROUPS = (
    ("evo2_compressed",),
    ("alphagenome_compressed", "alpha_anchor"),
    ("omics_compressed",),
    ("score_prior",),
)


def inputs(frame):
    return tuple(2 * frame.loc[:, list(group)].to_numpy(dtype=np.float32) - 1
                 for group in GROUPS)


class ProductionDyAM(nn.Module):
    def __init__(self):
        super().__init__()
        self.score = nn.Linear(1, 1, bias=False)
        nn.init.zeros_(self.score.weight)
        self.uni = nn.ModuleList([nn.Linear(d, 1) for d in (1, 2, 1)])
        for layer in self.uni:
            nn.init.constant_(layer.weight, 1 / layer.in_features)
            nn.init.zeros_(layer.bias)
        self.attn = nn.ModuleList([nn.Linear(d, 1) for d in (1, 2, 1)])
        for layer in self.attn:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        risks = torch.cat([layer(v) for layer, v in zip(self.uni, x[:3])], 1)
        logits = torch.cat([layer(v) for layer, v in zip(self.attn, x[:3])], 1)
        weights = logits.softmax(1)
        return (risks * weights).sum(1) + self.score(x[3]).squeeze(1)


@torch.no_grad()
def predict(model, frame, device):
    model.eval()
    x = tuple(torch.as_tensor(v, device=device) for v in inputs(frame))
    return model(x).cpu().numpy()


def fit(frame, seed=42, epochs=19):
    """Fit the fusion coefficients to out-of-fold expert predictions."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    model = ProductionDyAM().cpu()
    x = tuple(torch.tensor(v, device="cpu") for v in inputs(frame))
    y = torch.tensor(frame.label.to_numpy(), dtype=torch.float32, device="cpu")
    positive_weight = (1 - y).sum() / y.sum()
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    rng = torch.Generator().manual_seed(seed)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(y), generator=rng).cpu()
        total = 0.
        for start in range(0, len(y), 512):
            ix = order[start:start + 512]
            opt.zero_grad(set_to_none=True)
            logits = model(tuple(v[ix] for v in x))
            loss = F.binary_cross_entropy_with_logits(logits, y[ix], pos_weight=positive_weight)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
            opt.step()
            total += float(loss.detach()) * len(ix)
        history.append(dict(epoch=epoch, loss=total / len(y)))
    return model, history
