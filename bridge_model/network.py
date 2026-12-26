"""BGE + supervised graph set encoder trained to estimate itemwise gains."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from official import Inputs, burst_labels, top, values, save_scores, WORK


class SetGraph(nn.Module):
    def __init__(self, bge, graph, prior, mode):
        super().__init__()
        self.mode = mode
        self.register_buffer("sem", bge)
        self.register_buffer("graph", graph)
        self.register_buffer("prior", prior)
        self.id = nn.Parameter(torch.randn(len(bge), 96) * 0.1)
        self.encode = nn.Sequential(
            nn.Linear(96 + bge.size(1) + graph.size(1), 192), nn.LayerNorm(192), nn.SiLU()
        )
        self.trunk = nn.Sequential(
            nn.LayerNorm(192 * 2 + 2),
            nn.Linear(386, 256),
            nn.SiLU(),
            nn.Dropout(0.32),
            nn.Linear(256, 192),
            nn.LayerNorm(192),
            nn.Dropout(0.22),
        )
        self.head = nn.Linear(192, len(prior))
        self.attn = nn.Linear(192, 4)

    def forward(self, x):
        e = self.encode(torch.cat((self.id, self.sem, self.graph), dim=1))
        n = x.sum(1, keepdim=True)
        mean = (x @ e) / n
        if self.mode == "attention":
            w = (self.attn(e).clamp(-2, 2)).exp()
            attended = (x @ (w.T[:, :, None] * e.reshape(len(e), 4, -1).transpose(0, 1))) / (
                x @ w
            ).T[:, :, None]
            pooled = attended.transpose(0, 1).flatten(1)
        else:
            pooled = (x @ e.square()) / n - mean.square()
        rep = torch.cat((mean, pooled, n.log(), (n > 1).float()), 1)
        return self.head(self.trunk(rep)) + self.prior


def tensor(ar, dev):
    return torch.as_tensor(ar, dtype=torch.float32, device=dev)


def train(d, fit, q, dev, seeds):
    y = d.y[fit]
    clean = y - 0.67 * burst_labels(y, fit)
    w = 2 / (5 + y.sum(1, keepdims=True))
    target = clean * w
    # BCE with a soft label is affine in the target. Aggregate repeated sets exactly.
    idx, rev = d.group_rows(fit)
    counts = np.bincount(rev).astype("f")
    agg = np.zeros((len(idx), y.shape[1]), dtype="f")
    np.add.at(agg, rev, target)
    a = tensor(d.x[idx], dev)
    b = tensor(agg / counts[:, None], dev)
    weight = tensor(counts, dev)
    valid = tensor(d.x[q], dev)
    emb = tensor(d.semb, dev)
    emb = F.normalize(emb - emb.mean(0)) * 0.68
    cond = a.T @ tensor(agg, dev)
    graph = F.normalize((cond + 0.01).sqrt() - 0.1) * 1.2
    prior = tensor(target.mean(0), dev).clamp(1e-6, 0.25).logit()
    outputs = {}
    for seed in range(seeds):
        torch.manual_seed(20261218 + seed)
        mode = "attention" if seed % 2 == 0 else "variance"
        net = SetGraph(emb, graph, prior, mode).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.015)
        # Sample proportional to sqrt(multiplicity) and correct the loss with the same factor.
        ps = weight.sqrt()
        for epoch in range(1, 51):
            net.train()
            if epoch == 32:
                for g in opt.param_groups:
                    g["lr"] = 0.0012
            batches = torch.multinomial(ps, 256 * 22, True).split(256)
            for batch in batches:
                logits = net(a[batch])
                loss = (
                    F.binary_cross_entropy_with_logits(logits, b[batch], reduction="none").sum(1)
                    * ps[batch]
                ).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            if epoch in (15, 20, 25, 30, 35, 40, 45, 50):
                net.eval()
                with torch.no_grad():
                    label = "early" if epoch <= 25 else ("mid" if epoch <= 40 else "late")
                    outputs[label] = outputs.get(label, 0) + net(valid).sigmoid() / (
                        seeds * (2 if label == "late" else 3)
                    )
    return {k: v.cpu().numpy() for k, v in outputs.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-only", action="store_true")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    d = Inputs()
    for label, fit, val in d.splits(args.test_only):
        q, rev = d.group_rows(val)
        pred = train(d, fit, q, args.device, args.seeds)
        save_scores(WORK / ("set_" + label + ".npz"), q, pred)
        if label != "test":
            print(
                label,
                {k: values(d.y[val], top(s)[rev]).mean() for k, s in pred.items()},
                flush=True,
            )
        else:
            print("Final model complete", flush=True)


if __name__ == "__main__":
    main()
