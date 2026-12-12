"""Projections from the 384-d reference space into a low-dimensional NSS space.

Every projection returns coordinates in [-1, 1]^d so they can be quantised to bytes.
All are parametric: fitted on the background lexicon, applied to unseen text.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from . import SEED
from .embed import embed


def _squash(z: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Per-axis scaling so ~3 sigma of the fit set spans [-1, 1], then clip."""
    return np.clip(z / scale, -1.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------- linear ----
@dataclass
class Linear:
    """z = clip(((x - mean) @ W) / scale). Covers PCA, random, explicit and hybrid axes."""

    mean: np.ndarray
    W: np.ndarray  # (384, d)
    scale: np.ndarray  # (d,)
    names: list[str]

    def encode(self, x: np.ndarray) -> np.ndarray:
        return _squash((x - self.mean) @ self.W, self.scale)

    def raw(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) @ self.W


def _finish(x: np.ndarray, mean: np.ndarray, W: np.ndarray, names: list[str], isotropic: bool) -> Linear:
    z = (x - mean) @ W
    sd = z.std(0)
    # isotropic: one global scale keeps relative axis variance (distance-faithful);
    # otherwise each axis is stretched to fill its byte range.
    scale = np.full(W.shape[1], 3 * sd.max()) if isotropic else 3 * sd
    return Linear(mean, W.astype(np.float32), scale.astype(np.float32), names)


def fit_pca(x: np.ndarray, d: int, isotropic: bool = True) -> Linear:
    mean = x.mean(0)
    _, _, vt = np.linalg.svd(x - mean, full_matrices=False)
    return _finish(x, mean, vt[:d].T, [f"pc{i + 1}" for i in range(d)], isotropic)


def fit_random(x: np.ndarray, d: int, seed: int = SEED) -> Linear:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((x.shape[1], d)))
    return _finish(x, x.mean(0), q, [f"r{i + 1}" for i in range(d)], True)


# Explicit, human-named axes: each is the difference between two pole-word centroids.
EXPLICIT_AXES: dict[str, tuple[list[str], list[str]]] = {
    "concrete": (
        ["boulder", "desk", "finger", "shrub", "brick", "puddle", "tangible thing", "body", "utensil", "pebble"],
        ["notion", "honesty", "fairness", "hypothesis", "liberty", "significance", "concept", "thought", "principle", "essence"],
    ),
    "dynamic": (
        ["moving", "sprinting", "eruption", "change", "activity", "flow", "happening", "surge", "transition", "rushing"],
        ["stillness", "stable", "permanent", "fixed", "static", "thing", "constant", "unchanging", "motionless", "stationary"],
    ),
    "animate": (
        ["person", "creature", "alive", "people", "agent", "organism", "someone", "living being", "beast", "villager"],
        ["object", "mineral", "inanimate", "material", "device", "something", "lifeless", "equipment", "gadget", "item"],
    ),
    "positive": (
        ["good", "delight", "wellbeing", "safe", "affection", "benefit", "success", "pleasant", "harmony", "beautiful"],
        ["bad", "pain", "illness", "hazard", "hatred", "harm", "defeat", "unpleasant", "conflict", "ugly"],
    ),
}
# None of these pole words is in the controlled vocabulary, so the vocabulary stays held out.


def explicit_directions(names: list[str]) -> np.ndarray:
    from .data import load_vocabulary

    held_out = set(load_vocabulary().labels)
    dirs = []
    for name in names:
        leaked = held_out & set(sum(EXPLICIT_AXES[name], []))
        assert not leaked, f"pole words in the held-out vocabulary: {leaked}"
        pos, neg = EXPLICIT_AXES[name]
        v = embed(pos, f"pole_{name}_p").mean(0) - embed(neg, f"pole_{name}_n").mean(0)
        dirs.append(v / np.linalg.norm(v))
    return np.stack(dirs, 1)  # (384, k)


def fit_explicit(x: np.ndarray, names: list[str] | None = None) -> Linear:
    names = names or list(EXPLICIT_AXES)
    return _finish(x, x.mean(0), explicit_directions(names), names, False)


def fit_hybrid(x: np.ndarray, d: int, names: list[str]) -> Linear:
    """Named axes first; remaining axes are principal components of what the named axes miss."""
    mean = x.mean(0)
    e = explicit_directions(names)
    q, _ = np.linalg.qr(e)  # orthonormal basis of the explicit subspace
    resid = (x - mean) - (x - mean) @ q @ q.T
    _, _, vt = np.linalg.svd(resid, full_matrices=False)
    k = d - len(names)
    W = np.concatenate([e, vt[:k].T], 1)
    return _finish(x, mean, W, names + [f"res{i + 1}" for i in range(k)], False)


# ---------------------------------------------------------------- neural ----
class AutoEncoder(nn.Module):
    """384 -> d -> 384. tanh bottleneck keeps coordinates inside the addressable cube."""

    def __init__(self, d: int, dim_in: int = 384, hidden: tuple[int, int] = (512, 256)):
        super().__init__()
        h1, h2 = hidden
        self.enc = nn.Sequential(nn.Linear(dim_in, h1), nn.GELU(), nn.Linear(h1, h2), nn.GELU(), nn.Linear(h2, d))
        self.dec = nn.Sequential(nn.Linear(d, h2), nn.GELU(), nn.Linear(h2, h1), nn.GELU(), nn.Linear(h1, dim_in))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.enc(x))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return nn.functional.normalize(self.dec(z), dim=-1)


@dataclass
class Neural:
    model: AutoEncoder
    names: list[str]

    @torch.no_grad()
    def encode(self, x: np.ndarray) -> np.ndarray:
        dev = next(self.model.parameters()).device
        return self.model.encode(torch.from_numpy(x).to(dev)).cpu().numpy()

    @torch.no_grad()
    def decode(self, z: np.ndarray) -> np.ndarray:
        dev = next(self.model.parameters()).device
        return self.model.decode(torch.from_numpy(z.astype(np.float32)).to(dev)).cpu().numpy()


def fit_neural(
    x: np.ndarray,
    d: int,
    epochs: int = 150,
    batch: int = 2048,
    tau: float = 0.07,
    w_neigh: float = 1.0,
    w_recon: float = 1.0,
    seed: int = SEED,
) -> Neural:
    """Autoencoder trained on two objectives.

    recon : cosine reconstruction of the 384-d embedding from the d-dim code, with
            quantisation-sized noise on the code so the decoder tolerates 8-bit addresses.
    neigh : stochastic-neighbour loss. P = softmax(cos / tau) in the reference space,
            Q = Student-t kernel on code distances (as in parametric t-SNE); minimise KL(P||Q).
            This is what makes nearby addresses mean nearby things.
    """
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    X = torch.from_numpy(x).to(dev)
    model = AutoEncoder(d).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = epochs * (len(X) // batch + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    g = torch.Generator(device=dev).manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(len(X), (batch,), device=dev, generator=g)
        xb = X[idx]
        z = model.encode(xb)
        noise = (torch.rand(z.shape, device=dev, generator=g) - 0.5) * (2 / 255)
        recon = (1 - (model.decode(z + noise) * xb).sum(-1)).mean()
        eye = torch.eye(batch, device=dev, dtype=torch.bool)
        logp = torch.log_softmax((xb @ xb.T / tau).masked_fill(eye, -1e9), -1)
        d2 = torch.cdist(z, z).pow(2) * 25.0  # scale: the cube is small relative to the t kernel
        logq = torch.log_softmax((-torch.log1p(d2)).masked_fill(eye, -1e9), -1)
        neigh = (logp.exp() * (logp - logq)).masked_fill(eye, 0).sum(-1).mean()
        loss = w_recon * recon + w_neigh * neigh
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    model.eval()
    return Neural(model, [f"n{i + 1}" for i in range(d)])


# ----------------------------------------------------------- quantising ----
def quantize(z: np.ndarray, bits: int = 8) -> np.ndarray:
    """[-1, 1] -> unsigned integer address components."""
    levels = (1 << bits) - 1
    return np.rint((np.clip(z, -1, 1) + 1) / 2 * levels).astype(np.uint16 if bits > 8 else np.uint8)


def dequantize(q: np.ndarray, bits: int = 8) -> np.ndarray:
    levels = (1 << bits) - 1
    return (q.astype(np.float32) / levels) * 2 - 1
