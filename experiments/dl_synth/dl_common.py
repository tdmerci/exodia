"""Shared pieces for the frame-level experiments: data loading, features, models, evaluation.

Task: one track in, bond count at every position out (classes 1..18, masked to the movie's N).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

K_MAX = 18  # largest bond count in any condition
N_FEAT = 10
N_CTX = 5


# --------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------
def split_of(sim_id: str) -> str:
    """Fixed split by movie index: 80% train, 10% val, 10% test."""
    r = int(str(sim_id).rsplit("_", 1)[-1]) % 10
    return "test" if r == 9 else "val" if r == 8 else "train"


def load_index(data_dir: Path, split: str | None = None, max_rows: int = 3_000_000) -> pd.DataFrame:
    idx = pd.read_csv(Path(data_dir) / "index.csv")
    idx = idx[(idx["n_rows"] > 0) & (idx["n_rows"] <= max_rows)].copy()
    idx["split"] = idx["sim_id"].map(split_of)
    if split is not None:
        idx = idx[idx["split"] == split]
    return idx.reset_index(drop=True)


def movie_context(row: dict[str, Any]) -> np.ndarray:
    """Movie-level inputs that are known (or well predicted) for real movies too."""
    return np.array(
        [
            math.log(float(row["dt_s"])),
            1.0 if int(row["N"]) == 18 else 0.0,
            1.0 if str(row["particle"]) == "P22" else 0.0,
            math.log(float(row["label_fraction"])),
            math.log(float(row["movie_s"]) / 3600.0),
        ],
        dtype=np.float32,
    )


def featurize(
    frame: np.ndarray, x: np.ndarray, y: np.ndarray, starts: np.ndarray, lengths: np.ndarray,
    censored: np.ndarray, dt_s: float, movie_s: float,
) -> np.ndarray:
    """Per-position features, shape (rows, N_FEAT). Uses only positions and frame numbers."""
    n = len(frame)
    track = np.repeat(np.arange(len(lengths)), lengths)
    first = np.zeros(n, bool)
    first[starts] = True
    last = np.zeros(n, bool)
    last[starts + lengths - 1] = True

    dfr = np.ones(n, np.float32)
    dfr[:-1] = (frame[1:] - frame[:-1]).astype(np.float32)
    dx = np.zeros(n, np.float32)
    dy = np.zeros(n, np.float32)
    dx[:-1] = x[1:] - x[:-1]
    dy[:-1] = y[1:] - y[:-1]
    has_out = ~last
    dfr = np.where(has_out, np.maximum(dfr, 1.0), 1.0)
    # apparent diffusion coefficient of the step leaving this position (um^2/s)
    d_out = np.where(has_out, (dx * dx + dy * dy) / (4.0 * dfr * dt_s), 0.0)
    log_d_out = np.where(has_out, np.log(d_out + 1e-4), 0.0).astype(np.float32)
    gap_out = np.where(has_out, np.log(dfr), 0.0).astype(np.float32)

    has_in = ~first
    log_d_in = np.zeros(n, np.float32)
    gap_in = np.zeros(n, np.float32)
    log_d_in[1:] = log_d_out[:-1]
    gap_in[1:] = gap_out[:-1]
    log_d_in[first] = 0.0
    gap_in[first] = 0.0

    t = frame.astype(np.float32) * dt_s
    t_start = t[starts][track]
    t_end = t[starts + lengths - 1][track]
    feats = np.stack(
        [
            log_d_in,
            log_d_out,
            has_in.astype(np.float32),
            has_out.astype(np.float32),
            gap_in,
            gap_out,
            np.log1p(t - t_start),
            np.log1p(t_end - t),
            censored[track].astype(np.float32),
            t / movie_s,
        ],
        axis=1,
    )
    return feats.astype(np.float32)


def load_movie_arrays(data_dir: Path, row: dict[str, Any]) -> dict[str, np.ndarray]:
    z = np.load(Path(data_dir) / "movies" / f"{row['sim_id']}.npz")
    starts = z["track_starts"].astype(np.int64)
    lengths = z["track_lengths"].astype(np.int64)
    feats = featurize(
        z["frame"].astype(np.int64), z["x"], z["y"], starts, lengths, z["track_censored"],
        float(row["dt_s"]), float(row["movie_s"]),
    )
    return {
        "feats": feats,
        "bonds": z["bonds"].astype(np.int64),
        "starts": starts,
        "lengths": lengths,
        "ctx": movie_context(row),
        "N": int(row["N"]),
    }


def windows_for_eval(lengths: np.ndarray, starts: np.ndarray, L: int, margin: int) -> np.ndarray:
    """Windows covering every position. Returns rows of (row_start, n_valid, keep_from, keep_to)."""
    out = []
    stride = L - 2 * margin
    for s, n in zip(starts.tolist(), lengths.tolist()):
        if n <= L:
            out.append((s, n, 0, n))
            continue
        prev_end, j = 0, 0  # prev_end: first position of the track not yet covered
        while True:
            a = min(j * stride, n - L)
            is_last = a == n - L
            g1 = n if is_last else a + L - margin
            out.append((s + a, L, prev_end - a, g1 - a))
            if is_last:
                break
            prev_end, j = g1, j + 1
    return np.asarray(out, dtype=np.int64)


class WindowStream(torch.utils.data.IterableDataset):
    """Endless stream of training chunks. Each item is `chunk` windows cut from one movie."""

    def __init__(self, data_dir: Path, rows: list[dict[str, Any]], L: int = 512, chunk: int = 32,
                 chunks_per_movie: int = 8, seed: int = 0) -> None:
        self.data_dir, self.rows, self.L, self.chunk = Path(data_dir), rows, L, chunk
        self.chunks_per_movie, self.seed = chunks_per_movie, seed

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        info = torch.utils.data.get_worker_info()
        wid = info.id if info else 0
        rng = np.random.default_rng([self.seed, wid, int(torch.initial_seed() % 2**31)])
        L = self.L
        while True:
            row = self.rows[int(rng.integers(len(self.rows)))]
            try:
                m = load_movie_arrays(self.data_dir, row)
            except Exception:
                continue
            lengths, starts = m["lengths"], m["starts"]
            n_rows = int(lengths.sum())
            n_chunks = int(min(self.chunks_per_movie, max(1, n_rows // (self.chunk * L))))
            p = lengths / lengths.sum()  # sample tracks by length = sample positions uniformly
            for _ in range(n_chunks):
                X = np.zeros((self.chunk, L, N_FEAT), np.float32)
                Y = np.zeros((self.chunk, L), np.int64)
                M = np.zeros((self.chunk, L), bool)
                tr = rng.choice(len(lengths), size=self.chunk, p=p)
                for b, ti in enumerate(tr):
                    n = int(lengths[ti])
                    off = int(rng.integers(0, max(1, n - L + 1)))
                    w = min(L, n)
                    s = int(starts[ti]) + off
                    X[b, :w] = m["feats"][s : s + w]
                    Y[b, :w] = m["bonds"][s : s + w] - 1
                    M[b, :w] = True
                yield {
                    "x": torch.from_numpy(X),
                    "y": torch.from_numpy(Y),
                    "mask": torch.from_numpy(M),
                    "ctx": torch.from_numpy(np.repeat(m["ctx"][None], self.chunk, 0)),
                    "n": torch.full((self.chunk,), m["N"], dtype=torch.int64),
                }


def collate_chunks(items: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    return {k: torch.cat([it[k] for it in items], 0) for k in items[0]}


def make_loader(data_dir: Path, rows: list[dict[str, Any]], L: int, batch: int, workers: int, seed: int,
                chunk: int = 32) -> torch.utils.data.DataLoader:
    ds = WindowStream(data_dir, rows, L=L, chunk=chunk, seed=seed)
    return torch.utils.data.DataLoader(
        ds, batch_size=max(1, batch // chunk), num_workers=workers, collate_fn=collate_chunks,
        persistent_workers=workers > 0, prefetch_factor=4 if workers > 0 else None, pin_memory=True,
    )


# --------------------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------------------
class ResBlock(nn.Module):
    def __init__(self, w: int, dilation: int, k: int = 5, drop: float = 0.0) -> None:
        super().__init__()
        pad = dilation * (k - 1) // 2
        self.c1 = nn.Conv1d(w, w, k, padding=pad, dilation=dilation)
        self.c2 = nn.Conv1d(w, w, k, padding=pad, dilation=dilation)
        self.n1, self.n2 = nn.GroupNorm(8, w), nn.GroupNorm(8, w)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.c1(F.gelu(self.n1(x)))
        h = self.c2(self.drop(F.gelu(self.n2(h))))
        return x + h


class Stem(nn.Module):
    """Mixes per-position features with the movie context."""

    def __init__(self, w: int, n_feat: int = N_FEAT) -> None:
        super().__init__()
        self.inp = nn.Conv1d(n_feat, w, 5, padding=2)
        self.ctx = nn.Sequential(nn.Linear(N_CTX, w), nn.GELU(), nn.Linear(w, w))

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:  # x: B,L,F -> B,W,L
        return self.inp(x.transpose(1, 2)) + self.ctx(ctx)[:, :, None]


class CNNTrunk(nn.Module):
    def __init__(self, w: int = 128, depth: int = 12, n_feat: int = N_FEAT, drop: float = 0.0) -> None:
        super().__init__()
        self.stem = Stem(w, n_feat)
        dil = [1, 2, 4, 8, 16, 32, 64]
        self.blocks = nn.ModuleList([ResBlock(w, dil[i % len(dil)], drop=drop) for i in range(depth)])
        self.out_dim = w

    def forward(self, x: torch.Tensor, ctx: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.stem(x, ctx)
        for b in self.blocks:
            h = b(h)
        return h.transpose(1, 2)


class GRUTrunk(nn.Module):
    def __init__(self, w: int = 128, depth: int = 3, n_feat: int = N_FEAT, drop: float = 0.0) -> None:
        super().__init__()
        self.stem = Stem(w, n_feat)
        self.pre = nn.ModuleList([ResBlock(w, d) for d in (1, 2, 4)])
        self.gru = nn.GRU(w, w, num_layers=depth, batch_first=True, bidirectional=True, dropout=drop)
        self.out_dim = 2 * w

    def forward(self, x: torch.Tensor, ctx: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.stem(x, ctx)
        for b in self.pre:
            h = b(h)
        return self.gru(h.transpose(1, 2))[0]


class TransformerTrunk(nn.Module):
    def __init__(self, w: int = 192, depth: int = 6, n_feat: int = N_FEAT, drop: float = 0.0, heads: int = 8) -> None:
        super().__init__()
        self.stem = Stem(w, n_feat)
        self.pre = nn.ModuleList([ResBlock(w, d) for d in (1, 2, 4)])
        layer = nn.TransformerEncoderLayer(w, heads, 4 * w, dropout=drop, batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.out_dim = w
        self.w = w

    def _pe(self, L: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        pos = torch.arange(L, device=device, dtype=torch.float32)[:, None]
        div = torch.exp(torch.arange(0, self.w, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / self.w))
        pe = torch.zeros(L, self.w, device=device)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        return pe.to(dtype)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.stem(x, ctx)
        for b in self.pre:
            h = b(h)
        h = h.transpose(1, 2)
        h = h + self._pe(h.shape[1], h.device, h.dtype)[None]
        pad = None if mask is None else ~mask
        return self.enc(h, src_key_padding_mask=pad)


class UNetTrunk(nn.Module):
    def __init__(self, w: int = 96, depth: int = 4, n_feat: int = N_FEAT, drop: float = 0.0) -> None:
        super().__init__()
        self.stem = Stem(w, n_feat)
        self.down, self.up, self.pool_in = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        ws = [w * min(2**i, 4) for i in range(depth + 1)]
        self.enc0 = nn.Sequential(ResBlock(ws[0], 1), ResBlock(ws[0], 2))
        for i in range(depth):
            self.pool_in.append(nn.Conv1d(ws[i], ws[i + 1], 4, stride=4))
            self.down.append(nn.Sequential(ResBlock(ws[i + 1], 1), ResBlock(ws[i + 1], 2)))
        self.up_in, self.merge = nn.ModuleList(), nn.ModuleList()
        for i in reversed(range(depth)):
            self.up_in.append(nn.ConvTranspose1d(ws[i + 1], ws[i], 4, stride=4))
            self.merge.append(nn.Sequential(nn.Conv1d(2 * ws[i], ws[i], 1), ResBlock(ws[i], 1), ResBlock(ws[i], 2)))
        self.out_dim = w
        self.factor = 4**depth

    def forward(self, x: torch.Tensor, ctx: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        L = x.shape[1]
        padn = (-L) % self.factor
        h = self.stem(x, ctx)
        if padn:
            h = F.pad(h, (0, padn))
        skips = [self.enc0(h)]
        for p, d in zip(self.pool_in, self.down):
            skips.append(d(p(skips[-1])))
        h = skips.pop()
        for u, m in zip(self.up_in, self.merge):
            h = m(torch.cat([u(h), skips.pop()], 1))
        return h[:, :, :L].transpose(1, 2)


TRUNKS = {"cnn": CNNTrunk, "gru": GRUTrunk, "tfm": TransformerTrunk, "unet": UNetTrunk}


class BondNet(nn.Module):
    def __init__(self, arch: str = "cnn", width: int = 128, depth: int = 12, drop: float = 0.0, n_feat: int = N_FEAT) -> None:
        super().__init__()
        self.trunk = TRUNKS[arch](w=width, depth=depth, n_feat=n_feat, drop=drop)
        self.head = nn.Sequential(nn.Linear(self.trunk.out_dim, 256), nn.GELU(), nn.Linear(256, K_MAX))

    def forward(self, x: torch.Tensor, ctx: torch.Tensor, n: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        logits = self.head(self.trunk(x, ctx, mask)).float()
        k = torch.arange(K_MAX, device=x.device)[None, None, :]
        return logits.masked_fill(k >= n[:, None, None], -1e4)  # classes above the movie's N are impossible


def bond_loss(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, ord_weight: float = 0.5) -> tuple[torch.Tensor, dict[str, float]]:
    """Cross-entropy plus expected absolute error (the two parts of the official bond score)."""
    logp = F.log_softmax(logits, -1)
    ce = F.nll_loss(logp[mask], y[mask])
    p = logp.exp()
    k = torch.arange(K_MAX, device=logits.device, dtype=p.dtype)
    exp_abs = (p * (k[None, None, :] - y[..., None].to(p.dtype)).abs()).sum(-1)[mask].mean()
    return ce + ord_weight * exp_abs, {"ce": float(ce.detach()), "exp_abs": float(exp_abs.detach())}


def decode(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Two decoders: most probable class, and rounded mean (what the HMM pipeline uses)."""
    p = logits.softmax(-1)
    k = torch.arange(K_MAX, device=logits.device, dtype=p.dtype)
    return p.argmax(-1), torch.round((p * k).sum(-1)).long()


# --------------------------------------------------------------------------------------
# evaluation on whole movies
# --------------------------------------------------------------------------------------
@torch.no_grad()
def predict_movie(model: nn.Module, m: dict[str, np.ndarray], device: torch.device, L: int = 512, margin: int = 64,
                  batch: int = 256, amp: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Predict every position of a movie. Returns (argmax_pred, mean_pred) as bond counts 1..N."""
    win = windows_for_eval(m["lengths"], m["starts"], L, margin)
    n_rows = len(m["bonds"])
    out_arg = np.zeros(n_rows, np.int64)
    out_mean = np.zeros(n_rows, np.int64)
    ctx = torch.from_numpy(m["ctx"]).to(device)
    feats = m["feats"]
    for i in range(0, len(win), batch):
        w = win[i : i + batch]
        B = len(w)
        X = np.zeros((B, L, N_FEAT), np.float32)
        M = np.zeros((B, L), bool)
        for b, (s, nv, _, _) in enumerate(w):
            X[b, :nv] = feats[s : s + nv]
            M[b, :nv] = True
        x = torch.from_numpy(X).to(device)
        mk = torch.from_numpy(M).to(device)
        n = torch.full((B,), m["N"], device=device, dtype=torch.int64)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
            logits = model(x, ctx[None].expand(B, -1), n, mk)
        a, mn = decode(logits)
        a, mn = a.cpu().numpy(), mn.cpu().numpy()
        for b, (s, nv, kf, kt) in enumerate(w):
            kt = min(kt, nv)
            out_arg[s + kf : s + kt] = a[b, kf:kt] + 1
            out_mean[s + kf : s + kt] = mn[b, kf:kt] + 1
    return out_arg, out_mean


def evaluate(model: nn.Module, data_dir: Path, rows: list[dict[str, Any]], device: torch.device, L: int = 512,
             predict_fn: Any = None) -> dict[str, Any]:
    """Score a model on whole movies with the official bond metrics (pooled over positions)."""
    model.eval()
    tot = {"n": 0, "arg_exact": 0.0, "arg_abs": 0.0, "mean_exact": 0.0, "mean_abs": 0.0}
    per_movie = []
    fn = predict_fn or predict_movie
    for row in rows:
        m = load_movie_arrays(data_dir, row)
        a, mn = fn(model, m, device, L=L)
        y = m["bonds"]
        n = len(y)
        r = {
            "sim_id": row["sim_id"], "n": n,
            "arg_exact": float((a == y).mean()), "arg_abs": float(np.abs(a - y).mean()),
            "mean_exact": float((mn == y).mean()), "mean_abs": float(np.abs(mn - y).mean()),
        }
        per_movie.append(r)
        tot["n"] += n
        for k in ("arg_exact", "arg_abs", "mean_exact", "mean_abs"):
            tot[k] += r[k] * n
    res = {k: (v / max(tot["n"], 1) if k != "n" else v) for k, v in tot.items()}
    res["movies"] = len(rows)
    res["per_movie"] = per_movie
    model.train()
    return res
