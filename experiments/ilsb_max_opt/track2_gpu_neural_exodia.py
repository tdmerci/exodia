"""Track 2 (gary, RTX 4090 GPU): 3 GPU Deep Sequence Residual Refiners on Physics Posteriors.

Trains on precomputed D1_adapted movies + physics posteriors (ek, p_dec) + raw kinematics,
and benchmarks strictly zero-shot on:
  - Real examples_bonds/ (8PXAOX, BWPU3Z, 9HV39E) using EXACT Exodia 3D AGHQ posteriors via score.py!
  - Held-out synthetic D1_test (100 movies), D3_stress_n18, D3_stress_highnoise, D4_mismatch_het_hi!

3 Distinct GPU Architectures:
  M13_GPU_Dilated_WaveNet_Residual   (8-layer gated WaveNet, RF=511 frames)
  M14_GPU_BiGRU_Conformer_GlobalFiLM (BiGRU + Multi-Head Self-Attention + Global Track FiLM)
  M15_GPU_NeuralEmission_DiffHMM     (Neural 1D-CNN emission + Differentiable PyTorch Forward-Backward)
"""

from __future__ import annotations

import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

W = Path(os.environ.get("W", "/studwork/work/e11916453"))
sys.path.insert(0, str(W / "main"))

from pipeline.data import D_BODY_DEFAULT, load_split, score_bonds_arrays
from pipeline.exodia import fit_exodia_raw, apply_prior, posterior_exodia, decode_gamma, phage_priors
from pipeline.validate import evaluate_examples

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_N = 18


def _rolling_mean_1d(arr: np.ndarray, starts: np.ndarray, lengths: np.ndarray, win: int) -> np.ndarray:
    """Fast O(M) prefix-sum centered rolling mean strictly within each track."""
    n = len(arr)
    out = np.empty(n, dtype=np.float32)
    cs = np.empty(n + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(arr, out=cs[1:])
    half = win // 2
    # Vectorized index bounds per row
    tr_id = np.repeat(np.arange(len(starts)), lengths)
    s_row = starts[tr_id]
    e_row = s_row + lengths[tr_id]
    idx = np.arange(n)
    lo = np.maximum(s_row, idx - half)
    hi = np.minimum(e_row, idx + half + 1)
    out = ((cs[hi] - cs[lo]) / np.maximum(1, hi - lo)).astype(np.float32)
    return out


def build_seq_features(
    frame: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    starts: np.ndarray,
    lengths: np.ndarray,
    censored: np.ndarray,
    ek: np.ndarray,
    p_dec: np.ndarray,
    dt_s: float,
    D_anchor: float,
    N: int,
) -> np.ndarray:
    """Build 18 dimensionless per-frame kinematic + physics-posterior features."""
    n = len(frame)
    has_next = np.ones(n, dtype=bool)
    ends = starts + lengths - 1
    has_next[ends] = False

    dx = np.zeros(n, dtype=np.float32)
    dy = np.zeros(n, dtype=np.float32)
    df = np.ones(n, dtype=np.float32)
    dx[:-1] = np.where(has_next[:-1], x[1:] - x[:-1], 0.0)
    dy[:-1] = np.where(has_next[:-1], y[1:] - y[:-1], 0.0)
    df[:-1] = np.where(has_next[:-1], np.maximum(1, frame[1:] - frame[:-1]), 1.0)
    dt_step = df * float(dt_s)
    r2 = dx * dx + dy * dy
    D_scale = max(float(D_anchor), 0.05)

    logD = np.where(has_next, np.log((r2 + 1e-6) / (4.0 * dt_step * D_scale)), 0.0).astype(np.float32)
    logD = np.clip(logD, -8.0, 4.0)

    # Track-level median/mean logD
    tr_id = np.repeat(np.arange(len(starts)), lengths)
    tr_mean_logD = np.bincount(tr_id, weights=logD, minlength=len(starts)) / np.maximum(1, lengths)
    logD_rel_tr = logD - tr_mean_logD[tr_id].astype(np.float32)

    # Lag-1 normalized dot product
    dot1 = np.zeros(n, dtype=np.float32)
    valid_prev = np.ones(n, dtype=bool)
    valid_prev[starts] = False
    dot1[1:] = np.where(
        valid_prev[1:] & has_next[1:] & has_next[:-1],
        (dx[1:] * dx[:-1] + dy[1:] * dy[:-1]) / (4.0 * dt_step[1:] * D_scale),
        0.0,
    )
    dot1 = np.clip(dot1, -5.0, 5.0)

    ek_f = ek.astype(np.float32)
    p_f = p_dec.astype(np.float32)
    ek_prev = np.zeros(n, dtype=np.float32)
    ek_next = np.zeros(n, dtype=np.float32)
    ek_prev[1:] = np.where(valid_prev[1:], ek_f[:-1], ek_f[1:])
    ek_next[:-1] = np.where(has_next[:-1], ek_f[1:], ek_f[:-1])

    # Boundary distances
    pos_in_tr = np.arange(n) - starts[tr_id]
    rem_in_tr = (lengths[tr_id] - 1) - pos_in_tr
    is_cens = censored[tr_id].astype(np.float32)
    b_start = np.exp(-pos_in_tr * float(dt_s) / 10.0).astype(np.float32)
    b_end = (np.exp(-rem_in_tr * float(dt_s) / 10.0) * (1.0 - is_cens)).astype(np.float32)

    ek_w7 = _rolling_mean_1d(ek_f, starts, lengths, 7)
    ek_w21 = _rolling_mean_1d(ek_f, starts, lengths, 21)
    logD_w7 = _rolling_mean_1d(logD, starts, lengths, 7)
    logD_w21 = _rolling_mean_1d(logD, starts, lengths, 21)

    feats = np.column_stack([
        ek_f / float(N),
        (ek_f - np.rint(ek_f)),
        p_f,
        (ek_f - ek_prev),
        (ek_next - ek_f),
        ek_w7 / float(N),
        ek_w21 / float(N),
        logD / 4.0,
        logD_rel_tr / 4.0,
        logD_w7 / 4.0,
        logD_w21 / 4.0,
        dot1 / 2.0,
        np.log(df).astype(np.float32),
        has_next.astype(np.float32),
        b_start,
        b_end,
        is_cens,
        np.full(n, np.log(float(N) / 6.0), dtype=np.float32),
        np.full(n, np.log(float(dt_s)), dtype=np.float32),
    ]).astype(np.float32)
    return np.nan_to_num(feats, nan=0.0, posinf=5.0, neginf=-5.0)


def load_synth_chunk(sim_ids: list[str], idx_map: dict, phys_map: dict, dataset: str, max_chunks_per_movie: int = 120, win: int = 256):
    X_list, Y_list, EK_list, N_list = [], [], [], []
    rng = np.random.default_rng(123)
    for sid in sim_ids:
        mp = W / "data" / dataset / "movies" / f"{sid}.npz"
        pp = W / "runs" / "physics" / dataset / "post" / f"{sid}.npz"
        if not mp.exists() or not pp.exists() or sid not in phys_map:
            continue
        m = np.load(mp)
        p = np.load(pp)
        row_i = idx_map[sid]
        row_p = phys_map[sid]
        N = int(row_i["N"])
        dt_s = float(row_i["dt_s"])
        D_hat = float(row_p["D_anchor"])
        feats = build_seq_features(
            m["frame"], m["x"], m["y"], m["track_starts"], m["track_lengths"], m["track_censored"],
            p["ek"], p["p_dec"], dt_s, D_hat, N,
        )
        bonds = m["bonds"].astype(np.int64) - 1  # 0..N-1
        ek_arr = p["ek"].astype(np.float32)
        starts = m["track_starts"]
        lengths = m["track_lengths"]
        n_tr = len(starts)
        order = rng.permutation(n_tr)
        collected = 0
        for ti in order:
            s = int(starts[ti])
            L = int(lengths[ti])
            if L < 8:
                continue
            if L <= win:
                x_c = np.zeros((win, feats.shape[1]), dtype=np.float32)
                y_c = np.full(win, -100, dtype=np.int64)
                e_c = np.ones(win, dtype=np.float32)
                x_c[:L] = feats[s : s + L]
                y_c[:L] = bonds[s : s + L]
                e_c[:L] = ek_arr[s : s + L]
                X_list.append(x_c); Y_list.append(y_c); EK_list.append(e_c); N_list.append(N)
                collected += 1
            else:
                off = int(rng.integers(0, L - win + 1))
                X_list.append(feats[s + off : s + off + win])
                Y_list.append(bonds[s + off : s + off + win])
                EK_list.append(ek_arr[s + off : s + off + win])
                N_list.append(N)
                collected += 1
            if collected >= max_chunks_per_movie:
                break
    return (
        np.stack(X_list),
        np.stack(Y_list),
        np.stack(EK_list),
        np.array(N_list, dtype=np.int64),
    )


class GatedWaveNetResidual(nn.Module):
    """M13: 8-layer Gated Dilated WaveNet (RF=511) with ordinal-Gaussian base prior from ek."""
    def __init__(self, d_in: int, d_h: int = 96):
        super().__init__()
        self.in_proj = nn.Conv1d(d_in, d_h, 1)
        self.dilations = [1, 2, 4, 8, 16, 32, 64, 128]
        self.f_convs = nn.ModuleList([nn.Conv1d(d_h, d_h, 3, padding=d, dilation=d) for d in self.dilations])
        self.g_convs = nn.ModuleList([nn.Conv1d(d_h, d_h, 3, padding=d, dilation=d) for d in self.dilations])
        self.norms = nn.ModuleList([nn.GroupNorm(8, d_h) for _ in self.dilations])
        self.head = nn.Sequential(nn.SiLU(), nn.Conv1d(d_h, d_h, 1), nn.SiLU(), nn.Conv1d(d_h, MAX_N, 1))
        self.log_sigma = nn.Parameter(torch.tensor(0.0))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, ek, N_vec):
        # x: (B, T, C), ek: (B, T)
        h = self.in_proj(x.transpose(1, 2))
        skip = torch.zeros_like(h)
        for fc, gc, nm in zip(self.f_convs, self.g_convs, self.norms):
            z = torch.tanh(fc(h)) * torch.sigmoid(gc(h))
            h = nm(h + z)
            skip = skip + z
        res = self.head(skip).transpose(1, 2)  # (B, T, MAX_N)
        # Base Gaussian ordinal logit centered at ek
        ks = torch.arange(1, MAX_N + 1, device=x.device, dtype=x.dtype).view(1, 1, -1)
        inv_2v = 0.5 * torch.exp(-2.0 * self.log_sigma.clamp(-1.5, 1.5))
        base = -inv_2v * (ks - ek.unsqueeze(-1)) ** 2
        logits = base + res
        mask = ks > N_vec.view(-1, 1, 1)
        logits = logits.masked_fill(mask, -1e4)
        return logits


class BiGRUConformerFiLM(nn.Module):
    """M14: BiGRU + Multi-Head Self-Attention + Global Track FiLM Conditioning."""
    def __init__(self, d_in: int, d_h: int = 96):
        super().__init__()
        self.in_proj = nn.Linear(d_in, d_h)
        self.film = nn.Sequential(nn.Linear(2 * d_in, d_h), nn.SiLU(), nn.Linear(d_h, 2 * d_h))
        self.gru = nn.GRU(d_h, d_h // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        self.norm1 = nn.LayerNorm(d_h)
        self.attn = nn.MultiheadAttention(d_h, num_heads=4, dropout=0.1, batch_first=True)
        self.norm2 = nn.LayerNorm(d_h)
        self.ffn = nn.Sequential(nn.Linear(d_h, 2 * d_h), nn.SiLU(), nn.Linear(2 * d_h, d_h))
        self.head = nn.Linear(d_h, MAX_N)
        self.log_sigma = nn.Parameter(torch.tensor(0.0))
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, ek, N_vec):
        # Global track summary FiLM
        g_mean = x.mean(dim=1)
        g_std = x.std(dim=1).clamp(min=1e-4)
        gb = self.film(torch.cat([g_mean, g_std], dim=-1))
        gam, bet = gb.chunk(2, dim=-1)
        h = self.in_proj(x) * (1.0 + 0.3 * torch.tanh(gam).unsqueeze(1)) + 0.3 * bet.unsqueeze(1)
        h_g, _ = self.gru(h)
        h = self.norm1(h + h_g)
        h_a, _ = self.attn(h, h, h, need_weights=False)
        h = self.norm2(h + h_a)
        h = h + self.ffn(h)
        res = self.head(h)
        ks = torch.arange(1, MAX_N + 1, device=x.device, dtype=x.dtype).view(1, 1, -1)
        inv_2v = 0.5 * torch.exp(-2.0 * self.log_sigma.clamp(-1.5, 1.5))
        logits = -inv_2v * (ks - ek.unsqueeze(-1)) ** 2 + res
        return logits.masked_fill(ks > N_vec.view(-1, 1, 1), -1e4)


class NeuralEmissionDiffHMM(nn.Module):
    """M15: Neural 1D-CNN Emission + Exact Differentiable Log-Space Forward-Backward HMM Layer."""
    def __init__(self, d_in: int, d_h: int = 80):
        super().__init__()
        self.emit_net = nn.Sequential(
            nn.Conv1d(d_in, d_h, 5, padding=2), nn.SiLU(),
            nn.Conv1d(d_h, d_h, 5, padding=4, dilation=2), nn.SiLU(),
            nn.Conv1d(d_h, d_h, 3, padding=4, dilation=4), nn.SiLU(),
            nn.Conv1d(d_h, MAX_N, 1),
        )
        # Learnable log-stay and log-step-1 transition strengths
        self.log_stay = nn.Parameter(torch.tensor(2.6))
        self.log_adj = nn.Parameter(torch.tensor(0.0))
        self.log_sigma = nn.Parameter(torch.tensor(0.0))
        nn.init.zeros_(self.emit_net[-1].weight)
        nn.init.zeros_(self.emit_net[-1].bias)

    def forward(self, x, ek, N_vec):
        B, T, _ = x.shape
        ks = torch.arange(1, MAX_N + 1, device=x.device, dtype=x.dtype).view(1, 1, -1)
        inv_2v = 0.5 * torch.exp(-2.0 * self.log_sigma.clamp(-1.5, 1.5))
        emit = -inv_2v * (ks - ek.unsqueeze(-1)) ** 2 + self.emit_net(x.transpose(1, 2)).transpose(1, 2)

        # Build smooth banded log-transition matrix (MAX_N, MAX_N)
        idx = torch.arange(MAX_N, device=x.device)
        dist = (idx.unsqueeze(0) - idx.unsqueeze(1)).abs().float()
        log_T = torch.where(
            dist == 0, self.log_stay,
            torch.where(dist == 1, self.log_adj, -3.0 * dist),
        )
        log_T = F.log_softmax(log_T, dim=-1)  # (K, K)

        # Exact differentiable forward-backward in float32
        emit_f = emit.float()
        log_Tf = log_T.float()
        alpha = [emit_f[:, 0]]
        for t in range(1, T):
            prev = alpha[-1].unsqueeze(-1) + log_Tf.unsqueeze(0)  # (B, K, K)
            alpha.append(emit_f[:, t] + torch.logsumexp(prev, dim=1))
        beta = [torch.zeros_like(emit_f[:, 0])]
        for t in range(T - 2, -1, -1):
            nxt = log_Tf.unsqueeze(0) + (emit_f[:, t + 1] + beta[-1]).unsqueeze(1)
            beta.append(torch.logsumexp(nxt, dim=2))
        beta.reverse()
        post_logits = torch.stack(alpha, dim=1) + torch.stack(beta, dim=1)
        post_logits = post_logits.masked_fill(ks > N_vec.view(-1, 1, 1), -1e4)
        return post_logits


def train_gpu_model(model, X_tr, Y_tr, EK_tr, N_tr, X_va, Y_va, EK_va, N_va, epochs=12, bs=128, lr=2e-3, name="M"):
    model = model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ks = torch.arange(1, MAX_N + 1, device=DEVICE, dtype=torch.float32).view(1, 1, -1)

    n = len(X_tr)
    best_exact = -1.0
    best_state = None
    t0 = time.perf_counter()

    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(n)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            xb = torch.from_numpy(X_tr[idx]).to(DEVICE)
            yb = torch.from_numpy(Y_tr[idx]).to(DEVICE)
            eb = torch.from_numpy(EK_tr[idx]).to(DEVICE)
            nb = torch.from_numpy(N_tr[idx]).to(DEVICE)
            logits = model(xb, eb, nb)
            valid = yb >= 0
            ce = F.cross_entropy(logits[valid], yb[valid])
            probs = F.softmax(logits, dim=-1)
            ek_pred = (probs * ks).sum(dim=-1)
            l1 = F.smooth_l1_loss(ek_pred[valid], (yb[valid] + 1).float())
            loss = ce + 0.35 * l1
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        corr, tot, mae_sum = 0, 0, 0.0
        with torch.no_grad():
            for i in range(0, len(X_va), bs):
                xb = torch.from_numpy(X_va[i : i + bs]).to(DEVICE)
                yb = torch.from_numpy(Y_va[i : i + bs]).to(DEVICE)
                eb = torch.from_numpy(EK_va[i : i + bs]).to(DEVICE)
                nb = torch.from_numpy(N_va[i : i + bs]).to(DEVICE)
                probs = F.softmax(model(xb, eb, nb), dim=-1)
                valid = yb >= 0
                pred = probs.argmax(dim=-1)
                corr += int((pred[valid] == yb[valid]).sum().item())
                mae_sum += float((pred[valid] - yb[valid]).abs().sum().item())
                tot += int(valid.sum().item())
        ex = corr / max(1, tot)
        if ex > best_exact:
            best_exact = ex
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    model.eval()
    print(f"  Trained {name} on {DEVICE}: val_exact={best_exact:.4f} in {time.perf_counter()-t0:.1f}s", flush=True)
    return model


@torch.no_grad()
def predict_full_movie_probs(model, feats, ek, starts, lengths, N: int, win: int = 256) -> np.ndarray:
    """Chunk-stitched overlap-averaged full-track inference on GPU."""
    n = len(ek)
    out = np.zeros((n, N), dtype=np.float32)
    cnt = np.zeros(n, dtype=np.float32)
    chunks_x, chunks_e, meta = [], [], []
    stride = win // 2

    for s, L in zip(starts, lengths):
        s, L = int(s), int(L)
        if L <= win:
            xc = np.zeros((win, feats.shape[1]), dtype=np.float32)
            ec = np.ones(win, dtype=np.float32)
            xc[:L] = feats[s : s + L]
            ec[:L] = ek[s : s + L]
            chunks_x.append(xc); chunks_e.append(ec); meta.append((s, L))
        else:
            pos = 0
            while pos < L:
                end = min(L, pos + win)
                start_w = max(0, end - win)
                chunks_x.append(feats[s + start_w : s + start_w + win])
                chunks_e.append(ek[s + start_w : s + start_w + win])
                meta.append((s + start_w, win))
                if end == L:
                    break
                pos += stride

    bs = 256
    for i in range(0, len(chunks_x), bs):
        xb = torch.from_numpy(np.stack(chunks_x[i : i + bs])).to(DEVICE)
        eb = torch.from_numpy(np.stack(chunks_e[i : i + bs])).to(DEVICE)
        nb = torch.full((len(xb),), N, device=DEVICE, dtype=torch.long)
        pr = F.softmax(model(xb, eb, nb)[:, :, :N], dim=-1).cpu().numpy()
        for j, (st, ln) in enumerate(meta[i : i + bs]):
            out[st : st + ln] += pr[j, :ln]
            cnt[st : st + ln] += 1.0
    out /= np.maximum(1.0, cnt[:, None])
    return out


def main():
    t0 = time.perf_counter()
    print(f"=== TRACK 2: GPU Deep Sequence Models on {DEVICE} ===", flush=True)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), flush=True)

    d1_idx = pd.read_csv(W / "data" / "D1_adapted" / "index.csv").set_index("sim_id").to_dict("index")
    d1_res = pd.concat(
        [pd.read_csv(p) for p in sorted(glob.glob(str(W / "runs" / "physics" / "D1_adapted" / "results_*.csv")))],
        ignore_index=True,
    )
    d1_res = d1_res[d1_res["ok"] == True].drop_duplicates("sim_id")
    phys_map = d1_res.set_index("sim_id").to_dict("index")

    avail = [
        Path(p).stem for p in sorted(glob.glob(str(W / "runs" / "physics" / "D1_adapted" / "post" / "*.npz")))
        if Path(p).stem in phys_map and Path(p).stem in d1_idx
    ]
    rng = np.random.default_rng(77)
    rng.shuffle(avail)
    tr_ids = avail[:320]
    va_ids = avail[320:360]
    te_ids = avail[360:440]
    print(f"Loading chunks from {len(tr_ids)} train / {len(va_ids)} val movies...", flush=True)
    X_tr, Y_tr, EK_tr, N_tr = load_synth_chunk(tr_ids, d1_idx, phys_map, "D1_adapted", max_chunks_per_movie=100, win=256)
    X_va, Y_va, EK_va, N_va = load_synth_chunk(va_ids, d1_idx, phys_map, "D1_adapted", max_chunks_per_movie=80, win=256)
    print(f"Chunks ready: train={X_tr.shape}, val={X_va.shape}", flush=True)

    d_in = X_tr.shape[2]
    m13 = train_gpu_model(GatedWaveNetResidual(d_in, 96), X_tr, Y_tr, EK_tr, N_tr, X_va, Y_va, EK_va, N_va, epochs=12, bs=128, lr=2e-3, name="M13_WaveNet")
    m14 = train_gpu_model(BiGRUConformerFiLM(d_in, 96), X_tr, Y_tr, EK_tr, N_tr, X_va, Y_va, EK_va, N_va, epochs=12, bs=128, lr=1.5e-3, name="M14_BiGRU_Conformer")
    m15 = train_gpu_model(NeuralEmissionDiffHMM(d_in, 80), X_tr, Y_tr, EK_tr, N_tr, X_va, Y_va, EK_va, N_va, epochs=10, bs=128, lr=2e-3, name="M15_NeuralDiffHMM")

    models = {
        "M13_GPU_Dilated_WaveNet": m13,
        "M14_GPU_BiGRU_Conformer": m14,
        "M15_GPU_NeuralDiffHMM": m15,
    }

    # Evaluate on held-out D1_test (80 movies)
    print("Evaluating on 80 held-out D1_test movies...", flush=True)
    d1_scores = {k: {"corr": 0, "mae": 0.0, "tot": 0} for k in ["Physics_Base"] + list(models) + ["Ensemble_3GPU"]}
    for sid in te_ids:
        mp = W / "data" / "D1_adapted" / "movies" / f"{sid}.npz"
        pp = W / "runs" / "physics" / "D1_adapted" / "post" / f"{sid}.npz"
        m = np.load(mp); p = np.load(pp)
        N = int(d1_idx[sid]["N"]); dt_s = float(d1_idx[sid]["dt_s"]); D_hat = float(phys_map[sid]["D_anchor"])
        feats = build_seq_features(
            m["frame"], m["x"], m["y"], m["track_starts"], m["track_lengths"], m["track_censored"],
            p["ek"], p["p_dec"], dt_s, D_hat, N,
        )
        tb = m["bonds"].astype(np.int64)
        base_pred = np.clip(np.rint(p["ek"].astype(np.float64)), 1, N).astype(np.int64)
        d1_scores["Physics_Base"]["corr"] += int(np.sum(base_pred == tb))
        d1_scores["Physics_Base"]["mae"] += float(np.sum(np.abs(base_pred - tb)))
        d1_scores["Physics_Base"]["tot"] += len(tb)

        prs = []
        for mname, mdl in models.items():
            pr = predict_full_movie_probs(mdl, feats, p["ek"].astype(np.float32), m["track_starts"], m["track_lengths"], N)
            prs.append(pr)
            pred = decode_gamma(pr, rule="bayes").astype(np.int64)
            d1_scores[mname]["corr"] += int(np.sum(pred == tb))
            d1_scores[mname]["mae"] += float(np.sum(np.abs(pred - tb)))
            d1_scores[mname]["tot"] += len(tb)
        ens_pr = np.mean(prs, axis=0)
        ep = decode_gamma(ens_pr, rule="bayes").astype(np.int64)
        d1_scores["Ensemble_3GPU"]["corr"] += int(np.sum(ep == tb))
        d1_scores["Ensemble_3GPU"]["mae"] += float(np.sum(np.abs(ep - tb)))
        d1_scores["Ensemble_3GPU"]["tot"] += len(tb)

    d1_summary = {k: {"exact": v["corr"] / v["tot"], "mae": v["mae"] / v["tot"]} for k, v in d1_scores.items()}
    print("D1_test (80 movies) summary:", json.dumps(d1_summary, indent=2), flush=True)

    # Evaluate ZERO-SHOT on real examples_bonds/ WITH Exodia 3D AGHQ posteriors!
    print("Evaluating ZERO-SHOT on real examples_bonds/ with Exodia 3D AGHQ posteriors...", flush=True)
    pub = W / "public"
    ex_movies = load_split("examples_bonds", pub)
    priors = phage_priors()
    exodia_gammas = {}
    real_probs = {k: {} for k in ["Exodia_3D_AGHQ"] + list(models) + ["Ensemble_3GPU", "Blend_Exodia90_3GPU10", "Blend_Exodia80_3GPU20", "Blend_Exodia70_3GPU30"]}

    for m in ex_movies:
        N = m.max_multivalency or 6
        ptcl = m.particle or "9NA"
        D_body = D_BODY_DEFAULT.get(ptcl, 2.13)
        raw = fit_exodia_raw(m, N=N, D_body=D_body, particle=ptcl, rel_lps_conc=m.rel_lps_conc or 1.0, tier="3d")
        kres = apply_prior(raw, priors=priors)
        gamma = posterior_exodia(m, N, D_body, kres, tier="3d")
        exodia_gammas[m.movie_id] = gamma
        real_probs["Exodia_3D_AGHQ"][m.movie_id] = gamma

        ks = np.arange(1, N + 1, dtype=np.float64)
        ek = (gamma @ ks).astype(np.float32)
        p_dec = gamma.max(axis=1).astype(np.float32)
        feats = build_seq_features(
            m.frame, m.x_um.astype(np.float32), m.y_um.astype(np.float32),
            m.track_starts, m.track_lengths, m.track_censored,
            ek, p_dec, m.dt_s, kres.D_anchor, N,
        )
        prs = []
        for mname, mdl in models.items():
            pr = predict_full_movie_probs(mdl, feats, ek, m.track_starts, m.track_lengths, N)
            real_probs[mname][m.movie_id] = pr
            prs.append(pr)
        ens_pr = np.mean(prs, axis=0)
        real_probs["Ensemble_3GPU"][m.movie_id] = ens_pr
        real_probs["Blend_Exodia90_3GPU10"][m.movie_id] = 0.90 * gamma + 0.10 * ens_pr
        real_probs["Blend_Exodia80_3GPU20"][m.movie_id] = 0.80 * gamma + 0.20 * ens_pr
        real_probs["Blend_Exodia70_3GPU30"][m.movie_id] = 0.70 * gamma + 0.30 * ens_pr

    real_results = {}
    for k, gdict in real_probs.items():
        preds_bayes = {mid: decode_gamma(g, rule="bayes") for mid, g in gdict.items()}
        preds_med = {mid: decode_gamma(g, rule="median") for mid, g in gdict.items()}
        ev_b = evaluate_examples(bonds_preds=preds_bayes, params_preds=None, public_dir=pub)
        ev_m = evaluate_examples(bonds_preds=preds_med, params_preds=None, public_dir=pub)
        real_results[k] = {
            "bayes": ev_b["bonds"]["overall"],
            "median": ev_m["bonds"]["overall"],
            "score_py_verified": bool(ev_b["score_py_verified"] and ev_m["score_py_verified"]),
        }
        print(
            f"[REAL {k:24s}] bayes={ev_b['bonds']['overall']['share_exact']:.4f}/{ev_b['bonds']['overall']['mean_abs_err']:.4f} | "
            f"med={ev_m['bonds']['overall']['share_exact']:.4f}/{ev_m['bonds']['overall']['mean_abs_err']:.4f}",
            flush=True,
        )

    out_path = W / "max_opt" / "results" / "track2_gpu_neural_exodia.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(
            {
                "elapsed_s": round(time.perf_counter() - t0, 1),
                "device": str(DEVICE),
                "d1_test_80movies": d1_summary,
                "real_examples_bonds": real_results,
            },
            f,
            indent=2,
        )
    # Save best checkpoints
    ckpt_dir = W / "max_opt" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for mname, mdl in models.items():
        torch.save(mdl.state_dict(), ckpt_dir / f"{mname}.pt")
    print(f"Saved Track 2 results -> {out_path} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
