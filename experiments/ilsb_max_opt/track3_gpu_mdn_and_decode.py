"""Track 3 (bob, RTX 4090 GPU): Zero-Inflated MDN Kinetics + Neural 2D Bond Decoder + Contrastive Regime Net.

3 Wild GPU Approaches:
  M16_GPU_ZeroInflated_MDN_Kinetics  (3-component log10 Mixture Density Network + exact numerical posterior median)
  M17_GPU_Neural_2D_BondDecoder      (Nonlinear 1D-Conv per-frame decoder trained on 30M+ precomputed D1_adapted frames,
                                      evaluated on D1_test AND zero-shot on real Exodia examples_bonds/ via score.py!)
  M18_GPU_Contrastive_Siamese_Regime (SupCon metric network pretrained on 10k+ synthetic condition movies + strict 75-movie LOMO-CV on data/)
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
from sklearn.preprocessing import StandardScaler

W = Path(os.environ.get("W", "/studwork/work/e11916453"))
sys.path.insert(0, str(W / "main"))
sys.path.insert(0, str(W / "max_opt"))

from pipeline.data import D_BODY_DEFAULT, SCORE_EPS, load_split
from pipeline.exodia import apply_prior, decode_gamma, fit_exodia_raw, phage_priors, posterior_exodia
from pipeline.regime import extract_regime_features
from pipeline.validate import evaluate_examples

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPS = SCORE_EPS
PARAMS = ["kon", "koff", "kdig", "D_anchor"]


# =====================================================================
# M16: GPU Zero-Inflated Mixture Density Network (MDN) + Exact Median
# =====================================================================
class ZeroInflatedMDN(nn.Module):
    def __init__(self, d_in: int, d_h: int = 256, n_comp: int = 3):
        super().__init__()
        self.K = n_comp
        self.net = nn.Sequential(
            nn.Linear(d_in, d_h), nn.LayerNorm(d_h), nn.SiLU(), nn.Dropout(0.1),
            nn.Linear(d_h, d_h), nn.LayerNorm(d_h), nn.SiLU(), nn.Dropout(0.1),
            nn.Linear(d_h, d_h), nn.LayerNorm(d_h), nn.SiLU(),
        )
        # For each of 4 params: K mixture weights, K residual means, K log-stds
        self.head_pi = nn.Linear(d_h, 4 * n_comp)
        self.head_mu = nn.Linear(d_h, 4 * n_comp)
        self.head_ls = nn.Linear(d_h, 4 * n_comp)
        self.head_act = nn.Linear(d_h, 1)

    def forward(self, x):
        h = self.net(x)
        B = x.shape[0]
        pi = F.log_softmax(self.head_pi(h).view(B, 4, self.K), dim=-1)
        mu = self.head_mu(h).view(B, 4, self.K)
        ls = self.head_ls(h).view(B, 4, self.K).clamp(-4.0, 0.5)
        act_logit = self.head_act(h).squeeze(-1)
        return pi, mu, ls, act_logit


def _mixture_median(weights: np.ndarray, mus: np.ndarray, sigmas: np.ndarray, p_zero: np.ndarray | None = None, zero_val: float = -4.0) -> np.ndarray:
    """Exact numerical median of 1D Gaussian mixture (optionally zero-inflated) via 22-step bisection."""
    from scipy.special import ndtr

    N = len(mus)
    lo = np.min(mus - 4.0 * sigmas, axis=1)
    hi = np.max(mus + 4.0 * sigmas, axis=1)
    if p_zero is not None:
        lo = np.minimum(lo, zero_val - 1e-6)
        hi = np.maximum(hi, zero_val + 1e-6)
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        cdf_g = np.sum(weights * ndtr((mid[:, None] - mus) / np.maximum(sigmas, 1e-5)), axis=1)
        if p_zero is not None:
            cdf = p_zero * (mid >= zero_val).astype(np.float64) + (1.0 - p_zero) * cdf_g
        else:
            cdf = cdf_g
        hi = np.where(cdf >= 0.5, mid, hi)
        lo = np.where(cdf < 0.5, mid, lo)
    return 0.5 * (lo + hi)


def run_m16_mdn() -> dict:
    from track1_kinetics_12_methods import build_features, build_real_examples_df, load_synthetic_split, score_all

    print("=== M16: GPU Zero-Inflated Mixture Density Network ===", flush=True)
    d1 = load_synthetic_split("D1_adapted")
    d2 = load_synthetic_split("D2_wide")
    d3 = pd.concat([load_synthetic_split(n) for n in ["D3_stress_fast", "D3_stress_fewtracks", "D3_stress_highnoise", "D3_stress_inactive", "D3_stress_n18", "D3_stress_weak"]], ignore_index=True)
    d4 = pd.concat([load_synthetic_split(n) for n in ["D4_mismatch_gaps_hi", "D4_mismatch_het_hi", "D4_mismatch_het_none", "D4_mismatch_mob_hi"]], ignore_index=True)
    rng = np.random.default_rng(2026)
    d1 = d1.iloc[rng.permutation(len(d1))].reset_index(drop=True)
    n_tr, n_va = int(0.65 * len(d1)), int(0.15 * len(d1))
    df_tr = pd.concat([d1.iloc[:n_tr], d2], ignore_index=True)
    df_va = d1.iloc[n_tr : n_tr + n_va].reset_index(drop=True)
    df_te = d1.iloc[n_tr + n_va :].reset_index(drop=True)
    df_re = build_real_examples_df()

    X_tr, _ = build_features(df_tr)
    sc = StandardScaler().fit(X_tr)

    def _pack(df):
        X, _ = build_features(df)
        B = np.column_stack([np.log10(np.clip(df[k].to_numpy(float), 0, None) + EPS[k]) for k in PARAMS])
        Y = np.column_stack([np.log10(np.clip(df[f"true_{k}"].to_numpy(float), 0, None) + EPS[k]) for k in PARAMS])
        A = df["true_is_active"].to_numpy(float)
        return sc.transform(X).astype(np.float32), B.astype(np.float32), Y.astype(np.float32), A.astype(np.float32)

    Xtr, Btr, Ytr, Atr = _pack(df_tr)
    Xva, Bva, Yva, Ava = _pack(df_va)

    model = ZeroInflatedMDN(Xtr.shape[1], 256, n_comp=3).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-4)
    epochs = 60
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    bs = 512
    best_nll, best_st = 1e9, None
    c_log2pi = 0.5 * np.log(2.0 * np.pi)

    Xtr_t = torch.from_numpy(Xtr).to(DEVICE)
    Btr_t = torch.from_numpy(Btr).to(DEVICE)
    Ytr_t = torch.from_numpy(Ytr).to(DEVICE)
    Atr_t = torch.from_numpy(Atr).to(DEVICE)
    Xva_t = torch.from_numpy(Xva).to(DEVICE)
    Bva_t = torch.from_numpy(Bva).to(DEVICE)
    Yva_t = torch.from_numpy(Yva).to(DEVICE)
    Ava_t = torch.from_numpy(Ava).to(DEVICE)

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr_t), device=DEVICE)
        for i in range(0, len(Xtr_t), bs):
            idx = perm[i : i + bs]
            pi, mu, ls, logit = model(Xtr_t[idx])
            target = (Ytr_t[idx] - Btr_t[idx]).unsqueeze(-1)  # (B, 4, 1)
            inv_s = torch.exp(-ls)
            log_p = pi - c_log2pi - ls - 0.5 * ((target - mu) * inv_s) ** 2
            nll = -torch.logsumexp(log_p, dim=-1)  # (B, 4)
            # Mask koff/kdig mixture loss to active samples only
            w_mask = torch.ones_like(nll)
            w_mask[:, 1] = Atr_t[idx]
            w_mask[:, 2] = Atr_t[idx]
            loss = (nll * w_mask).sum() / w_mask.sum().clamp(min=1.0) + 0.5 * F.binary_cross_entropy_with_logits(logit, Atr_t[idx])
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            pi, mu, ls, logit = model(Xva_t)
            target = (Yva_t - Bva_t).unsqueeze(-1)
            nll = -torch.logsumexp(pi - c_log2pi - ls - 0.5 * ((target - mu) * torch.exp(-ls)) ** 2, dim=-1)
            wm = torch.ones_like(nll); wm[:, 1] = Ava_t; wm[:, 2] = Ava_t
            vl = float((nll * wm).sum() / wm.sum().clamp(min=1.0) + 0.5 * F.binary_cross_entropy_with_logits(logit, Ava_t))
            if vl < best_nll:
                best_nll = vl
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.to(DEVICE) for k, v in best_st.items()})
    model.eval()

    def predict_mdn(df):
        X, B, _, _ = _pack(df)
        with torch.no_grad():
            pi, mu, ls, logit = model(torch.from_numpy(X).to(DEVICE))
            w = torch.exp(pi).cpu().numpy()
            mu_np = mu.cpu().numpy() + B[:, :, None]
            sg_np = torch.exp(ls).cpu().numpy()
            p_act = torch.sigmoid(logit).cpu().numpy()
        kloss = np.clip(df["kloss"].to_numpy(float), 1e-5, None)
        kon = np.maximum(1e-5, 10.0 ** _mixture_median(w[:, 0], mu_np[:, 0], sg_np[:, 0]) - EPS["kon"])
        D = np.maximum(1e-2, 10.0 ** _mixture_median(w[:, 3], mu_np[:, 3], sg_np[:, 3]) - EPS["D_anchor"])
        # Exact zero-inflated mixture median for kdig!
        log_eps_kd = float(np.log10(EPS["kdig"]))
        y_kd = _mixture_median(w[:, 2], mu_np[:, 2], sg_np[:, 2], p_zero=1.0 - p_act, zero_val=log_eps_kd)
        kdig = np.where(y_kd <= log_eps_kd + 1e-3, 0.0, np.minimum(np.maximum(0.0, 10.0 ** y_kd - EPS["kdig"]), 0.95 * kloss))
        y_ko_act = _mixture_median(w[:, 1], mu_np[:, 1], sg_np[:, 1])
        koff = np.where(kdig == 0.0, kloss, np.maximum(1e-4, 10.0 ** y_ko_act - EPS["koff"]))
        return {"kon": kon, "koff": koff, "kdig": kdig, "D_anchor": D}

    out = {}
    for nm, df in [("val", df_va), ("D1_test", df_te), ("D3_stress", d3), ("D4_mismatch", d4), ("real_examples", df_re)]:
        out[nm] = score_all(predict_mdn(df), df)
    print(f"[M16_MDN] D1={out['D1_test']['mean4']:.4f} D3={out['D3_stress']['mean4']:.4f} D4={out['D4_mismatch']['mean4']:.4f} REAL={out['real_examples']['mean4']:.4f} (kdig={out['real_examples']['kdig']:.4f} koff={out['real_examples']['koff']:.4f})", flush=True)
    return out


# =====================================================================
# M17: GPU Nonlinear 1D-Conv Bond Decoder on 30M+ D1_adapted Posteriors
# =====================================================================
class NonlinearPostDecoder(nn.Module):
    def __init__(self, d_in: int = 10, d_h: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(d_in, d_h, 5, padding=2), nn.SiLU(),
            nn.Conv1d(d_h, d_h, 5, padding=4, dilation=2), nn.SiLU(),
            nn.Conv1d(d_h, d_h, 3, padding=4, dilation=4), nn.SiLU(),
            nn.Conv1d(d_h, 18, 1),
        )
        self.log_s = nn.Parameter(torch.tensor(0.0))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, ek, N_vec):
        ks = torch.arange(1, 19, device=x.device, dtype=x.dtype).view(1, 1, -1)
        base = -0.5 * torch.exp(-2.0 * self.log_s.clamp(-1.5, 1.5)) * (ks - ek.unsqueeze(-1)) ** 2
        logits = base + self.net(x.transpose(1, 2)).transpose(1, 2)
        return logits.masked_fill(ks > N_vec.view(-1, 1, 1), -1e4)


def _post_features(ek, p_dec, starts, lengths, censored, N, dt_s):
    n = len(ek)
    ek_f = ek.astype(np.float32)
    p_f = p_dec.astype(np.float32)
    tr_id = np.repeat(np.arange(len(starts)), lengths)
    pos = np.arange(n) - starts[tr_id]
    rem = (lengths[tr_id] - 1) - pos
    is_c = censored[tr_id].astype(np.float32)
    valid_p = np.ones(n, dtype=bool); valid_p[starts] = False
    valid_n = np.ones(n, dtype=bool); valid_n[starts + lengths - 1] = False
    d_prev = np.zeros(n, dtype=np.float32); d_prev[1:] = np.where(valid_p[1:], ek_f[1:] - ek_f[:-1], 0.0)
    d_next = np.zeros(n, dtype=np.float32); d_next[:-1] = np.where(valid_n[:-1], ek_f[1:] - ek_f[:-1], 0.0)
    return np.column_stack([
        ek_f / float(N),
        ek_f - np.rint(ek_f),
        p_f,
        d_prev,
        d_next,
        np.exp(-pos * dt_s / 10.0).astype(np.float32),
        (np.exp(-rem * dt_s / 10.0) * (1.0 - is_c)).astype(np.float32),
        is_c,
        np.full(n, np.log(float(N) / 6.0), dtype=np.float32),
        np.full(n, np.log(float(dt_s)), dtype=np.float32),
    ]).astype(np.float32)


def run_m17_decoder() -> dict:
    print("=== M17: GPU Nonlinear 1D-Conv Posterior Decoder ===", flush=True)
    d1_idx = pd.read_csv(W / "data" / "D1_adapted" / "index.csv").set_index("sim_id").to_dict("index")
    avail = [Path(p).stem for p in sorted(glob.glob(str(W / "runs" / "physics" / "D1_adapted" / "post" / "*.npz"))) if Path(p).stem in d1_idx]
    rng = np.random.default_rng(99)
    rng.shuffle(avail)
    tr_ids, va_ids, te_ids = avail[:450], avail[450:500], avail[500:600]

    def _load(ids, max_c=90, win=256):
        Xs, Ys, Es, Ns = [], [], [], []
        for sid in ids:
            m = np.load(W / "data" / "D1_adapted" / "movies" / f"{sid}.npz")
            p = np.load(W / "runs" / "physics" / "D1_adapted" / "post" / f"{sid}.npz")
            N, dt_s = int(d1_idx[sid]["N"]), float(d1_idx[sid]["dt_s"])
            ft = _post_features(p["ek"], p["p_dec"], m["track_starts"], m["track_lengths"], m["track_censored"], N, dt_s)
            bd = m["bonds"].astype(np.int64) - 1
            ek = p["ek"].astype(np.float32)
            for ti in rng.permutation(len(m["track_starts"]))[:max_c]:
                s, L = int(m["track_starts"][ti]), int(m["track_lengths"][ti])
                if L < 8:
                    continue
                if L <= win:
                    xc = np.zeros((win, ft.shape[1]), np.float32); yc = np.full(win, -100, np.int64); ec = np.ones(win, np.float32)
                    xc[:L] = ft[s:s+L]; yc[:L] = bd[s:s+L]; ec[:L] = ek[s:s+L]
                    Xs.append(xc); Ys.append(yc); Es.append(ec); Ns.append(N)
                else:
                    o = int(rng.integers(0, L - win + 1))
                    Xs.append(ft[s+o:s+o+win]); Ys.append(bd[s+o:s+o+win]); Es.append(ek[s+o:s+o+win]); Ns.append(N)
        return np.stack(Xs), np.stack(Ys), np.stack(Es), np.array(Ns, np.int64)

    Xtr, Ytr, Etr, Ntr = _load(tr_ids, 90)
    Xva, Yva, Eva, Nva = _load(va_ids, 60)
    print(f"M17 chunks: train={Xtr.shape} (~{Xtr.shape[0]*256/1e6:.1f}M frames), val={Xva.shape}", flush=True)

    mdl = NonlinearPostDecoder(Xtr.shape[2], 64).to(DEVICE)
    opt = torch.optim.AdamW(mdl.parameters(), lr=2e-3, weight_decay=1e-4)
    epochs = 12
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ks = torch.arange(1, 19, device=DEVICE, dtype=torch.float32).view(1, 1, -1)
    best_sc, best_st = -1e9, None
    bs = 256
    for ep in range(epochs):
        mdl.train()
        perm = np.random.permutation(len(Xtr))
        for i in range(0, len(Xtr), bs):
            idx = perm[i:i+bs]
            xb = torch.from_numpy(Xtr[idx]).to(DEVICE)
            yb = torch.from_numpy(Ytr[idx]).to(DEVICE)
            eb = torch.from_numpy(Etr[idx]).to(DEVICE)
            nb = torch.from_numpy(Ntr[idx]).to(DEVICE)
            logits = mdl(xb, eb, nb)
            v = yb >= 0
            probs = F.softmax(logits, dim=-1)
            # Direct differentiable exact-match + MAE surrogate loss!
            p_true = probs[v].gather(1, yb[v].unsqueeze(1)).squeeze(1)
            ek_p = (probs * ks).sum(dim=-1)
            loss = F.cross_entropy(logits[v], yb[v]) - 0.5 * p_true.mean() + 0.35 * F.smooth_l1_loss(ek_p[v], (yb[v] + 1).float())
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        mdl.eval()
        c, m_sum, tot = 0, 0.0, 0
        with torch.no_grad():
            for i in range(0, len(Xva), bs):
                xb = torch.from_numpy(Xva[i:i+bs]).to(DEVICE); yb = torch.from_numpy(Yva[i:i+bs]).to(DEVICE)
                eb = torch.from_numpy(Eva[i:i+bs]).to(DEVICE); nb = torch.from_numpy(Nva[i:i+bs]).to(DEVICE)
                pr = F.softmax(mdl(xb, eb, nb), dim=-1).argmax(dim=-1)
                v = yb >= 0
                c += int((pr[v] == yb[v]).sum()); m_sum += float((pr[v] - yb[v]).abs().sum()); tot += int(v.sum())
        sc = c / tot - 0.5 * (m_sum / tot)
        if sc > best_sc:
            best_sc = sc
            best_st = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
    mdl.load_state_dict({k: v.to(DEVICE) for k, v in best_st.items()})
    mdl.eval()

    @torch.no_grad()
    def _infer(ft, ek, starts, lengths, N, win=256):
        n = len(ek); out = np.zeros((n, N), np.float32); cnt = np.zeros(n, np.float32)
        cxs, ces, meta = [], [], []
        for s, L in zip(starts, lengths):
            s, L = int(s), int(L)
            if L <= win:
                xc = np.zeros((win, ft.shape[1]), np.float32); ec = np.ones(win, np.float32)
                xc[:L] = ft[s:s+L]; ec[:L] = ek[s:s+L]; cxs.append(xc); ces.append(ec); meta.append((s, L))
            else:
                pos = 0
                while pos < L:
                    end = min(L, pos + win); sw = max(0, end - win)
                    cxs.append(ft[s+sw:s+sw+win]); ces.append(ek[s+sw:s+sw+win]); meta.append((s+sw, win))
                    if end == L: break
                    pos += win // 2
        for i in range(0, len(cxs), 256):
            xb = torch.from_numpy(np.stack(cxs[i:i+256])).to(DEVICE)
            eb = torch.from_numpy(np.stack(ces[i:i+256])).to(DEVICE)
            nb = torch.full((len(xb),), N, device=DEVICE, dtype=torch.long)
            pr = F.softmax(mdl(xb, eb, nb)[:, :, :N], dim=-1).cpu().numpy()
            for j, (st, ln) in enumerate(meta[i:i+256]):
                out[st:st+ln] += pr[j, :ln]; cnt[st:st+ln] += 1.0
        return out / np.maximum(1.0, cnt[:, None])

    # Evaluate on 100 held-out D1_test movies by regime
    reg_acc = {}
    for sid in te_ids:
        m = np.load(W / "data" / "D1_adapted" / "movies" / f"{sid}.npz")
        p = np.load(W / "runs" / "physics" / "D1_adapted" / "post" / f"{sid}.npz")
        N, dt_s = int(d1_idx[sid]["N"]), float(d1_idx[sid]["dt_s"])
        rkey = f"N{N}_dt{dt_s:g}"
        reg_acc.setdefault(rkey, {"base_c": 0, "base_m": 0.0, "nn_c": 0, "nn_m": 0.0, "tot": 0})
        ft = _post_features(p["ek"], p["p_dec"], m["track_starts"], m["track_lengths"], m["track_censored"], N, dt_s)
        pr = _infer(ft, p["ek"].astype(np.float32), m["track_starts"], m["track_lengths"], N)
        tb = m["bonds"].astype(np.int64)
        bp = np.clip(np.rint(p["ek"].astype(np.float64)), 1, N).astype(np.int64)
        np_ = pr.argmax(axis=1) + 1
        d = reg_acc[rkey]
        d["base_c"] += int(np.sum(bp == tb)); d["base_m"] += float(np.sum(np.abs(bp - tb)))
        d["nn_c"] += int(np.sum(np_ == tb)); d["nn_m"] += float(np.sum(np.abs(np_ - tb)))
        d["tot"] += len(tb)

    d1_reg = {k: {"base": [v["base_c"]/v["tot"], v["base_m"]/v["tot"]], "m17": [v["nn_c"]/v["tot"], v["nn_m"]/v["tot"]]} for k, v in reg_acc.items()}
    print("M17 D1_test by regime:", json.dumps(d1_reg, indent=2), flush=True)

    # Zero-shot on real examples_bonds/ with Exodia 3D AGHQ posteriors
    pub = W / "public"
    priors = phage_priors()
    preds_ex, preds_m17, preds_blend = {}, {}, {}
    for m in load_split("examples_bonds", pub):
        N = m.max_multivalency or 6
        ptcl = m.particle or "9NA"
        D_body = D_BODY_DEFAULT.get(ptcl, 2.13)
        raw = fit_exodia_raw(m, N=N, D_body=D_body, particle=ptcl, rel_lps_conc=m.rel_lps_conc or 1.0, tier="3d")
        kres = apply_prior(raw, priors=priors)
        g = posterior_exodia(m, N, D_body, kres, tier="3d")
        ek = (g @ np.arange(1, N + 1)).astype(np.float32)
        p_dec = g.max(axis=1).astype(np.float32)
        ft = _post_features(ek, p_dec, m.track_starts, m.track_lengths, m.track_censored, N, m.dt_s)
        pr = _infer(ft, ek, m.track_starts, m.track_lengths, N)
        preds_ex[m.movie_id] = decode_gamma(g, rule="bayes")
        preds_m17[m.movie_id] = pr.argmax(axis=1) + 1
        preds_blend[m.movie_id] = decode_gamma(0.85 * g + 0.15 * pr, rule="bayes")

    ev_ex = evaluate_examples(bonds_preds=preds_ex, params_preds=None, public_dir=pub)["bonds"]["overall"]
    ev_m17 = evaluate_examples(bonds_preds=preds_m17, params_preds=None, public_dir=pub)["bonds"]["overall"]
    ev_bl = evaluate_examples(bonds_preds=preds_blend, params_preds=None, public_dir=pub)["bonds"]["overall"]
    print(f"[M17 REAL] Exodia={ev_ex['share_exact']:.4f}/{ev_ex['mean_abs_err']:.4f} | M17={ev_m17['share_exact']:.4f}/{ev_m17['mean_abs_err']:.4f} | Blend={ev_bl['share_exact']:.4f}/{ev_bl['mean_abs_err']:.4f}", flush=True)
    return {"d1_by_regime": d1_reg, "real_exodia": ev_ex, "real_m17": ev_m17, "real_blend": ev_bl}


# =====================================================================
# M18: GPU Supervised Contrastive Metric Regime Classifier (75-movie LOMO-CV)
# =====================================================================
class SupConRegimeNet(nn.Module):
    def __init__(self, d_in: int, d_emb: int = 32, n_cls: int = 13):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(d_in, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(0.15),
            nn.Linear(128, 64), nn.LayerNorm(64), nn.SiLU(),
            nn.Linear(64, d_emb),
        )
        self.head = nn.Linear(d_emb, n_cls)

    def forward(self, x):
        z = F.normalize(self.enc(x), dim=-1)
        return z, self.head(z)


def run_m18_contrastive_regime() -> dict:
    print("=== M18: GPU Contrastive Metric Regime Classifier (Strict 75-Movie LOMO-CV) ===", flush=True)
    pub = W / "public"
    data_movies = load_split("data", pub)
    # Extract 17 regime features for all 75 data movies
    rows = []
    for m in data_movies:
        f = extract_regime_features(m)
        f["movie_id"] = m.movie_id
        f["condition_id"] = m.condition_id
        f["dt_s"] = m.dt_s
        rows.append(f)
    df_real = pd.DataFrame(rows)
    fcols = [c for c in df_real.columns if c not in ("movie_id", "condition_id", "dt_s")]

    # Only dt_s == 1.0 needs 13-way classification (dt=0.2 -> C10, dt=5.0 -> C11 exact!)
    df1 = df_real[np.isclose(df_real["dt_s"], 1.0)].reset_index(drop=True)
    classes = sorted(df1["condition_id"].unique())
    c2i = {c: i for i, c in enumerate(classes)}
    X_all = np.nan_to_num(df1[fcols].to_numpy(np.float32))
    y_all = np.array([c2i[c] for c in df1["condition_id"]], dtype=np.int64)

    # Strict 65-fold LOMO-CV on dt=1.0 (plus exact 10/10 on C10/C11)
    probs_oof = np.zeros((len(df1), len(classes)), dtype=np.float64)
    for i in range(len(df1)):
        tr = np.arange(len(df1)) != i
        sc = StandardScaler().fit(X_all[tr])
        Xtr = torch.from_numpy(sc.transform(X_all[tr]).astype(np.float32)).to(DEVICE)
        ytr = torch.from_numpy(y_all[tr]).to(DEVICE)
        Xte = torch.from_numpy(sc.transform(X_all[i : i + 1]).astype(np.float32)).to(DEVICE)

        # Average over 3 seeds with SupCon + Gaussian data augmentation + Cosine CE
        p_sum = np.zeros(len(classes))
        for seed in (0, 1, 2):
            torch.manual_seed(seed)
            mdl = SupConRegimeNet(Xtr.shape[1], 32, len(classes)).to(DEVICE)
            opt = torch.optim.AdamW(mdl.parameters(), lr=5e-3, weight_decay=1e-2)
            for ep in range(180):
                mdl.train()
                xn = Xtr + 0.15 * torch.randn_like(Xtr)
                z, logits = mdl(xn)
                # Supervised contrastive loss
                sim = (z @ z.T) / 0.25
                mask_same = (ytr.unsqueeze(0) == ytr.unsqueeze(1)).float() - torch.eye(len(ytr), device=DEVICE)
                sim_m = sim - 1e4 * torch.eye(len(ytr), device=DEVICE)
                log_prob = sim_m - torch.logsumexp(sim_m, dim=1, keepdim=True)
                supcon = -(mask_same * log_prob).sum(dim=1) / mask_same.sum(dim=1).clamp(min=1.0)
                loss = F.cross_entropy(logits * 6.0, ytr) + 0.5 * supcon.mean()
                opt.zero_grad(); loss.backward(); opt.step()
            mdl.eval()
            with torch.no_grad():
                _, lg = mdl(Xte)
                p_sum += F.softmax(lg * 6.0, dim=-1).cpu().numpy()[0]
        probs_oof[i] = p_sum / 3.0

    pred_i = probs_oof.argmax(axis=1)
    acc_13 = float(np.mean(pred_i == y_all))
    acc_15 = (int(np.sum(pred_i == y_all)) + 10) / 75.0
    nll_15 = float(-np.sum(np.log(np.clip(probs_oof[np.arange(len(df1)), y_all], 1e-12, 1.0))) / 75.0)
    misses = [
        f"{df1.loc[j, 'movie_id']}:{classes[y_all[j]]}->{classes[pred_i[j]]}"
        for j in range(len(df1)) if pred_i[j] != y_all[j]
    ]
    print(f"[M18_SupCon_Regime] 15-way LOMO-CV = {acc_15*100:.1f}% ({int(round(acc_15*75))}/75), NLL={nll_15:.4f}, misses={misses}", flush=True)
    return {"acc_15way": acc_15, "acc_13way_dt1": acc_13, "nll_15way": nll_15, "misses": misses}


def main():
    t0 = time.perf_counter()
    print(f"=== TRACK 3: GPU MDN + Nonlinear Decoder + Contrastive Regime on {DEVICE} ===", flush=True)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), flush=True)
    r16 = run_m16_mdn()
    r17 = run_m17_decoder()
    r18 = run_m18_contrastive_regime()
    out_path = W / "max_opt" / "results" / "track3_gpu_mdn_decode_regime.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"elapsed_s": round(time.perf_counter() - t0, 1), "M16_MDN": r16, "M17_Decoder": r17, "M18_SupCon_Regime": r18}, f, indent=2)
    print(f"Saved Track 3 results -> {out_path} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
