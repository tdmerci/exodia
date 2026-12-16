"""Reinforcement learning for bond tracking: a reward environment and a PPO trainer.

The environment (BondTrackEnv)
------------------------------
One episode is one window of one track. The agent keeps a running estimate of the bond count
and walks along the track frame by frame.

  state      the agent's current estimate e (1..N), which only its own actions change
  observes   a learned summary of the motion around the current frame, plus its last estimate
  actions    first frame: pick any estimate 1..N;  later frames: move by -2, -1, 0, +1 or +2
  reward     +1 if the estimate equals the true bond count, minus 0.5 * |estimate - truth|
             (the two official bond metrics: share exact and mean absolute error)
  ends       at the end of the window

Why this is a real sequential problem: an estimate chosen now limits which estimates are
reachable in the next frames, so the agent has to plan when to switch. And the reward is the
competition metric itself, which is not differentiable, so it cannot be trained on directly with
ordinary supervised learning.

    python experiments/dl_synth/rl_bonds.py --data DATA/D1_adapted --out RUNS/rl/ppo_cnn --hours 3
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dl_common import (  # noqa: E402
    K_MAX, N_FEAT, TRUNKS, evaluate, load_index, make_loader, windows_for_eval,
)

MOVES = (-2, -1, 0, 1, 2)
NONE = K_MAX  # index meaning "no estimate yet" (first frame of a window)


class BondTrackEnv:
    """Vectorised environment: B independent track windows of length L, advanced together."""

    def __init__(self, y: torch.Tensor, mask: torch.Tensor, n: torch.Tensor,
                 r_exact: float = 1.0, r_abs: float = 0.5, switch_cost: float = 0.0) -> None:
        self.y, self.mask, self.n = y, mask, n  # y: true bonds as 0-based class, (B, L)
        self.B, self.L = y.shape
        self.r_exact, self.r_abs, self.switch_cost = r_exact, r_abs, switch_cost
        self.moves = torch.tensor(MOVES, device=y.device)
        self.reset()

    def reset(self) -> torch.Tensor:
        self.t = 0
        self.est = torch.full((self.B,), NONE, device=self.y.device, dtype=torch.long)
        return self.est

    def legal_init(self) -> torch.Tensor:
        """(B, K_MAX) mask of allowed first estimates: anything up to the movie's N."""
        return torch.arange(K_MAX, device=self.y.device)[None, :] < self.n[:, None]

    def legal_moves(self) -> torch.Tensor:
        """(B, 5) mask of moves that keep the estimate inside 1..N."""
        new = self.est[:, None] + self.moves[None, :]
        return (new >= 0) & (new < self.n[:, None])

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Apply one action per window. Returns (new estimate, reward, episode finished)."""
        prev = self.est
        new = action if self.t == 0 else prev + self.moves[action]
        truth = self.y[:, self.t]
        err = (new - truth).abs().float()
        reward = self.r_exact * (err == 0).float() - self.r_abs * err
        if self.switch_cost and self.t > 0:
            reward = reward - self.switch_cost * (new != prev).float()
        reward = reward * self.mask[:, self.t].float()  # padded frames give no reward
        self.est = new
        self.t += 1
        return new, reward, self.t >= self.L


class Policy(nn.Module):
    """Perception network over the window + a small head that conditions on the last estimate."""

    def __init__(self, arch: str = "cnn", width: int = 128, depth: int = 12, hidden: int = 256) -> None:
        super().__init__()
        self.trunk = TRUNKS[arch](w=width, depth=depth, n_feat=N_FEAT)
        self.est_emb = nn.Embedding(K_MAX + 1, 64)
        self.core = nn.Sequential(nn.Linear(self.trunk.out_dim + 64, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        self.init_head = nn.Linear(hidden, K_MAX)
        self.move_head = nn.Linear(hidden, len(MOVES))
        self.value_head = nn.Linear(hidden, 1)

    def percept(self, x: torch.Tensor, ctx: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.trunk(x, ctx, mask).float()

    def heads(self, h: torch.Tensor, prev_est: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.core(torch.cat([h, self.est_emb(prev_est)], -1))
        return self.init_head(z), self.move_head(z), self.value_head(z).squeeze(-1)


def _masked_logits(logits: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
    return logits.masked_fill(~legal, -1e9)


@torch.no_grad()
def rollout(policy: Policy, env: BondTrackEnv, h: torch.Tensor, greedy: bool = False) -> dict[str, torch.Tensor]:
    """Play every window to its end. h is the perception output, (B, L, D)."""
    B, L = env.B, env.L
    dev = h.device
    acts = torch.zeros(B, L, dtype=torch.long, device=dev)
    prevs = torch.zeros(B, L, dtype=torch.long, device=dev)
    ests = torch.zeros(B, L, dtype=torch.long, device=dev)
    logps = torch.zeros(B, L, device=dev)
    vals = torch.zeros(B, L, device=dev)
    rews = torch.zeros(B, L, device=dev)
    prev = env.reset()
    for t in range(L):
        init_l, move_l, v = policy.heads(h[:, t], prev)
        logits = _masked_logits(init_l, env.legal_init()) if t == 0 else _masked_logits(move_l, env.legal_moves())
        if greedy:
            a = logits.argmax(-1)
            lp = torch.zeros(B, device=dev)
        else:
            dist = torch.distributions.Categorical(logits=logits)
            a = dist.sample()
            lp = dist.log_prob(a)
        prevs[:, t] = prev
        prev, r, _ = env.step(a)
        acts[:, t], ests[:, t], logps[:, t], vals[:, t], rews[:, t] = a, prev, lp, v, r
    return {"act": acts, "prev": prevs, "est": ests, "logp": logps, "val": vals, "rew": rews}


def gae(rew: torch.Tensor, val: torch.Tensor, mask: torch.Tensor, gamma: float, lam: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalised advantage estimation along the window; the window end is terminal."""
    B, L = rew.shape
    adv = torch.zeros_like(rew)
    last = torch.zeros(B, device=rew.device)
    next_val = torch.zeros(B, device=rew.device)
    m = mask.float()
    for t in reversed(range(L)):
        delta = rew[:, t] + gamma * next_val - val[:, t]
        last = (delta + gamma * lam * last) * m[:, t]
        adv[:, t] = last
        next_val = val[:, t] * m[:, t]
    return adv, adv + val


def legal_masks_from_prev(prev: torch.Tensor, n: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Recompute the legal-action masks for stored states (used in the PPO update)."""
    dev = prev.device
    legal_init = (torch.arange(K_MAX, device=dev)[None, None, :] < n[:, None, None]).expand(prev.shape[0], prev.shape[1], K_MAX)
    new = prev[..., None] + torch.tensor(MOVES, device=dev)[None, None, :]
    legal_move = (new >= 0) & (new < n[:, None, None])
    return legal_init, legal_move


@torch.no_grad()
def predict_movie_rl(policy: Policy, m: dict[str, np.ndarray], device: torch.device, L: int = 512, margin: int = 64,
                     batch: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Greedy policy on every position of a movie. Returns the estimate twice (to match evaluate())."""
    win = windows_for_eval(m["lengths"], m["starts"], L, margin)
    out = np.zeros(len(m["bonds"]), np.int64)
    ctx = torch.from_numpy(m["ctx"]).to(device)
    for i in range(0, len(win), batch):
        w = win[i : i + batch]
        B = len(w)
        X = np.zeros((B, L, N_FEAT), np.float32)
        M = np.zeros((B, L), bool)
        for b, (s, nv, _, _) in enumerate(w):
            X[b, :nv] = m["feats"][s : s + nv]
            M[b, :nv] = True
        x, mk = torch.from_numpy(X).to(device), torch.from_numpy(M).to(device)
        n = torch.full((B,), m["N"], device=device, dtype=torch.long)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            h = policy.percept(x, ctx[None].expand(B, -1), mk)
        env = BondTrackEnv(torch.zeros(B, L, dtype=torch.long, device=device), mk, n)
        est = rollout(policy, env, h, greedy=True)["est"].cpu().numpy()
        for b, (s, nv, kf, kt) in enumerate(w):
            kt = min(kt, nv)
            out[s + kf : s + kt] = est[b, kf:kt] + 1
    return out, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--extra", type=Path, nargs="*", default=[])
    ap.add_argument("--arch", default="cnn", choices=list(TRUNKS))
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--init", type=Path, default=None, help="supervised BondNet checkpoint to start the perception net from")
    ap.add_argument("--L", type=int, default=256)
    ap.add_argument("--envs", type=int, default=512, help="windows per PPO iteration")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.9)
    ap.add_argument("--lam", type=float, default=0.9)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--vf", type=float, default=0.5)
    ap.add_argument("--aux-ce", type=float, default=0.0, help="weight of an auxiliary supervised loss (0 = pure RL)")
    ap.add_argument("--r-abs", type=float, default=0.5)
    ap.add_argument("--switch-cost", type=float, default=0.0)
    ap.add_argument("--iters", type=int, default=10**9)
    ap.add_argument("--hours", type=float, default=3.0)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--val-movies", type=int, default=30)
    ap.add_argument("--test-movies", type=int, default=150)
    ap.add_argument("--extra-movies", type=int, default=40)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    dev = torch.device(a.device if a.device != "auto" else "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    amp = dev.type == "cuda"
    a.out.mkdir(parents=True, exist_ok=True)
    if amp:
        torch.backends.cudnn.benchmark = True

    idx = load_index(a.data)
    train_rows = idx[idx.split == "train"].to_dict("records")
    n_val = int((idx.split == "val").sum())
    val_rows = idx[idx.split == "val"].sort_values("n_rows").iloc[:: max(1, n_val // a.val_movies)].head(a.val_movies).to_dict("records")
    test_rows = idx[idx.split == "test"].head(a.test_movies).to_dict("records")

    policy = Policy(a.arch, a.width, a.depth).to(dev)
    if a.init is not None:
        sd = torch.load(a.init, map_location=dev)["model"]
        trunk_sd = {k[len("trunk."):]: v for k, v in sd.items() if k.startswith("trunk.")}
        print("init perception from", a.init, policy.trunk.load_state_dict(trunk_sd, strict=True), flush=True)
    opt = torch.optim.AdamW(policy.parameters(), lr=a.lr, weight_decay=0.0)
    loader = make_loader(a.data, train_rows, a.L, a.envs, a.workers, a.seed)
    cfg = {k: (str(v) if isinstance(v, Path) else [str(x) for x in v] if isinstance(v, list) else v) for k, v in vars(a).items()}
    print(json.dumps({"device": str(dev), "params": sum(p.numel() for p in policy.parameters()), **cfg}), flush=True)

    log = open(a.out / "log.jsonl", "a")
    t0 = time.time()
    best, env_steps, it = -1e9, 0, 0
    ema: dict[str, float] = {}
    for batch in loader:
        x, y, mk = batch["x"].to(dev), batch["y"].to(dev), batch["mask"].to(dev)
        ctx, n = batch["ctx"].to(dev), batch["n"].to(dev)
        B = x.shape[0]

        # 1. play the current policy
        policy.eval()
        with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
            h = policy.percept(x, ctx, mk)
        env = BondTrackEnv(y, mk, n, r_abs=a.r_abs, switch_cost=a.switch_cost)
        ro = rollout(policy, env, h)
        adv, ret = gae(ro["rew"], ro["val"], mk, a.gamma, a.lam)
        mf = mk.float()
        adv = (adv - (adv * mf).sum() / mf.sum()) / (adv[mk].std() + 1e-6)
        env_steps += int(mf.sum())

        # 2. PPO update
        policy.train()
        legal_init, legal_move = legal_masks_from_prev(ro["prev"], n)
        is_first = torch.zeros(B, a.L, dtype=torch.bool, device=dev)
        is_first[:, 0] = True
        stats = {}
        for _ in range(a.epochs):
            perm = torch.randperm(B, device=dev)
            for mb in perm.chunk(a.minibatches):
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                    hh = policy.percept(x[mb], ctx[mb], mk[mb])
                init_l, move_l, v = policy.heads(hh, ro["prev"][mb])
                lp_init = F.log_softmax(_masked_logits(init_l, legal_init[mb]), -1)
                lp_move = F.log_softmax(_masked_logits(move_l, legal_move[mb]), -1)
                act = ro["act"][mb]
                first = is_first[mb]
                logp = torch.where(
                    first,
                    lp_init.gather(-1, act.clamp(max=K_MAX - 1)[..., None]).squeeze(-1),
                    lp_move.gather(-1, act.clamp(max=len(MOVES) - 1)[..., None]).squeeze(-1),
                )
                ent_init = -(lp_init.exp() * lp_init.clamp(min=-50)).sum(-1)
                ent_move = -(lp_move.exp() * lp_move.clamp(min=-50)).sum(-1)
                ent = torch.where(first, ent_init, ent_move)
                m_ = mk[mb]
                ratio = (logp - ro["logp"][mb]).exp()
                ad = adv[mb]
                pg = -torch.min(ratio * ad, ratio.clamp(1 - a.clip, 1 + a.clip) * ad)[m_].mean()
                vl = F.mse_loss(v[m_], ret[mb][m_])
                loss = pg + a.vf * vl - a.ent * ent[m_].mean()
                if a.aux_ce > 0:  # optional supervised helper: classify the bond count with no previous estimate
                    none_prev = torch.full_like(ro["prev"][mb], NONE)
                    aux_l, _, _ = policy.heads(hh, none_prev)
                    aux = F.cross_entropy(_masked_logits(aux_l, legal_init[mb])[m_], y[mb][m_])
                    loss = loss + a.aux_ce * aux
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                opt.step()
                stats = {"pg": float(pg.detach()), "vf": float(vl.detach()), "ent": float(ent[m_].mean().detach())}
        it += 1

        est, yy = ro["est"], y
        cur = {
            "reward": float(ro["rew"].sum() / mf.sum()),
            "exact": float(((est == yy) & mk).sum() / mf.sum()),
            "abs": float(((est - yy).abs() * mk).sum() / mf.sum()),
            "switch": float(((est[:, 1:] != est[:, :-1]) & mk[:, 1:]).sum() / mk[:, 1:].float().sum()),
            **stats,
        }
        for k, v in cur.items():
            ema[k] = 0.95 * ema.get(k, v) + 0.05 * v
        hours = (time.time() - t0) / 3600
        stop = it >= a.iters or hours >= a.hours
        if it % 50 == 0:
            print(f"it {it} " + " ".join(f"{k} {v:.4f}" for k, v in ema.items()) + f" | {env_steps / 1e6:.0f}M env steps, {env_steps / (time.time() - t0) / 1e6:.2f}M/s", flush=True)
        if it % a.eval_every == 0 or stop:
            ev = evaluate(policy, a.data, val_rows, dev, a.L, predict_fn=predict_movie_rl)
            rec = {"iter": it, "hours": hours, "env_steps": env_steps, **{f"train_{k}": v for k, v in ema.items()},
                   "val_exact": ev["mean_exact"], "val_abs": ev["mean_abs"], "val_positions": ev["n"]}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
            score = ev["mean_exact"] - 0.5 * ev["mean_abs"]
            if score > best:
                best = score
                torch.save({"model": policy.state_dict(), "cfg": cfg, "iter": it}, a.out / "best.pt")
        if stop:
            break

    ck = torch.load(a.out / "best.pt", map_location=dev)
    policy.load_state_dict(ck["model"])
    result: dict[str, Any] = {"name": a.out.name, "cfg": cfg, "best_iter": ck["iter"], "iters": it, "env_steps": env_steps,
                              "hours": (time.time() - t0) / 3600}
    result["test"] = evaluate(policy, a.data, test_rows, dev, a.L, predict_fn=predict_movie_rl)
    for extra in a.extra:
        try:
            rows = load_index(extra).head(a.extra_movies).to_dict("records")
            ev = evaluate(policy, extra, rows, dev, a.L, predict_fn=predict_movie_rl)
            ev.pop("per_movie")
            result[f"extra_{extra.name}"] = ev
        except Exception as exc:
            result[f"extra_{extra.name}"] = {"error": str(exc)}
    (a.out / "result.json").write_text(json.dumps(result))
    print("FINAL", json.dumps({"name": result["name"], "test": {k: v for k, v in result["test"].items() if k != "per_movie"}}), flush=True)


if __name__ == "__main__":
    main()
