"""Supervised training of a frame-level bond-count network on synthetic movies.

    python experiments/dl_synth/train_frame.py --data DATA/D1_adapted --out RUNS/frame/cnn_w128 \
        --arch cnn --width 128 --depth 12 --hours 3

Stops after --hours of wall time or --steps, whichever comes first. Evaluates on whole validation
movies during training and on test movies (plus any --extra sets) at the end.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dl_common import BondNet, bond_loss, evaluate, load_index, make_loader  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--extra", type=Path, nargs="*", default=[], help="extra data sets scored at the end")
    ap.add_argument("--arch", default="cnn", choices=["cnn", "gru", "tfm", "unet"])
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--drop", type=float, default=0.0)
    ap.add_argument("--L", type=int, default=512)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--ord-weight", type=float, default=0.5)
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--hours", type=float, default=3.0)
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--val-movies", type=int, default=40)
    ap.add_argument("--test-movies", type=int, default=300)
    ap.add_argument("--extra-movies", type=int, default=60)
    ap.add_argument("--train-movies", type=int, default=0, help="use only this many training movies (0 = all)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device(
        a.device if a.device != "auto" else "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    a.out.mkdir(parents=True, exist_ok=True)
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    idx = load_index(a.data)
    train_rows = idx[idx.split == "train"].to_dict("records")
    if a.train_movies:
        train_rows = train_rows[: a.train_movies]
    val_rows = idx[idx.split == "val"].sort_values("n_rows").iloc[:: max(1, (idx.split == "val").sum() // a.val_movies)].head(a.val_movies).to_dict("records")
    test_rows = idx[idx.split == "test"].head(a.test_movies).to_dict("records")

    model = BondNet(a.arch, a.width, a.depth, a.drop).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    warm = 1000
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    )
    loader = make_loader(a.data, train_rows, a.L, a.batch, a.workers, a.seed)
    amp = dev.type == "cuda"
    cfg = {k: (str(v) if isinstance(v, Path) else [str(x) for x in v] if isinstance(v, list) else v) for k, v in vars(a).items()}
    print(json.dumps({"device": str(dev), "params": n_par, "train_movies": len(train_rows), "val_movies": len(val_rows), **cfg}), flush=True)

    log = open(a.out / "log.jsonl", "a")
    t0 = time.time()
    best = -1.0
    seen = 0
    step = 0
    run_loss = 0.0
    model.train()
    for batch in loader:
        x, y, mk = batch["x"].to(dev, non_blocking=True), batch["y"].to(dev, non_blocking=True), batch["mask"].to(dev, non_blocking=True)
        ctx, n = batch["ctx"].to(dev, non_blocking=True), batch["n"].to(dev, non_blocking=True)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
            logits = model(x, ctx, n, mk)
        loss, parts = bond_loss(logits, y, mk, a.ord_weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        step += 1
        seen += int(mk.sum())
        run_loss = 0.98 * run_loss + 0.02 * float(loss) if step > 1 else float(loss)

        elapsed_h = (time.time() - t0) / 3600
        stop = step >= a.steps or elapsed_h >= a.hours
        if step % 250 == 0:
            print(f"step {step} loss {run_loss:.4f} ce {parts['ce']:.4f} seen {seen / 1e6:.0f}M pos {seen / (time.time() - t0) / 1e6:.2f}M pos/s", flush=True)
        if step % a.eval_every == 0 or stop:
            ev = evaluate(model, a.data, val_rows, dev, a.L)
            rec = {"step": step, "hours": elapsed_h, "seen_positions": seen, "loss": run_loss,
                   **{f"val_{k}": v for k, v in ev.items() if k != "per_movie"}}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
            score = ev["mean_exact"] - 0.5 * ev["mean_abs"]
            if score > best:
                best = score
                torch.save({"model": model.state_dict(), "cfg": cfg, "step": step}, a.out / "best.pt")
        if stop:
            break

    # final scoring with the best checkpoint
    ck = torch.load(a.out / "best.pt", map_location=dev)
    model.load_state_dict(ck["model"])
    result = {"name": a.out.name, "cfg": cfg, "params": n_par, "best_step": ck["step"], "steps": step,
              "hours": (time.time() - t0) / 3600, "seen_positions": seen}
    result["test"] = evaluate(model, a.data, test_rows, dev, a.L)
    for extra in a.extra:
        try:
            rows = load_index(extra).head(a.extra_movies).to_dict("records")
            ev = evaluate(model, extra, rows, dev, a.L)
            ev.pop("per_movie")
            result[f"extra_{extra.name}"] = ev
        except Exception as exc:
            result[f"extra_{extra.name}"] = {"error": str(exc)}
    (a.out / "result.json").write_text(json.dumps(result))
    summary = {k: v for k, v in result["test"].items() if k != "per_movie"}
    print("FINAL", json.dumps({"name": result["name"], "params": n_par, "test": summary}), flush=True)


if __name__ == "__main__":
    main()
