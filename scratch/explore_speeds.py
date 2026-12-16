from pathlib import Path
import numpy as np
import pandas as pd

tracks_dir = Path("hackathon13/Phage_tracking_kinetics_hackaton/public/examples_bonds/tracks")

for path in sorted(tracks_dir.glob("*.parquet")):
    df = pd.read_parquet(path).sort_values(["track_id", "frame"]).reset_index(drop=True)

    # Step to the next frame for the same track (where bond count stays constant)
    df["dx"] = df.groupby("track_id")["x_um"].shift(-1) - df["x_um"]
    df["dy"] = df.groupby("track_id")["y_um"].shift(-1) - df["y_um"]
    df["dt"] = df.groupby("track_id")["t_s"].shift(-1) - df["t_s"]
    df["next_bonds"] = df.groupby("track_id")["bonds"].shift(-1)

    # Previous step (for lag-1 covariance to remove localization noise / wobble)
    df["dx_prev"] = df.groupby("track_id")["dx"].shift(1)
    df["dy_prev"] = df.groupby("track_id")["dy"].shift(1)

    steps = df.dropna(subset=["dx", "dy", "dt"])
    steps = steps[steps["bonds"] == steps["next_bonds"]]

    print(f"\n=== Movie {path.stem} (dt = {steps['dt'].median():.2f} s) ===")
    print(f"{'k':>3} {'n_steps':>8} {'mean_r2':>10} {'D_raw':>10} {'lag1_cov':>10} {'D_clean':>10} {'k*D_clean':>10}")

    for k, g in steps.groupby("bonds"):
        dt = g["dt"].mean()
        r2 = (g["dx"] ** 2 + g["dy"] ** 2).mean()
        d_raw = r2 / (4 * dt)

        # Lag-1 covariance per axis (negative due to localization noise / wobble)
        valid = g.dropna(subset=["dx_prev", "dy_prev"])
        cov1 = 0.5 * ((valid["dx"] * valid["dx_prev"]).mean() + (valid["dy"] * valid["dy_prev"]).mean())

        # Noise-corrected diffusion: Var(dx) + 2*Cov(dx_t, dx_{t-1}) = 2*D*dt
        var_1d = 0.5 * r2
        d_clean = (var_1d + 2 * cov1) / (2 * dt)

        print(f"{int(k):>3} {len(g):>8} {r2:>10.5f} {d_raw:>10.5f} {cov1:>10.5f} {d_clean:>10.5f} {k * d_clean:>10.5f}")
