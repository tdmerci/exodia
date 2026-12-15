"""Second check: information budget per movie, landing-rate decay, data volume."""
import sys, glob, os
import numpy as np
import pandas as pd

pub = sys.argv[1]

# ---- data volume ----
tot = 0
for split in ("data", "test"):
    files = glob.glob(f"{pub}/{split}/tracks/*.parquet")
    sz = sum(os.path.getsize(f) for f in files) / 1e9
    print(f"{split}: {len(files)} movies, {sz:.2f} GB on disk")

mv = pd.read_csv(f"{pub}/data/movies.csv")
mvt = pd.read_csv(f"{pub}/test/movies.csv")
print("approx rows: data+test tracks ~", int((mv.n_tracks.sum() + mvt.n_tracks.sum())), "tracks")

# ---- landing-rate decay (the ONLY kdig signal) in the 3 kinetics movies ----
kin = pd.read_csv(f"{pub}/examples_kinetics/kinetics.csv")
print("\nlanding counts per 600 s bin (first frame of each track):")
for mid in kin.movie_id:
    df = pd.read_parquet(f"{pub}/examples_kinetics/tracks/{mid}.parquet")
    first = df.groupby("track_id")["t_s"].min()
    h, _ = np.histogram(first, bins=np.arange(0, 3601, 600))
    row = kin[kin.movie_id == mid].iloc[0]
    print(f"  {mid} kdig={row.kdig:.4f} koff={row.koff:.4f} kon={row.kon:.4f}: {h}  "
          f"Q4/Q1={h[-1]/max(h[0],1):.3f}  n_land={h.sum()}")
    # Poisson noise on the ratio
    rel = np.sqrt(1/max(h[0],1) + 1/max(h[-1],1))
    print(f"      Poisson rel. SE on Q4/Q1 ~ {rel:.3f}")

# ---- run lengths at dt=0.2 vs 1.0 vs 5.0: how many frames of constant k do we get? ----
print("\nFor reference, examples are all dt=1.0. Condition dt mix:")
cond = pd.read_csv(f"{pub}/conditions.csv")
print(cond[["condition_id", "particle", "max_multivalency", "dt_s", "rel_particle_conc",
            "rel_lps_conc", "noise"]].to_string(index=False))
